from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


LABELS = ["Short", "Standard", "Long"]
METADATA_COLUMNS = ["project.key", "issuetype.name", "priority.name"]
def parse_jira_datetime(values: pd.Series) -> pd.Series:
    """Parse Jira timestamps, including the occasional two-digit year."""
    cleaned = values.astype("string").str.strip().replace({"": pd.NA, "?": pd.NA})
    parsed = pd.to_datetime(cleaned, errors="coerce", format="mixed")
    unresolved = parsed.isna() & cleaned.notna()
    if unresolved.any():
        parsed.loc[unresolved] = pd.to_datetime(
            cleaned.loc[unresolved],
            format="%y-%m-%d %H:%M:%S",
            errors="coerce",
        )
    return parsed


def load_issues(path: Path) -> tuple[pd.DataFrame, dict]:
    # Orange's exported CSV includes a type row and a metadata row after the header.
    frame = pd.read_csv(path, skiprows=[1, 2], low_memory=False)
    required = {"key", "created", "resolutiondate", "summary", "description", *METADATA_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    original_rows = len(frame)
    frame = frame.drop_duplicates(subset="key", keep="first").copy()
    duplicate_keys_removed = original_rows - len(frame)
    frame["created_dt"] = parse_jira_datetime(frame["created"])
    frame["resolved_dt"] = parse_jira_datetime(frame["resolutiondate"])
    frame["duration_days"] = (
        frame["resolved_dt"] - frame["created_dt"]
    ).dt.total_seconds() / 86400.0

    valid = (
        frame["key"].notna()
        & frame["created_dt"].notna()
        & frame["resolved_dt"].notna()
        & frame["duration_days"].ge(0)
    )
    frame = frame.loc[valid].copy()
    invalid_or_unresolved_rows = original_rows - duplicate_keys_removed - len(frame)
    frame["duration_band"] = np.select(
        [frame["duration_days"].le(5), frame["duration_days"].le(30)],
        ["Short", "Standard"],
        default="Long",
    )
    frame["text"] = (
        frame["summary"].fillna("").astype(str)
        + " "
        + frame["description"].fillna("").astype(str)
    ).str.strip()
    for column in METADATA_COLUMNS:
        frame[column] = frame[column].fillna("Unknown").astype(str).str.strip()
        frame.loc[frame[column].eq(""), column] = "Unknown"

    report = {
        "source_rows": int(original_rows),
        "duplicate_keys_removed": int(duplicate_keys_removed),
        "valid_resolved_rows": int(frame.shape[0]),
        "invalid_or_unresolved_rows": int(invalid_or_unresolved_rows),
        "band_counts": {
            label: int((frame["duration_band"] == label).sum()) for label in LABELS
        },
    }
    return frame, report


def make_pipeline(balance_classes: bool = True) -> Pipeline:
    features = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=4,
                    max_features=12000,
                    sublinear_tf=True,
                ),
                "text",
            ),
            (
                "metadata",
                OneHotEncoder(handle_unknown="ignore"),
                METADATA_COLUMNS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("features", features),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced" if balance_classes else None,
                    max_iter=300,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate_chronologically(frame: pd.DataFrame) -> tuple[dict, pd.Timestamp]:
    cutoff = frame["created_dt"].quantile(0.80)
    train = frame.loc[frame["created_dt"] < cutoff]
    test = frame.loc[frame["created_dt"] >= cutoff]
    if train.empty or test.empty:
        raise ValueError("Could not create a chronological 80/20 train/test split.")
    missing_train = sorted(set(LABELS) - set(train["duration_band"]))
    missing_test = sorted(set(LABELS) - set(test["duration_band"]))
    if missing_train or missing_test:
        raise ValueError(
            "The chronological split does not contain every band in both parts. "
            f"Missing from training: {missing_train}; missing from test: {missing_test}."
        )

    x_columns = ["text", *METADATA_COLUMNS]
    def score(predicted: np.ndarray) -> dict:
        return {
            "accuracy": float(accuracy_score(test["duration_band"], predicted)),
            "balanced_accuracy": float(
                balanced_accuracy_score(test["duration_band"], predicted)
            ),
            "macro_f1": float(
                f1_score(
                    test["duration_band"], predicted, labels=LABELS,
                    average="macro", zero_division=0
                )
            ),
            "weighted_f1": float(
                f1_score(
                    test["duration_band"], predicted, labels=LABELS,
                    average="weighted", zero_division=0
                )
            ),
            "classification_report": classification_report(
                test["duration_band"],
                predicted,
                labels=LABELS,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                test["duration_band"], predicted, labels=LABELS
            ).tolist(),
        }

    majority_class = str(train["duration_band"].mode().iloc[0])
    baseline = np.full(len(test), majority_class, dtype=object)
    candidates = {}
    for name, balance_classes in (
        ("balanced_logistic", True),
        ("unbalanced_logistic", False),
    ):
        print(f"Evaluating {name} on the later-period holdout...", flush=True)
        candidate = make_pipeline(balance_classes=balance_classes)
        candidate.fit(train[x_columns], train["duration_band"])
        candidates[name] = {
            "metrics": score(candidate.predict(test[x_columns])),
            "pipeline": candidate,
        }

    # Keep the balanced model for the app because the capstone goal is to
    # distinguish all three bands, not only maximize overall accuracy.
    chosen = candidates["balanced_logistic"]
    metrics = chosen["metrics"]
    metrics["majority_baseline"] = score(baseline)
    metrics["unbalanced_logistic"] = candidates["unbalanced_logistic"]["metrics"]
    metrics["model_choice"] = "balanced_logistic"
    metrics["majority_class"] = majority_class
    metrics["test_rows"] = int(len(test))
    metrics["test_band_counts"] = {
        label: int((test["duration_band"] == label).sum()) for label in LABELS
    }
    return {"pipeline": chosen["pipeline"], "metrics": metrics}, cutoff


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Jira resolution-duration model."
    )
    parser.add_argument("--data", required=True, help="Path to issues_dttime_50k.csv")
    parser.add_argument(
        "--output",
        default="artifacts/issue_duration_model.joblib",
        help="Where to save the trained model artifact",
    )
    args = parser.parse_args()

    data_path = Path(args.data).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    frame, data_report = load_issues(data_path)
    print(
        f"Loaded {data_report['valid_resolved_rows']} eligible resolved issues; "
        f"bands={data_report['band_counts']}",
        flush=True,
    )
    evaluation, cutoff = evaluate_chronologically(frame)
    x_columns = ["text", *METADATA_COLUMNS]

    # After a strictly later-period evaluation, refit on all eligible rows for the app.
    final_pipeline = make_pipeline(balance_classes=True)
    print("Refitting on all eligible issues for the app...", flush=True)
    final_pipeline.fit(frame[x_columns], frame["duration_band"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "pipeline": final_pipeline,
        "labels": LABELS,
        "metadata": {
            "target": "Resolution duration band, conditional on eventual resolution",
            "cutoffs_days": {"short_max": 5, "standard_max": 30},
            "test_cutoff": cutoff.isoformat(),
            "metrics": evaluation["metrics"],
            "data_report": data_report,
            "scikit_learn_version": sklearn.__version__,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }
    joblib.dump(bundle, output_path, compress=3)

    report_path = output_path.with_name("evaluation_report.json")
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(bundle["metadata"], f, indent=2, default=str)

    print(f"Eligible rows: {data_report['valid_resolved_rows']}")
    print(f"Band counts: {data_report['band_counts']}")
    print(f"Chronological test cutoff: {cutoff}")
    print("Later-period test metrics (balanced logistic):")
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
        print(f"  {key}: {evaluation['metrics'][key]:.4f}")
    print(
        "Majority-baseline accuracy: "
        f"{evaluation['metrics']['majority_baseline']['accuracy']:.4f}"
    )
    unbalanced = evaluation["metrics"]["unbalanced_logistic"]
    print("Unbalanced logistic comparison:")
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
        print(f"  {key}: {unbalanced[key]:.4f}")
    print(f"Saved model: {output_path}")
    print(f"Saved evaluation report: {report_path}")


if __name__ == "__main__":
    main()
