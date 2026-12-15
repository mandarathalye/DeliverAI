from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "artifacts" / "issue_duration_model.joblib"
LABELS = ["Short", "Standard", "Long"]
ISSUE_TYPES = [
    "Brainstorming",
    "Bug",
    "Dependency",
    "Dependency upgrade",
    "Documentation",
    "Epic",
    "Improvement",
    "New Feature",
    "Question",
    "RTC",
    "Request",
    "Story",
    "Sub-task",
    "Suitable Name Search",
    "Task",
    "Technical Debt",
    "Technical task",
    "Test",
    "Umbrella",
    "Wish",
]
PRIORITIES = [
    "Blocker",
    "Critical",
    "High",
    "Low",
    "Major",
    "Minor",
    "Normal",
    "Not a Priority",
    "P0",
    "P1",
    "P2",
    "P3",
    "P4",
    "Trivial",
    "Unknown",
    "Urgent",
]

st.set_page_config(
    page_title="Apache Jira Duration Estimator",
    page_icon="🧭",
    layout="centered",
)


@st.cache_resource
def load_bundle(path: str):
    return joblib.load(path)


st.title("Apache Jira Resolution-Time Estimator")
st.write(
    "Estimate a duration band from an issue's summary, description, project, "
    "type, and priority."
)
st.caption(
    "Short: up to 5 calendar days · Standard: 6–30 days · Long: over 30 days"
)

if not MODEL_PATH.exists():
    st.error("The trained model is not installed yet.")
    st.code(
        'python train_model.py --data "C:\\path\\to\\issues_dttime_50k.csv"',
        language="powershell",
    )
    st.stop()

bundle = load_bundle(str(MODEL_PATH))
pipeline = bundle["pipeline"]
metadata = bundle.get("metadata", {})
metadata_encoder = pipeline.named_steps["features"].named_transformers_["metadata"]
project_keys = [str(key) for key in metadata_encoder.categories_[0]]
project_keys = ["Unknown", *[key for key in project_keys if key != "Unknown"]]

with st.sidebar:
    st.header("Model evaluation")
    metrics = metadata.get("metrics", {})
    if metrics:
        st.metric("Later-period test accuracy", f"{metrics.get('accuracy', 0):.1%}")
        baseline = metrics.get("majority_baseline", {})
        if baseline:
            st.metric("Majority baseline accuracy", f"{baseline.get('accuracy', 0):.1%}")
        st.metric("Macro F1", f"{metrics.get('macro_f1', 0):.3f}")
        st.metric("Balanced accuracy", f"{metrics.get('balanced_accuracy', 0):.1%}")
        report = metrics.get("classification_report", {})
        recall_summary = {
            band: f"{report.get(band, {}).get('recall', 0):.1%}"
            for band in LABELS
        }
        st.caption(f"Test recall by band: {recall_summary}")
        cutoff = metadata.get("test_cutoff")
        if cutoff:
            st.caption(f"Test issues created on or after {cutoff[:10]}")
    else:
        st.info("Evaluation metrics are unavailable in this model file.")

with st.form("issue_form"):
    summary = st.text_input("Issue summary", max_chars=500)
    description = st.text_area("Issue description", height=180, max_chars=12000)
    project_key = st.selectbox(
        "Project key",
        project_keys,
        help="Search for a project key from the training data, or leave as Unknown.",
    )
    left, right = st.columns(2)
    with left:
        issue_type = st.selectbox(
            "Issue type", ISSUE_TYPES, index=ISSUE_TYPES.index("Bug")
        )
    with right:
        priority = st.selectbox(
            "Priority", PRIORITIES, index=PRIORITIES.index("Major")
        )
    submitted = st.form_submit_button("Estimate duration", type="primary")

if submitted:
    if not summary.strip():
        st.warning("Add an issue summary before estimating.")
    else:
        row = pd.DataFrame(
            [
                {
                    "text": f"{summary.strip()} {description.strip()}".strip(),
                    "project.key": project_key,
                    "issuetype.name": issue_type,
                    "priority.name": priority,
                }
            ]
        )
        prediction = pipeline.predict(row)[0]
        probabilities = pipeline.predict_proba(row)[0]
        class_names = list(pipeline.classes_)
        probability_map = dict(zip(class_names, probabilities))

        st.subheader("Estimated resolution time")
        st.success(f"**{prediction}**")
        confidence = float(probability_map.get(prediction, 0.0))
        st.write(f"Model confidence for this band: **{confidence:.1%}**")
        probability_table = pd.DataFrame(
            {"Duration band": class_names, "Probability": probabilities}
        ).sort_values("Probability", ascending=False)
        probability_table["Probability"] = probability_table["Probability"].map(
            lambda value: f"{float(value):.1%}"
        )
        st.dataframe(
            probability_table,
            hide_index=True,
            use_container_width=True,
        )
        st.caption("Probabilities are model estimates and have not been separately calibrated.")

st.divider()
st.caption(
    "This estimate is based on historical Apache Jira issues that were eventually "
    "resolved. The source contains issue snapshots rather than verified creation-time "
    "versions, so some inputs may have changed after an issue was filed. Treat this "
    "as a retrospective planning aid, not a promised completion date or a guarantee "
    "that the result transfers to another project or team."
)
