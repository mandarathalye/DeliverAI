# DeliverAI — Jira Delivery Intelligence

A Streamlit capstone workspace with portfolio-level program intelligence and an issue-level estimator. The existing model estimates whether an Apache Jira issue will take
up to 5 days, 6–30 days, or more than 30 days to resolve. The model uses the
issue summary, description, project key, issue type, and priority.

The model is trained only on issues that were eventually resolved. Its output is
a historical planning estimate, not a promised completion date or an estimate
of whether an unresolved issue will eventually close. The source is a snapshot;
it does not prove that summary, description, priority, or issue type are exactly
as they appeared at issue creation. Treat predictions as a retrospective
baseline until creation-time feature history is verified.

## 1. Install dependencies

Use Python 3.10 or newer. From this folder, create and activate a virtual
environment, then install the packages:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 2. Train and evaluate the model

The CSV stays outside the app repository. Point the training script to the
corrected Orange export:

```powershell
python train_model.py --data "C:\Users\mandar\Downloads\Kaggle archive\Dataset\Selected_50k\issues_dttime_50k.csv"
```

The script skips Orange's two metadata rows, removes rows without valid
created/resolution dates, creates the 5/30-day target, evaluates on the newest
20% of issues by creation date, and then refits the pipeline on all eligible
resolved issues. It writes:

- `artifacts/issue_duration_model.joblib` — model used by the app
- `artifacts/evaluation_report.json` — later-period test metrics and data counts

Current run summary (45,158 eligible issues; 9,032 later-period test issues;
test cutoff 2019-04-25): balanced Logistic Regression reached 42.8% accuracy,
42.1% balanced accuracy, and 0.422 macro F1. The majority-class baseline had
40.0% accuracy. The unbalanced Logistic Regression had higher accuracy (44.4%)
but lower macro F1 (0.370) and only 11.2% recall on Standard issues. We keep the
balanced model for the demo because the goal is to distinguish all three bands.
These are retrospective estimates from a sampled Apache Jira dataset, not a
guarantee of future or cross-project performance.

The evaluation split is chronological. The final app model is refit on all
eligible rows after that evaluation.

## 3. Program Intelligence dashboard\n\nThe app now includes a **Program Intelligence** workspace alongside the original **Issue Duration Estimator**. Upload `issues_dttime_50k.csv` (50,000 Jira issues) to start; `changelog.csv` and `issuelinks.csv` are optional inputs for the additional modules. Orange type/meta rows are skipped automatically when detected. The Project selector filters the selected portfolio across the dashboard.\n\nThe dashboard includes data-quality coverage, historical monthly resolution throughput, median time to resolution, and the following modules:\n\n- **Program Health:** open work, aging, resolution rate, and transparent heuristic attention flags.\n- **Delivery Forecast:** issue creation trends, open-work aging buckets, and project-level historical summaries. This is descriptive rather than a committed completion-date forecast.\n- **Scope Volatility:** change-history event rates and field-change signals by project. The bands are relative to the selected portfolio.\n- **Dependency Risk:** cross-project linked issues with open endpoints, where Jira issue identifiers can be matched. A link is treated as a risk signal, not proof of a blocking dependency.\n\nCSV files are processed in the Streamlit session and are not committed to this repository. Column names are inferred from common Apache Jira exports. The dashboard automatically skips the two leading Orange metadata rows (type and meta) when detected in the 50k export. If your export uses numeric issue IDs, include the `id` field in `issues_dttime_50k.csv` so changelog and issue-link rows can be joined.\n\n**Important:** These are first-release descriptive analytics and heuristic flags, not validated predictive models. No delivery forecast accuracy or dependency-risk model performance is claimed. Validate the column mappings and results against the full dataset before using them for operational decisions.\n\n
### Load directly from Kaggle

The Program Intelligence workspace supports either a local CSV upload or a direct
download from the Kaggle dataset
`mandarathalye/apache-issues-comments-changelog-jira`.

1. Create a Kaggle API token from your Kaggle account settings.
2. In Streamlit Community Cloud, open the app's **Settings → Secrets** and add:
   ```toml
   KAGGLE_USERNAME = "your-kaggle-username"
   KAGGLE_KEY = "your-kaggle-api-key"
   ```
3. Alternatively, enter the username and API key in the app's Kaggle connection
   form. Session-entered credentials are not saved by DeliverAI.
4. Choose the issues CSV and optional `changelog.csv` and `issuelinks.csv`,
   then select **Load selected Kaggle files**.

DeliverAI prefers `issues_dttime_50k.csv` or another 50k-named sample when
available. If only a large full `issues.csv` is available, the app warns before
download because the full source may exceed Streamlit Cloud memory limits.
Files are downloaded individually, read into the current session, and are not
committed to GitHub. Kaggle credentials must never be added to repository code
or committed files.

## 4. Run locally

```powershell
streamlit run app.py
```

Enter a summary, description, project key, issue type, and priority. The app
shows the predicted duration band and each band's estimated probability.

## 5. Deploy to Streamlit Community Cloud

1. Train the model locally as above.
2. Put this app folder in a GitHub repository. Include `app.py`,
   `train_model.py`, `requirements.txt`, and the generated model artifact under
   `artifacts/`. Do **not** upload the source CSVs.
3. In Streamlit Community Cloud, create an app from that GitHub repository and
   choose `app.py` as the entry point.

The hosted app needs the model artifact, but not the 50,000-row CSV. Check the
artifact size before committing it to GitHub.

## Evaluation notes

- Target bands use elapsed calendar days: Short ≤5, Standard >5 and ≤30, Long >30.
- The training file is an issue sample, not a complete representation of all
  Apache Jira activity.
- Current priority and issue type may have changed after issue creation. Treat
  those fields as historical snapshot features when interpreting the results.
- A later-period test is more realistic than random cross-validation, but the
  model may still learn project-specific patterns that do not transfer to other
  teams.
