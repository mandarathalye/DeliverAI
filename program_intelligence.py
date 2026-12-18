from __future__ import annotations

from io import BytesIO
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from kaggle_source import DATASET_REF, choose_file, download_csv, file_size_bytes, list_dataset_files


ALIASES = {
    "project": ["project.key", "project", "project_key", "projectkey"],
    "key": ["key", "issuekey", "issue_key"],
    "created": ["created", "createddate", "created_at"],
    "resolved": ["resolutiondate", "resolved", "resolveddate", "resolved_at"],
    "status": ["status.name", "status", "status_name"],
    "status_category": ["statusCategory.name", "status_category", "statuscategoryname"],
    "type": ["issuetype.name", "issuetype", "issue_type", "type"],
    "priority": ["priority.name", "priority", "priority_name"],
    "id": ["id", "issue_id", "issueid"],
    "summary": ["summary", "title"],
    "issue_id": ["issue_id", "issueid", "id"],
    "field": ["field", "fieldname", "field_name"],
    "event_date": ["created", "created_at", "date", "timestamp"],
    "from": ["fromstring", "from_string", "from"],
    "to": ["tostring", "to_string", "to"],
}


def _norm(value: Any) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def _col(frame: pd.DataFrame, name: str) -> str | None:
    lookup = {_norm(c): c for c in frame.columns}
    for candidate in ALIASES.get(name, [name]):
        if _norm(candidate) in lookup:
            return lookup[_norm(candidate)]
    return None


def _read(upload) -> pd.DataFrame | None:
    if upload is None:
        return None
    try:
        data = pd.read_csv(upload, low_memory=False)
        # Orange data exports may prepend two metadata rows ("string"/"continuous"
        # type row followed by a "meta" row). Remove them when detected.
        if len(data) >= 2:
            first = data.iloc[0].astype(str).str.strip().str.lower()
            second = data.iloc[1].astype(str).str.strip().str.lower()
            has_type_row = first.isin({"string", "continuous", "discrete", "time", "numeric"}).any()
            has_meta_row = second.eq("meta").any()
            if has_type_row and has_meta_row:
                data = data.iloc[2:].reset_index(drop=True)
        return data
    except Exception as exc:
        st.error(f"Could not read {upload.name}: {exc}")
        return None


def _date(frame: pd.DataFrame, col: str | None) -> pd.Series:
    if not col:
        return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    return pd.to_datetime(frame[col], errors="coerce", utc=True).dt.tz_convert(None)


def _prepare_issues(raw: pd.DataFrame) -> pd.DataFrame:
    f = raw.copy()
    mapping = {k: _col(f, k) for k in ["project", "key", "id", "created", "resolved", "status", "status_category", "type", "priority", "summary"]}
    for key, source in mapping.items():
        f[key] = f[source] if source else "Unknown"
    f["created_dt"] = _date(f, mapping["created"])
    f["resolved_dt"] = _date(f, mapping["resolved"])
    f["status_text"] = f["status"].fillna("Unknown").astype(str)
    f["status_category_text"] = f["status_category"].fillna("").astype(str)
    f["project"] = f["project"].fillna("Unknown").astype(str)
    f["key"] = f["key"].fillna("").astype(str)
    f["issue_id"] = f["id"].fillna("").astype(str)
    f["is_resolved"] = (
        f["resolved_dt"].notna()
        | f["status_category_text"].str.lower().eq("done")
        | f["status_text"].str.lower().str.contains(r"closed|resolved|done", regex=True)
    )
    now = pd.Timestamp.utcnow().tz_localize(None)
    f["age_days"] = (f["resolved_dt"].fillna(now) - f["created_dt"]).dt.total_seconds() / 86400
    f["duration_days"] = (f["resolved_dt"] - f["created_dt"]).dt.total_seconds() / 86400
    return f


def _project_filter(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    projects = sorted(frame["project"].dropna().astype(str).unique().tolist())
    options = ["All projects"] + projects
    selected = st.selectbox("Project", options, key="deliverai_project_select")
    if selected != "All projects":
        return frame.loc[frame["project"].eq(selected)].copy(), selected
    return frame.copy(), selected


def _kpis(frame: pd.DataFrame) -> None:
    total = len(frame)
    unresolved = int((~frame["is_resolved"]).sum())
    resolved = total - unresolved
    overdue = int((~frame["is_resolved"] & frame["age_days"].gt(30)).sum())
    a, b, c, d = st.columns(4)
    a.metric("Issues in scope", f"{total:,}")
    b.metric("Resolved", f"{resolved:,}", f"{resolved / total:.1%}" if total else "—")
    c.metric("Open issues", f"{unresolved:,}")
    d.metric("Open >30 days", f"{overdue:,}")


def _delivery(frame: pd.DataFrame) -> None:
    st.subheader("1. Historical Delivery Forecasting")
    st.caption("Portfolio-level historical throughput and aging indicators. Forecasts are descriptive until sprint/release commitment history is supplied.")
    monthly = frame.dropna(subset=["created_dt"]).copy()
    if monthly.empty:
        st.warning("A valid created-date column is required for delivery trends.")
        return
    monthly["created_month"] = monthly["created_dt"].dt.to_period("M").astype(str)
    trend = monthly.groupby(["created_month", "is_resolved"]).size().reset_index(name="issues")
    trend["state"] = trend["is_resolved"].map({True: "Resolved", False: "Open"})
    fig = px.bar(trend, x="created_month", y="issues", color="state", barmode="group", title="Issues by creation month and current resolution state")
    st.plotly_chart(fig, use_container_width=True)

    completed = frame.dropna(subset=["resolved_dt"]).copy()
    if not completed.empty:
        completed["resolved_month"] = completed["resolved_dt"].dt.to_period("M").astype(str)
        throughput = completed.groupby("resolved_month").size().rename("completed_issues").reset_index()
        st.plotly_chart(
            px.line(throughput, x="resolved_month", y="completed_issues", markers=True,
                    title="Historical monthly resolution throughput"),
            use_container_width=True,
        )
        median_cycle = completed["duration_days"].median()
        st.metric("Median time to resolution", f"{median_cycle:,.1f} days" if pd.notna(median_cycle) else "—")
    else:
        st.info("No valid resolution dates are available for throughput analysis.")
    aging = frame.loc[~frame["is_resolved"]].copy()
    if not aging.empty:
        aging["age_bucket"] = pd.cut(aging["age_days"], [-1, 7, 30, 60, 90, float("inf")], labels=["0–7d", "8–30d", "31–60d", "61–90d", "90d+"])
        buckets = aging["age_bucket"].value_counts(sort=False).rename_axis("Age").reset_index(name="Open issues")
        st.plotly_chart(px.bar(buckets, x="Age", y="Open issues", title="Open issue aging"), use_container_width=True)
    else:
        st.info("No open issues in the selected scope.")
    summary = frame.groupby("project").agg(issues=("key", "size"), resolved=("is_resolved", "sum"), median_age_days=("age_days", "median")).reset_index()
    summary["resolution_rate"] = summary["resolved"] / summary["issues"].clip(lower=1)
    st.dataframe(summary.sort_values(["resolution_rate", "issues"], ascending=[True, False]), use_container_width=True, hide_index=True)


def _scope(frame: pd.DataFrame, changelog: pd.DataFrame | None) -> None:
    st.subheader("2. Scope Volatility Radar")
    st.caption("Uses available Jira change-history events as proxies for scope movement; not all field changes represent approved scope changes.")
    if changelog is None or changelog.empty:
        st.info("Upload changelog.csv to calculate change activity by project.")
        return
    field_col, issue_col = _col(changelog, "field"), _col(changelog, "issue_id")
    if issue_col is None:
        issue_col = _col(changelog, "key")
    match_col = "issue_id" if _norm(issue_col or "") in {_norm("issue_id"), _norm("id")} else "key"
    if issue_col is None:
        st.warning("Changelog needs an issue_id or issue key column to associate changes with projects.")
        return
    changes = changelog.copy()
    changes["_issue"] = changes[issue_col].astype(str)
    issues = frame[["key", "issue_id", "project"]].drop_duplicates()
    issues["_issue"] = issues[match_col].astype(str)
    changes = changes.merge(issues[["_issue", "project"]], on="_issue", how="inner")
    if changes.empty:
        st.warning("No changelog rows matched the uploaded issue keys. Check whether issue_id refers to the Jira issue key or numeric ID.")
        return
    if field_col:
        changes["_field"] = changes[field_col].fillna("Unknown").astype(str)
    else:
        changes["_field"] = "Unclassified change"
    volatile_fields = changes["_field"].str.lower().str.contains("fix version|version|sprint|story point|priority|issuetype|summary|component|assignee|status", regex=True)
    changes["_scope_signal"] = volatile_fields
    rollup = changes.groupby("project").agg(change_events=("_field", "size"), scope_signals=("_scope_signal", "sum")).reset_index()
    issue_counts = frame.groupby("project").size().rename("issues")
    rollup = rollup.join(issue_counts, on="project")
    rollup["changes_per_issue"] = rollup["change_events"] / rollup["issues"].clip(lower=1)
    rollup["scope_signals_per_issue"] = rollup["scope_signals"] / rollup["issues"].clip(lower=1)
    q1, q2 = rollup["scope_signals_per_issue"].quantile([.33, .67]).tolist()
    rollup["volatility"] = rollup["scope_signals_per_issue"].apply(lambda x: "High" if x > q2 else ("Medium" if x > q1 else "Low"))
    st.plotly_chart(px.bar(rollup.sort_values("scope_signals_per_issue", ascending=False), x="project", y="scope_signals_per_issue", color="volatility", title="Scope-related change signals per issue"), use_container_width=True)
    st.dataframe(rollup.sort_values("scope_signals_per_issue", ascending=False), use_container_width=True, hide_index=True)
    st.caption("Volatility bands are relative to the currently selected portfolio, not universal risk thresholds.")


def _dependencies(frame: pd.DataFrame, links: pd.DataFrame | None) -> None:
    st.subheader("3. Cross-Project Dependency Risk")
    st.caption("Maps linked issues to their current status and project. Jira issue links do not necessarily encode a delivery dependency.")
    if links is None or links.empty:
        st.info("Upload issuelinks.csv to analyze linked work.")
        return
    cols = list(links.columns)
    lower = {_norm(c): c for c in cols}
    left_col = next((lower[k] for k in [
        "issueid", "issuekey", "sourceissueid", "sourceissuekey",
        "source", "inwardissueid", "outwardissueid"
    ] if k in lower), None)
    right_col = next((lower[k] for k in [
        "linkedissueid", "linkedissuekey", "destinationissueid",
        "destinationissuekey", "destination", "target", "targetissueid",
        "inwardissueid", "outwardissueid"
    ] if k in lower and lower[k] != left_col), None)
    if left_col is None or right_col is None:
        st.warning("Could not identify both issue endpoints in issuelinks.csv.")
        st.write("Available columns:", cols)
        return

    # Match either Jira issue keys or numeric Jira IDs. Kaggle/Jira link exports
    # commonly mix these representations across endpoint columns.
    issue_lookup = frame[["key", "issue_id", "project", "status_text", "is_resolved"]].copy()
    issue_lookup["key"] = issue_lookup["key"].astype(str).str.strip()
    issue_lookup["issue_id"] = issue_lookup["issue_id"].astype(str).str.replace(r"\\.0$", "", regex=True).str.strip()
    key_lookup = issue_lookup.rename(columns={
        "key": "_token", "project": "source_project",
        "status_text": "source_status", "is_resolved": "source_resolved"
    })[["_token", "source_project", "source_status", "source_resolved"]]
    id_lookup = issue_lookup.rename(columns={
        "issue_id": "_token", "project": "source_project",
        "status_text": "source_status", "is_resolved": "source_resolved"
    })[["_token", "source_project", "source_status", "source_resolved"]]
    lookup = pd.concat([key_lookup, id_lookup], ignore_index=True)
    lookup = lookup.loc[lookup["_token"].ne("") & lookup["_token"].ne("nan")].drop_duplicates("_token")

    edges = links.copy()
    edges["_left"] = edges[left_col].astype(str).str.replace(r"\\.0$", "", regex=True).str.strip()
    edges["_right"] = edges[right_col].astype(str).str.replace(r"\\.0$", "", regex=True).str.strip()
    left = lookup.rename(columns={
        "_token": "_left", "source_project": "source_project",
        "source_status": "source_status", "source_resolved": "source_resolved"
    })
    right = lookup.rename(columns={
        "_token": "_right", "source_project": "target_project",
        "source_status": "target_status", "source_resolved": "target_resolved"
    })
    edges = edges.merge(left, on="_left", how="left").merge(right, on="_right", how="left")
    edges = edges.dropna(subset=["source_project", "target_project"])
    if edges.empty:
        st.warning("No link endpoints matched issue keys or numeric IDs in the uploaded issues sample.")
        return
    edges["cross_project"] = edges["source_project"] != edges["target_project"]
    edges["open_endpoint"] = (~edges["source_resolved"]) | (~edges["target_resolved"])
    edges["risk_signal"] = edges["cross_project"] & edges["open_endpoint"]
    a, b, c = st.columns(3)
    a.metric("Matched links", f"{len(edges):,}")
    b.metric("Cross-project links", f"{int(edges['cross_project'].sum()):,}")
    c.metric("Cross-project links with open work", f"{int(edges['risk_signal'].sum()):,}")
    risky = edges.loc[edges["risk_signal"]].copy()
    if not risky.empty:
        st.dataframe(risky[["_left", "_right", "source_project", "source_status", "target_project", "target_status"]].head(500), use_container_width=True, hide_index=True)
        counts = risky.groupby(["source_project", "target_project"]).size().reset_index(name="open_link_count")
        st.plotly_chart(px.bar(counts.sort_values("open_link_count", ascending=False).head(20), x="source_project", y="open_link_count", color="target_project", title="Cross-project open-link hotspots"), use_container_width=True)
    else:
        st.success("No cross-project links with open endpoints were found in the matched records.")


def render_program_intelligence() -> None:
    st.title("DeliverAI | Program Intelligence")
    st.write("A Jira-based decision-support workspace for delivery predictability, scope movement, and cross-project dependencies.")
    source_mode = st.radio("Data source", ["Kaggle dataset", "Upload from computer"], horizontal=True, key="pi_source_mode")
    issues_file = change_file = links_file = None
    kaggle_raw = None
    if source_mode == "Kaggle dataset":
        with st.expander("Connect to Kaggle", expanded=not bool(st.session_state.get("kaggle_file_listing"))):
            st.write(f"Dataset: [{DATASET_REF}](https://www.kaggle.com/datasets/{DATASET_REF})")
            st.caption("Enter your Kaggle API credentials. They are used only for this Streamlit session and are not stored in GitHub.")
            try:
                secret_user = st.secrets.get("KAGGLE_USERNAME", "")
                secret_key = st.secrets.get("KAGGLE_KEY", "")
            except Exception:
                secret_user, secret_key = "", ""
            kaggle_user = st.text_input("Kaggle username", value=secret_user, key="pi_kaggle_user")
            kaggle_key = st.text_input("Kaggle API key", value=secret_key, type="password", key="pi_kaggle_key")
            if st.button("Connect and inspect dataset", type="primary", key="pi_kaggle_connect"):
                if not kaggle_user or not kaggle_key:
                    st.error("Enter your Kaggle username and API key, or configure KAGGLE_USERNAME and KAGGLE_KEY in Streamlit Secrets.")
                else:
                    try:
                        st.session_state["kaggle_file_listing"] = list_dataset_files(kaggle_user, kaggle_key)
                        st.success(f"Connected. Found {len(st.session_state['kaggle_file_listing'])} dataset files.")
                    except Exception as exc:
                        st.error(f"Could not access the Kaggle dataset: {exc}")
        files = st.session_state.get("kaggle_file_listing", [])
        if files:
            names = [str(item.get("name") or item.get("fileName") or "") for item in files]
            names = [name for name in names if name]
            default_issue = choose_file(files, ("issues_dttime_50k.csv", "issues_50k.csv", "issues_sample_50k.csv", "issues.csv"))
            default_change = choose_file(files, ("changelog.csv",))
            default_links = choose_file(files, ("issuelinks.csv",))
            issue_choice = st.selectbox("Issues file (required)", names, index=names.index(default_issue) if default_issue in names else 0, key="pi_kaggle_issue_file")
            optional_names = ["— Skip —"] + names
            change_choice = st.selectbox("Changelog file (optional)", optional_names, index=optional_names.index(default_change) if default_change in optional_names else 0, key="pi_kaggle_change_file")
            links_choice = st.selectbox("Issue links file (optional)", optional_names, index=optional_names.index(default_links) if default_links in optional_names else 0, key="pi_kaggle_links_file")
            issue_size = file_size_bytes(files, issue_choice)
            if issue_size:
                st.caption(f"Selected issues file size: {issue_size / (1024**2):,.1f} MB")
            allow_large = True
            if issue_size > 500 * 1024 * 1024:
                allow_large = st.checkbox("I understand this issues file exceeds 500 MB and may exceed Streamlit memory limits.", key="pi_allow_large_kaggle")
                st.warning("For this dashboard, prefer the 50k issues sample if it is available. A multi-gigabyte full issues file may not fit in Streamlit Cloud memory.")
            if st.button("Load selected Kaggle files", type="primary", disabled=not allow_large, key="pi_kaggle_load"):
                if not kaggle_user or not kaggle_key:
                    st.error("Kaggle credentials are required to download files.")
                else:
                    try:
                        with st.spinner("Downloading and reading selected Kaggle files..."):
                            st.session_state["kaggle_loaded_issues"] = download_csv(kaggle_user, kaggle_key, issue_choice)
                            st.session_state["kaggle_loaded_changes"] = download_csv(kaggle_user, kaggle_key, change_choice) if change_choice != "— Skip —" else None
                            st.session_state["kaggle_loaded_links"] = download_csv(kaggle_user, kaggle_key, links_choice) if links_choice != "— Skip —" else None
                            st.session_state["kaggle_loaded_file_names"] = [issue_choice, change_choice, links_choice]
                        st.success("Kaggle data loaded into this session.")
                    except Exception as exc:
                        st.error(f"Kaggle download failed: {exc}")
            if st.session_state.get("kaggle_loaded_issues") is not None:
                loaded_names = st.session_state.get("kaggle_loaded_file_names", [])
                st.caption("Loaded: " + ", ".join(name for name in loaded_names if name and name != "— Skip —"))
            kaggle_raw = st.session_state.get("kaggle_loaded_issues")
    else:
        with st.expander("Upload Jira data", expanded=True):
            st.write("Upload the 50,000-issue sample to begin. Changelog and issue links are optional. Files are processed in this session.")
            issues_file = st.file_uploader("Issues CSV (required)", type=["csv"], key="pi_issues")
            col1, col2 = st.columns(2)
            with col1:
                change_file = st.file_uploader("changelog.csv (optional)", type=["csv"], key="pi_changes")
            with col2:
                links_file = st.file_uploader("issuelinks.csv (optional)", type=["csv"], key="pi_links")
    raw = kaggle_raw if kaggle_raw is not None else _read(issues_file)
    if raw is None:
        if source_mode == "Kaggle dataset":
            st.info("Connect to Kaggle and load an issues CSV to begin. The dashboard will infer common Apache Jira columns and skip Orange metadata rows when present.")
        else:
            st.info("Upload an issues CSV to begin. The dashboard will infer common Apache Jira columns and skip Orange metadata rows when present.")
        with st.expander("Expected data"):
            st.code("issues_dttime_50k.csv: key, project.key, created, resolutiondate, status.name, issuetype.name, priority.name\nchangelog.csv: issue_id/key, field, fromString, toString, created\nissuelinks.csv: issue_id, linked_issue_id (or inward_issue_id, outward_issue_id)")
        return
    if _col(raw, "key") is None or _col(raw, "project") is None:
        st.error("The issues file must include an issue key and project key column.")
        st.write("Detected columns:", list(raw.columns))
        return
    frame = _prepare_issues(raw)
    with st.expander("Data quality and coverage", expanded=False):
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Issue rows", f"{len(frame):,}")
        q2.metric("Unique issue keys", f"{frame['key'].nunique():,}")
        q3.metric("Projects", f"{frame['project'].nunique():,}")
        q4.metric("Missing created dates", f"{int(frame['created_dt'].isna().sum()):,}")
        st.write({
            "Duplicate issue keys": int(frame["key"].duplicated().sum()),
            "Missing resolution dates": int(frame["resolved_dt"].isna().sum()),
            "Resolved by date or status": int(frame["is_resolved"].sum()),
            "Open issues": int((~frame["is_resolved"]).sum()),
        })
    selected, _ = _project_filter(frame)
    _kpis(selected)
    if source_mode == "Kaggle dataset":
        change = st.session_state.get("kaggle_loaded_changes")
        links = st.session_state.get("kaggle_loaded_links")
    else:
        change = _read(change_file)
        links = _read(links_file)
    tabs = st.tabs(["Program Health", "Delivery Forecast", "Scope Volatility", "Dependency Risk"])
    with tabs[0]:
        st.subheader("4. Consolidated Program Health")
        health = selected.groupby("project").agg(total_issues=("key", "size"), open_issues=("is_resolved", lambda s: int((~s).sum())), median_open_age_days=("age_days", lambda s: float(s[~selected.loc[s.index, "is_resolved"]].median()) if (~selected.loc[s.index, "is_resolved"]).any() else 0)).reset_index()
        health["resolution_rate"] = (health["total_issues"] - health["open_issues"]) / health["total_issues"].clip(lower=1)
        health["open_over_30d"] = selected.assign(over30=(~selected["is_resolved"] & selected["age_days"].gt(30))).groupby("project")["over30"].sum().values
        health["attention"] = health.apply(lambda r: "High" if r["open_over_30d"] >= 10 or r["resolution_rate"] < .5 else ("Medium" if r["open_issues"] > 0 else "Low"), axis=1)
        st.plotly_chart(px.bar(health, x="project", y="open_issues", color="attention", title="Open work by project"), use_container_width=True)
        st.dataframe(health.sort_values(["attention", "open_issues"], ascending=[True, False]), use_container_width=True, hide_index=True)
        st.caption("Attention labels are transparent heuristic flags for triage, not validated predictive model outputs.")
    with tabs[1]:
        _delivery(selected)
    with tabs[2]:
        _scope(selected, change)
    with tabs[3]:
        _dependencies(selected, links)
