from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="DeliverAI | Delivery Intelligence", page_icon="🧭", layout="wide")

st.sidebar.title("DeliverAI")
page = st.sidebar.radio(
    "Workspace",
    ["Program Intelligence", "Issue Duration Estimator"],
    help="Program Intelligence provides portfolio-level indicators. The issue estimator is the existing ML model.",
)

if page == "Program Intelligence":
    from program_intelligence import render_program_intelligence
    render_program_intelligence()
else:
    import issue_estimator
