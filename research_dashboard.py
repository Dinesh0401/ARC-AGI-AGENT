"""Read-only viewer for measured synthetic experiments."""
import json
import pandas as pd
import streamlit as st
from analysis.research_results import summarize_report

st.set_page_config(page_title="ARC Research Results", layout="wide")
st.title("ARC Research Results")
st.caption("Synthetic experimental evidence only — not official ARC-AGI scores.")
upload = st.file_uploader("Upload benchmark JSON exported by GitHub Actions", type=["json"])
if upload is None:
    st.info("Run the navigation or transfer benchmark and upload its JSON report.")
    st.stop()
try:
    report = json.load(upload)
    summary = pd.DataFrame(summarize_report(report))
except (ValueError, TypeError, KeyError, AttributeError) as exc:
    st.error(f"Invalid report: {exc}")
    st.stop()
st.subheader(str(report.get("task", "Synthetic task")))
st.json(report.get("config", {}))
st.dataframe(summary, hide_index=True)
st.bar_chart(summary.set_index("policy")["win_rate"])
st.bar_chart(summary.set_index("policy")["mean_steps"])
if report.get("paired_cognitive_vs_random") is not None:
    st.subheader("Paired comparison")
    st.json(report["paired_cognitive_vs_random"])
    st.caption("Bootstrap interval describes the sampled tasks; not proof of broad generalization.")
episodes = pd.DataFrame(report["episodes"])
selected = st.multiselect("Filter policies", summary["policy"].tolist(), default=summary["policy"].tolist())
filtered = episodes[episodes["policy"].isin(selected)]
st.dataframe(filtered, hide_index=True)
st.download_button("Export filtered episodes", filtered.to_csv(index=False), "episodes.csv", "text/csv")
