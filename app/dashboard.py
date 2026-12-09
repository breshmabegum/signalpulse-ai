"""Interactive Streamlit Dashboard for SignalPulse AI."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/dashboard.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evals.run_evals import run_evaluation_suite
from src.data_generator import generate_signal_dataset
from src.ml.pipeline import run_signal_pipeline
from src.schemas import SignalTicket

st.set_page_config(
    page_title="SignalPulse AI | Customer Signal & Anomaly Intelligence",
    page_icon="📡",
    layout="wide",
)

st.title("📡 SignalPulse AI")
st.caption(
    "Autonomous Customer Signal Clustering, Time-Series Spike Detection & Citation-Verified Root-Cause Engine"
)

with st.sidebar:
    st.header("Configuration")
    source_mode = st.radio("Data Source", ["Incident Simulator", "Upload CSV"])
    inject_spikes = True
    days = 7
    uploaded_file = None

    if source_mode == "Incident Simulator":
        days = st.slider("History Window (Days)", min_value=3, max_value=14, value=7)
        inject_spikes = st.checkbox("Inject Realistic Outage Spikes", value=True)
    else:
        uploaded_file = st.file_uploader(
            "Upload CSV (columns: ticket_id, timestamp, text, [channel, user_tier, app_version])",
            type=["csv"],
        )

    st.divider()
    z_threshold = st.slider("Spike Z-Score Threshold", min_value=1.5, max_value=4.5, value=2.5, step=0.1)
    max_clusters = st.slider("Max Semantic Clusters", min_value=3, max_value=12, value=8)

    st.divider()
    provider = st.selectbox("Root-Cause Agent Mode", ["local", "gemini", "groq", "openai"])
    if provider != "local":
        api_key = st.text_input(f"{provider.upper()} API Key (optional)", type="password")
        if api_key:
            os.environ[f"{provider.upper()}_API_KEY"] = api_key

    run_btn = st.button("Run SignalPulse Analysis", type="primary", use_container_width=True)


def _load_tickets_from_csv(file_obj) -> list[SignalTicket]:
    df = pd.read_csv(file_obj)
    required = {"text"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must include at least a 'text' column.")
    tickets: list[SignalTicket] = []
    for idx, row in df.iterrows():
        ts = pd.to_datetime(row.get("timestamp", pd.Timestamp.utcnow()), utc=True).to_pydatetime()
        tier = str(row.get("user_tier", "free")).lower()
        if tier not in {"free", "pro", "enterprise"}:
            tier = "free"
        tickets.append(
            SignalTicket(
                ticket_id=str(row.get("ticket_id", f"CSV-{idx + 1:04d}")),
                timestamp=ts,
                text=str(row["text"]),
                channel=str(row.get("channel", "support")),
                user_tier=tier,  # type: ignore[arg-type]
                app_version=str(row.get("app_version", "unknown")),
            )
        )
    return tickets


if "last_result" not in st.session_state or run_btn:
    with st.spinner("Clustering signals, scanning time-series spikes, and verifying citations..."):
        if source_mode == "Upload CSV" and uploaded_file is not None:
            tickets = _load_tickets_from_csv(uploaded_file)
        else:
            tickets, _ = generate_signal_dataset(days=days, inject_spikes=inject_spikes, seed=42)
        st.session_state["last_result"] = run_signal_pipeline(
            tickets=tickets,
            z_threshold=z_threshold,
            max_clusters=max_clusters,
            llm_provider=provider,
            persist=True,
        )

result = st.session_state["last_result"]

# KPI Metrics Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Signals", f"{result.total_tickets:,}")
k2.metric("Discovered Clusters", result.num_clusters)
k3.metric("Active Spike Windows", result.anomaly_count)
k4.metric("Silhouette Score", f"{result.silhouette_score:.3f}")
k5.metric("Citation Grounding", f"{result.avg_grounding_score:.0%}")

tab_overview, tab_reports, tab_evals = st.tabs(
    ["Signal Map & Spikes", "Root-Cause & Jira Drafts", "Automated Eval Scorecard"]
)

with tab_overview:
    c_left, c_right = st.columns(2)

    cluster_label_map = {c.cluster_id: c.label for c in result.clusters}
    points_df = pd.DataFrame([p.model_dump() for p in result.points])
    points_df["cluster_name"] = points_df["cluster_id"].map(cluster_label_map)

    with c_left:
        st.subheader("Semantic Signal Clusters (TF-IDF + SVD)")
        fig_scatter = px.scatter(
            points_df,
            x="x",
            y="y",
            color="cluster_name",
            hover_data=["ticket_id", "user_tier", "text_preview"],
            template="plotly_dark",
            height=420,
        )
        fig_scatter.update_layout(legend_title_text="Cluster", margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with c_right:
        st.subheader("Hourly Volume Spike Detection")
        if result.spikes:
            spikes_df = pd.DataFrame([s.model_dump() for s in result.spikes])
            fig_spikes = px.scatter(
                spikes_df,
                x="bucket_time",
                y="observed_count",
                size="multiplier",
                color="is_anomaly",
                hover_data=["cluster_label", "baseline_mean", "z_score", "multiplier"],
                color_discrete_map={True: "#ff4b4b", False: "#4da6ff"},
                template="plotly_dark",
                height=420,
            )
            fig_spikes.update_layout(margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_spikes, use_container_width=True)
        else:
            st.info("No spike windows evaluated for this dataset size.")

    st.subheader("Cluster Prioritization Table")
    clusters_df = pd.DataFrame(
        [
            {
                "Cluster": c.label,
                "Tickets": c.ticket_count,
                "Active Spike": "SPIKE" if c.has_active_spike else "Normal",
                "Peak Z-Score": c.peak_z_score,
                "Multiplier": f"{c.peak_multiplier:.1f}x",
                "Enterprise %": f"{c.enterprise_share:.0%}",
                "Impact Score": c.impact_score,
            }
            for c in result.clusters
        ]
    )
    st.dataframe(clusters_df, use_container_width=True, hide_index=True)

with tab_reports:
    st.subheader("Citation-Verified Root-Cause Reports & Jira Tickets")
    for report in result.reports:
        badge = "🔴" if report.severity == "critical" else ("🟠" if report.severity == "high" else "🟢")
        header = (
            f"{badge} [{report.severity.upper()}] {report.cluster_label} "
            f"— Impact: {report.impact_score}/100 | Grounding: {report.grounding_score:.0%}"
        )
        with st.expander(header, expanded=(report.severity in {"critical", "high"})):
            st.markdown(f"**Affected Surface:** `{report.affected_surface}`  |  **Provider:** `{report.provider_used}`")
            st.markdown(f"**Root Cause:** {report.root_cause_summary}")
            st.markdown(f"**Recommended Fix:** {report.recommended_fix}")

            st.markdown("**Verified Customer Citations:**")
            for cit in report.citations:
                status = "✅ Verified" if cit.verified else "⚠️ Unverified"
                st.markdown(f"- `{cit.ticket_id}` ({status}): *{cit.excerpt}*")

            st.markdown("**Ready-to-File Jira / GitHub Issue:**")
            st.code(f"Title: {report.jira_title}\n\n{report.jira_body}", language="markdown")

with tab_evals:
    st.subheader("Automated ML & LLM Evaluation Harness")
    st.write(
        "Runs SignalPulse across multiple seeded outage scenarios + a zero-spike negative control "
        "to verify clustering separation, spike F1 score, and zero-hallucination citation grounding."
    )
    if st.button("Run Benchmark Suite"):
        with st.spinner("Running multi-scenario evaluation suite..."):
            scorecard = run_evaluation_suite()
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Spike F1 Score", f"{scorecard.spike_f1:.2%}")
        e2.metric("Quiet-Stream False Positives", scorecard.quiet_stream_false_positives)
        e3.metric("Avg Citation Grounding", f"{scorecard.avg_grounding_score:.2%}")
        e4.metric("Avg Latency", f"{scorecard.avg_latency_ms:.0f} ms")
        st.json(scorecard.__dict__)
