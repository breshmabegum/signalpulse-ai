"""End-to-end SignalPulse ML + Grounded Agent orchestration pipeline."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from src.agent.llm_client import UnifiedLLMClient
from src.agent.root_cause import build_root_cause_report
from src.config import get_settings
from src.ml.anomaly import (
    compute_impact_score,
    compute_ticket_urgency,
    detect_cluster_spikes,
)
from src.ml.clustering import cluster_tickets
from src.schemas import (
    AnalysisResult,
    ClusterPoint,
    ClusterSummary,
    RootCauseReport,
    SignalTicket,
)
from src.storage import SignalStorage


def run_signal_pipeline(
    tickets: list[SignalTicket],
    z_threshold: float = 2.5,
    max_clusters: int = 8,
    llm_provider: str | None = None,
    persist: bool = True,
    storage: SignalStorage | None = None,
) -> AnalysisResult:
    """Execute clustering, time-series spike detection, impact scoring, and root-cause analysis."""
    t0 = time.perf_counter()
    if not tickets:
        raise ValueError("Cannot run SignalPulse pipeline on an empty ticket list.")

    clustering = cluster_tickets(tickets, max_clusters=max_clusters)
    spikes = detect_cluster_spikes(
        tickets=tickets,
        labels=clustering.labels,
        cluster_names=clustering.cluster_names,
        z_threshold=z_threshold,
    )

    # Group tickets and spike windows by cluster_id
    cluster_ticket_map: dict[int, list[SignalTicket]] = {
        cid: [] for cid in clustering.cluster_names
    }
    points: list[ClusterPoint] = []
    for idx, ticket in enumerate(tickets):
        cid = int(clustering.labels[idx])
        cluster_ticket_map[cid].append(ticket)
        points.append(
            ClusterPoint(
                ticket_id=ticket.ticket_id,
                cluster_id=cid,
                x=round(float(clustering.coords_2d[idx, 0]), 4),
                y=round(float(clustering.coords_2d[idx, 1]), 4),
                text_preview=ticket.text[:120],
                user_tier=ticket.user_tier,
                timestamp=ticket.timestamp,
            )
        )

    llm_client = UnifiedLLMClient()
    summaries: list[ClusterSummary] = []
    reports: list[RootCauseReport] = []

    for cid, c_tickets in cluster_ticket_map.items():
        c_spikes = [s for s in spikes if s.cluster_id == cid]
        anomalies = [s for s in c_spikes if s.is_anomaly]
        peak_z = max((s.z_score for s in c_spikes), default=0.0)
        peak_mult = max((s.multiplier for s in c_spikes), default=1.0)
        has_spike = len(anomalies) > 0

        enterprise_share = sum(1 for t in c_tickets if t.user_tier == "enterprise") / len(c_tickets)
        avg_urgency = sum(compute_ticket_urgency(t.text, t.user_tier) for t in c_tickets) / len(c_tickets)
        impact = compute_impact_score(
            ticket_count=len(c_tickets),
            total_tickets=len(tickets),
            enterprise_share=enterprise_share,
            avg_urgency=avg_urgency,
            peak_z_score=peak_z,
        )

        summary = ClusterSummary(
            cluster_id=cid,
            label=clustering.cluster_names[cid],
            keywords=clustering.cluster_keywords[cid],
            ticket_count=len(c_tickets),
            enterprise_share=round(enterprise_share, 3),
            avg_urgency=round(avg_urgency, 3),
            impact_score=impact,
            has_active_spike=has_spike,
            peak_z_score=round(peak_z, 2),
            peak_multiplier=round(peak_mult, 2),
            sample_ticket_ids=[t.ticket_id for t in c_tickets[:5]],
        )
        summaries.append(summary)
        reports.append(
            build_root_cause_report(
                summary=summary,
                cluster_tickets=c_tickets,
                llm_client=llm_client,
                provider_override=llm_provider,
            )
        )

    summaries.sort(key=lambda s: s.impact_score, reverse=True)
    reports.sort(key=lambda r: r.impact_score, reverse=True)

    anomaly_count = sum(1 for s in spikes if s.is_anomaly)
    avg_grounding = (
        round(sum(r.grounding_score for r in reports) / len(reports), 3) if reports else 0.0
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    result = AnalysisResult(
        run_id=uuid.uuid4().hex[:12],
        created_at=datetime.now(timezone.utc),
        total_tickets=len(tickets),
        num_clusters=len(summaries),
        silhouette_score=clustering.silhouette,
        anomaly_count=anomaly_count,
        avg_grounding_score=avg_grounding,
        processing_ms=elapsed_ms,
        clusters=summaries,
        spikes=spikes,
        reports=reports,
        points=points,
    )

    if persist:
        store = storage or SignalStorage(get_settings().db_path)
        store.save_run(result)

    return result
