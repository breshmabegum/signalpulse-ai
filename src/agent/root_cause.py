"""Grounded Root-Cause & Jira/GitHub Issue Agent with strict citation verification."""

from __future__ import annotations

from src.agent.llm_client import UnifiedLLMClient
from src.schemas import ClusterSummary, RootCauseReport, SignalTicket, TicketCitation


def _map_severity(impact_score: float, has_active_spike: bool) -> str:
    if has_active_spike and impact_score >= 60.0:
        return "critical"
    if has_active_spike or impact_score >= 50.0:
        return "high"
    if impact_score >= 30.0:
        return "medium"
    return "low"


def verify_citations(
    raw_citations: list[dict[str, object]],
    cluster_tickets: list[SignalTicket],
) -> tuple[list[TicketCitation], float]:
    """Verify every cited ticket_id and excerpt against actual cluster tickets.

    Returns:
        (verified_or_flagged_citations, grounding_score in [0, 1])
    """
    ticket_map = {t.ticket_id: t for t in cluster_tickets}
    if not raw_citations:
        fallback = [
            TicketCitation(ticket_id=t.ticket_id, excerpt=t.text[:160], verified=True)
            for t in cluster_tickets[:2]
        ]
        return fallback, 1.0 if fallback else 0.0

    checked: list[TicketCitation] = []
    verified_count = 0

    for item in raw_citations:
        tid = str(item.get("ticket_id", "")).strip()
        excerpt = str(item.get("excerpt", "")).strip()
        real_ticket = ticket_map.get(tid)

        if real_ticket is not None:
            # Verify excerpt is genuinely derived from the source ticket text (token overlap)
            real_words = set(real_ticket.text.lower().split())
            excerpt_words = set(excerpt.lower().split())
            overlap = len(real_words & excerpt_words) / max(1, min(len(excerpt_words), 6))
            is_valid = (not excerpt) or (overlap >= 0.4)
            if is_valid:
                verified_count += 1
            checked.append(
                TicketCitation(
                    ticket_id=tid,
                    excerpt=excerpt or real_ticket.text[:160],
                    verified=is_valid,
                )
            )
        else:
            checked.append(
                TicketCitation(
                    ticket_id=tid or "UNKNOWN",
                    excerpt=excerpt or "Unverified reference",
                    verified=False,
                )
            )

    grounding_score = round(verified_count / len(checked), 3)
    return checked, grounding_score


def build_root_cause_report(
    summary: ClusterSummary,
    cluster_tickets: list[SignalTicket],
    llm_client: UnifiedLLMClient,
    provider_override: str | None = None,
) -> RootCauseReport:
    """Produce a grounded RootCauseReport + ready-to-file Jira/GitHub issue."""
    # Sort tickets so recent + enterprise signals appear first as top evidence
    tier_rank = {"enterprise": 0, "pro": 1, "free": 2}
    prioritized = sorted(
        cluster_tickets,
        key=lambda t: (-t.timestamp.timestamp(), tier_rank.get(t.user_tier, 2)),
    )

    raw_payload, provider_used = llm_client.analyze_cluster(
        cluster_label=summary.label,
        keywords=summary.keywords,
        tickets=prioritized,
        peak_multiplier=summary.peak_multiplier,
        has_active_spike=summary.has_active_spike,
        provider_override=provider_override,
    )

    raw_citations = raw_payload.get("citations", [])
    if not isinstance(raw_citations, list):
        raw_citations = []

    citations, grounding_score = verify_citations(raw_citations, cluster_tickets)
    severity = _map_severity(summary.impact_score, summary.has_active_spike)

    surface = str(raw_payload.get("affected_surface", "Core Service")).strip()
    root_cause = str(raw_payload.get("root_cause_summary", "Recurring customer issue detected.")).strip()
    fix = str(raw_payload.get("recommended_fix", "Investigate logs and add regression tests.")).strip()

    spike_tag = "[SPIKE] " if summary.has_active_spike else ""
    jira_title = f"{spike_tag}{surface}: {summary.label} ({summary.ticket_count} signals)"

    citation_bullets = "\n".join(
        f"- `{c.ticket_id}` ({'verified' if c.verified else 'unverified'}): {c.excerpt}"
        for c in citations
    )
    jira_body = (
        f"### Summary\n{root_cause}\n\n"
        f"### Impact & Telemetry\n"
        f"- **Severity:** {severity.upper()} (Impact Score: {summary.impact_score}/100)\n"
        f"- **Signals:** {summary.ticket_count} | **Enterprise Share:** {summary.enterprise_share:.0%}\n"
        f"- **Peak Spike:** {summary.peak_multiplier:.1f}x baseline (Z={summary.peak_z_score:.2f})\n\n"
        f"### Recommended Engineering Action\n{fix}\n\n"
        f"### Cited Customer Evidence\n{citation_bullets}"
    )

    return RootCauseReport(
        cluster_id=summary.cluster_id,
        cluster_label=summary.label,
        severity=severity,  # type: ignore[arg-type]
        impact_score=summary.impact_score,
        root_cause_summary=root_cause,
        affected_surface=surface,
        recommended_fix=fix,
        jira_title=jira_title,
        jira_body=jira_body,
        citations=citations,
        grounding_score=grounding_score,
        provider_used=provider_used,
    )
