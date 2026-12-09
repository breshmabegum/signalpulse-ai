"""Tests for citation verification and grounded root-cause reporting."""

from datetime import datetime, timezone

from src.agent.llm_client import UnifiedLLMClient
from src.agent.root_cause import build_root_cause_report, verify_citations
from src.schemas import ClusterSummary, SignalTicket


def _sample_tickets() -> list[SignalTicket]:
    now = datetime(2026, 12, 9, 9, 0, tzinfo=timezone.utc)
    return [
        SignalTicket(
            ticket_id="SIG-0001",
            timestamp=now,
            text="UPI payment failing with 502 Bad Gateway on v4.18.2",
            user_tier="enterprise",
            app_version="v4.18.2",
        ),
        SignalTicket(
            ticket_id="SIG-0002",
            timestamp=now,
            text="PhonePe UPI checkout screen throws gateway timeout 502",
            user_tier="pro",
            app_version="v4.18.2",
        ),
    ]


def test_verify_citations_catches_hallucinated_ticket_ids() -> None:
    tickets = _sample_tickets()
    raw = [
        {"ticket_id": "SIG-0001", "excerpt": "UPI payment failing with 502 Bad Gateway"},
        {"ticket_id": "SIG-9999", "excerpt": "Invented ticket that does not exist"},
    ]
    checked, grounding_score = verify_citations(raw, tickets)

    assert len(checked) == 2
    assert checked[0].verified is True
    assert checked[1].verified is False
    assert grounding_score == 0.5


def test_build_root_cause_report_local_mode_is_fully_grounded() -> None:
    tickets = _sample_tickets()
    summary = ClusterSummary(
        cluster_id=0,
        label="Upi / Payment / 502",
        keywords=["upi", "payment", "502", "gateway"],
        ticket_count=2,
        enterprise_share=0.5,
        avg_urgency=0.95,
        impact_score=82.0,
        has_active_spike=True,
        peak_z_score=5.4,
        peak_multiplier=6.0,
        sample_ticket_ids=["SIG-0001", "SIG-0002"],
    )
    report = build_root_cause_report(summary, tickets, UnifiedLLMClient(), provider_override="local")

    assert report.severity == "critical"
    assert report.grounding_score == 1.0
    assert report.jira_title.startswith("[SPIKE]")
    assert len(report.citations) >= 1
