"""Realistic synthetic SaaS/Fintech customer signal simulator with ground-truth spike labels."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.schemas import SignalTicket

# Baseline steady-state topics across normal operations
_BASELINE_TEMPLATES: dict[str, list[str]] = {
    "billing_invoice": [
        "Billing invoice PDF download needed for last month subscription receipt",
        "Update company billing address and GST tax ID on monthly invoice",
        "Monthly billing invoice email did not arrive for finance reconciliation",
        "Billing card expiration reminder banner keeps appearing on invoice page",
        "Switch annual billing invoice cycle from card to corporate wire transfer",
    ],
    "export_reports": [
        "CSV report export takes 20 seconds when exporting more than 10k rows",
        "Scheduled weekly analytics report PDF export arrived 15 minutes late",
        "Custom date column formatting in Excel report export shows UTC instead of IST",
        "Add dark mode option on scheduled executive analytics report PDF export",
        "Chart legend overlaps slightly when exporting wide analytics report table",
    ],
    "sso_permissions": [
        "Invite read-only auditor role permission without granting workspace SSO edit access",
        "Okta SAML SSO permission group sync documentation link shows old screenshot",
        "New workspace member did not receive SSO team invite permission email",
        "Guidance needed on rotating workspace API permission token for staging",
        "Role permission access matrix page should allow filtering by SSO group",
    ],
    "mobile_ux": [
        "Mobile app dashboard filter drawer feels cramped on small Android screen",
        "Mobile app push notification badge count stays at 1 until reopened",
        "Mobile tablet landscape pull-to-refresh gesture sometimes triggers twice",
        "Mobile app dark theme contrast on secondary chart tooltips is slightly dim",
        "Mobile app keyboard covers search input when filtering saved segments",
    ],
}

# Incident spike scenarios injected in recent hours to test anomaly & root-cause detection
_SPIKE_SCENARIOS: dict[str, dict[str, object]] = {
    "upi_checkout_502": {
        "versions": ["v4.18.2", "v4.18.3"],
        "channels": ["support", "app_review", "error_log"],
        "tiers": ["pro", "enterprise", "enterprise", "free"],
        "templates": [
            "UPI intent payment keeps failing with 502 Bad Gateway right after bank PIN on v4.18.2",
            "Customer charged via PhonePe UPI but checkout screen hangs and throws gateway timeout 502",
            "Enterprise checkout failing on UPI autopay mandate webhook returning HTTP 502",
            "App v4.18.2 UPI payment callback never confirms order and leaves cart stuck in pending",
            "URGENT: Multiple buyers reporting UPI QR checkout 502 error since morning release",
        ],
    },
    "oauth_session_loop": {
        "versions": ["v4.18.2"],
        "channels": ["support", "error_log"],
        "tiers": ["enterprise", "pro", "pro"],
        "templates": [
            "Google OAuth login redirects back to sign-in screen in an infinite refresh loop",
            "SSO users logged out every 3 minutes with invalid refresh token cookie error",
            "Cannot log into dashboard after v4.18.2 update: auth callback clears session cookie",
            "Enterprise workspace blocked: OAuth token exchange returns 401 unauthorized loop",
            "Browser stuck in /auth/callback redirect loop on Chrome and Edge since 06:00 UTC",
        ],
    },
}


def generate_signal_dataset(
    days: int = 7,
    baseline_per_hour: int = 4,
    inject_spikes: bool = True,
    seed: int = 42,
) -> tuple[list[SignalTicket], set[str]]:
    """Generate a realistic multi-day ticket stream plus ground-truth spike topic names.

    Returns:
        (tickets, ground_truth_spike_topics)
    """
    rng = random.Random(seed)
    end_time = datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)
    start_time = end_time - timedelta(days=days)
    total_hours = days * 24

    tickets: list[SignalTicket] = []
    counter = 1
    topics = list(_BASELINE_TEMPLATES.keys())

    for hour_idx in range(total_hours):
        bucket_start = start_time + timedelta(hours=hour_idx)
        n_events = max(1, int(rng.gauss(baseline_per_hour, 1.1)))
        for _ in range(n_events):
            topic = rng.choice(topics)
            text = rng.choice(_BASELINE_TEMPLATES[topic])
            ts = bucket_start + timedelta(minutes=rng.randint(0, 59))
            tickets.append(
                SignalTicket(
                    ticket_id=f"SIG-{counter:04d}",
                    timestamp=ts,
                    text=text,
                    channel=rng.choice(["support", "app_review", "in_app"]),
                    user_tier=rng.choices(["free", "pro", "enterprise"], weights=[0.55, 0.30, 0.15])[0],
                    app_version=rng.choice(["v4.17.0", "v4.18.0", "v4.18.1"]),
                    ground_truth_topic=topic,
                )
            )
            counter += 1

    spike_topics: set[str] = set()
    if inject_spikes:
        # Inject low baseline background for spike topics in earlier days so Z-score baseline exists,
        # then inject a sharp surge in the last 4 hours.
        for topic, cfg in _SPIKE_SCENARIOS.items():
            spike_topics.add(topic)
            templates = cfg["templates"]  # type: ignore[assignment]
            versions = cfg["versions"]  # type: ignore[assignment]
            channels = cfg["channels"]  # type: ignore[assignment]
            tiers = cfg["tiers"]  # type: ignore[assignment]

            # Rare baseline noise (1-2 scattered events in earlier days)
            for day_offset in [1, 3, 5]:
                ts = start_time + timedelta(days=day_offset, hours=rng.randint(1, 20))
                tickets.append(
                    SignalTicket(
                        ticket_id=f"SIG-{counter:04d}",
                        timestamp=ts,
                        text=rng.choice(templates),
                        channel=rng.choice(channels),
                        user_tier=rng.choice(tiers),
                        app_version="v4.18.1",
                        ground_truth_topic=topic,
                    )
                )
                counter += 1

            # Sudden outage spike in the final 3 hours
            for recent_hour in range(3):
                bucket_start = end_time - timedelta(hours=3 - recent_hour)
                surge_count = 11 if topic == "upi_checkout_502" else 9
                for _ in range(surge_count):
                    ts = bucket_start + timedelta(minutes=rng.randint(0, 59))
                    tickets.append(
                        SignalTicket(
                            ticket_id=f"SIG-{counter:04d}",
                            timestamp=ts,
                            text=rng.choice(templates),
                            channel=rng.choice(channels),
                            user_tier=rng.choice(tiers),
                            app_version=rng.choice(versions),
                            ground_truth_topic=topic,
                        )
                    )
                    counter += 1

    tickets.sort(key=lambda t: t.timestamp)
    return tickets, spike_topics


def tickets_to_dataframe(tickets: list[SignalTicket]) -> pd.DataFrame:
    """Convert SignalTicket list into a tidy DataFrame."""
    return pd.DataFrame([t.model_dump() for t in tickets])
