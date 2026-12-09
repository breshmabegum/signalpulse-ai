"""Time-series spike detection and urgency/impact scoring for signal clusters."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pandas as pd

from src.schemas import SignalTicket, SpikeWindow

URGENCY_TERMS: dict[str, float] = {
    "502": 1.0,
    "500": 1.0,
    "401": 0.9,
    "crash": 0.95,
    "fail": 0.85,
    "failing": 0.85,
    "urgent": 0.95,
    "blocked": 0.9,
    "timeout": 0.85,
    "charged": 0.9,
    "infinite": 0.8,
    "loop": 0.75,
    "error": 0.7,
    "unable": 0.7,
    "cannot": 0.7,
}


def compute_ticket_urgency(text: str, user_tier: str) -> float:
    """Compute heuristic urgency score in [0, 1] from text severity + customer tier."""
    lower = text.lower()
    matched = [weight for term, weight in URGENCY_TERMS.items() if term in lower]
    text_score = max(matched) if matched else 0.2
    tier_bonus = {"enterprise": 0.15, "pro": 0.07, "free": 0.0}.get(user_tier, 0.0)
    return min(1.0, round(text_score + tier_bonus, 3))


def detect_cluster_spikes(
    tickets: list[SignalTicket],
    labels: np.ndarray,
    cluster_names: dict[int, str],
    z_threshold: float = 2.5,
    min_spike_count: int = 5,
    rolling_window_hours: int = 48,
) -> list[SpikeWindow]:
    """Detect statistically significant hourly volume surges per cluster.

    Uses a causal rolling baseline (prior hours only) with a Poisson variance floor
    so quiet clusters do not suffer division-by-zero explosions.
    """
    if not tickets:
        return []

    records = [
        {
            "cluster_id": int(cid),
            "bucket_time": t.timestamp.replace(minute=0, second=0, microsecond=0),
        }
        for t, cid in zip(tickets, labels)
    ]
    df = pd.DataFrame(records)
    min_bucket = df["bucket_time"].min()
    max_bucket = df["bucket_time"].max()
    all_hours = pd.date_range(start=min_bucket, end=max_bucket, freq="1h")

    spikes: list[SpikeWindow] = []
    for cid in sorted(cluster_names.keys()):
        sub = df[df["cluster_id"] == cid]
        counts = (
            sub.groupby("bucket_time")
            .size()
            .reindex(all_hours, fill_value=0)
            .astype(float)
        )

        values = counts.to_numpy()
        timestamps = counts.index.to_pydatetime()

        for idx in range(len(values)):
            observed = int(values[idx])
            if idx < 6:
                continue

            hist_start = max(0, idx - rolling_window_hours)
            history = values[hist_start:idx]
            baseline_mean = float(np.mean(history))
            baseline_std = float(np.std(history))

            # Poisson variance floor avoids inflated Z-scores on sparse topics
            effective_std = max(baseline_std, math.sqrt(max(baseline_mean, 0.5)), 1.0)
            z_score = (observed - baseline_mean) / effective_std
            multiplier = observed / max(baseline_mean, 0.25)
            is_anomaly = (z_score >= z_threshold) and (observed >= min_spike_count)

            if is_anomaly or idx >= len(values) - 3:
                bucket_dt: datetime = timestamps[idx]
                spikes.append(
                    SpikeWindow(
                        cluster_id=cid,
                        cluster_label=cluster_names[cid],
                        bucket_time=bucket_dt,
                        observed_count=observed,
                        baseline_mean=round(baseline_mean, 3),
                        z_score=round(z_score, 3),
                        multiplier=round(multiplier, 2),
                        is_anomaly=bool(is_anomaly),
                    )
                )

    spikes.sort(key=lambda s: (s.is_anomaly, s.z_score), reverse=True)
    return spikes


def compute_impact_score(
    ticket_count: int,
    total_tickets: int,
    enterprise_share: float,
    avg_urgency: float,
    peak_z_score: float,
) -> float:
    """Combine volume, enterprise exposure, urgency, and spike intensity into [0, 100]."""
    volume_ratio = min(1.0, (ticket_count / max(total_tickets, 1)) * 3.0)
    spike_factor = min(1.0, max(0.0, peak_z_score) / 8.0)
    raw = (
        0.35 * spike_factor
        + 0.30 * avg_urgency
        + 0.20 * enterprise_share
        + 0.15 * volume_ratio
    )
    return round(min(100.0, max(0.0, raw * 100.0)), 1)
