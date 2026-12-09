"""Tests for time-series spike detection and negative controls."""

from src.data_generator import generate_signal_dataset
from src.ml.anomaly import detect_cluster_spikes
from src.ml.clustering import cluster_tickets


def test_detect_spikes_catches_injected_outage() -> None:
    tickets, _ = generate_signal_dataset(days=7, baseline_per_hour=4, inject_spikes=True, seed=42)
    clustering = cluster_tickets(tickets, max_clusters=8)
    spikes = detect_cluster_spikes(
        tickets=tickets,
        labels=clustering.labels,
        cluster_names=clustering.cluster_names,
        z_threshold=2.5,
    )

    anomalies = [s for s in spikes if s.is_anomaly]
    assert len(anomalies) >= 2
    assert any(s.multiplier >= 3.0 for s in anomalies)


def test_quiet_stream_produces_zero_false_spikes() -> None:
    tickets, _ = generate_signal_dataset(days=7, baseline_per_hour=4, inject_spikes=False, seed=777)
    clustering = cluster_tickets(tickets, max_clusters=8)
    spikes = detect_cluster_spikes(
        tickets=tickets,
        labels=clustering.labels,
        cluster_names=clustering.cluster_names,
        z_threshold=2.5,
    )

    anomalies = [s for s in spikes if s.is_anomaly]
    assert len(anomalies) == 0
