"""Tests for semantic clustering and keyword extraction."""

from src.data_generator import generate_signal_dataset
from src.ml.clustering import cluster_tickets


def test_cluster_tickets_discovers_meaningful_clusters() -> None:
    tickets, _ = generate_signal_dataset(days=5, baseline_per_hour=3, inject_spikes=True, seed=42)
    output = cluster_tickets(tickets, max_clusters=8)

    assert len(output.labels) == len(tickets)
    assert output.coords_2d.shape == (len(tickets), 2)
    assert len(output.cluster_names) >= 4
    assert output.silhouette > 0.05


def test_cluster_tickets_handles_tiny_input() -> None:
    tickets, _ = generate_signal_dataset(days=1, baseline_per_hour=1, inject_spikes=False, seed=1)
    tiny = tickets[:2]
    output = cluster_tickets(tiny, max_clusters=5)

    assert len(output.labels) == 2
    assert output.coords_2d.shape == (2, 2)
