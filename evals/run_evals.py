"""Automated Evaluation Suite for SignalPulse AI.

Measures:
1. Topic Clustering Quality (Silhouette Score)
2. Incident Spike Detection (Topic-level Precision, Recall, F1 + False Positive Rate on quiet stream)
3. Citation Grounding Faithfulness (Verified Ticket IDs & Excerpts / Total Citations)
4. End-to-End Pipeline Latency
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.data_generator import generate_signal_dataset
from src.ml.pipeline import run_signal_pipeline


@dataclass
class EvalMetrics:
    """Aggregated evaluation scorecard across test scenarios."""

    scenarios_evaluated: int
    avg_silhouette_score: float
    spike_precision: float
    spike_recall: float
    spike_f1: float
    quiet_stream_false_positives: int
    avg_grounding_score: float
    avg_latency_ms: float


def _match_predicted_spike_topics(
    tickets,
    result,
    ground_truth_spikes: set[str],
) -> tuple[int, int, int]:
    """Map anomalous clusters back to dominant topics inside their spike windows."""
    ticket_map = {t.ticket_id: t for t in tickets}
    anomaly_buckets_by_cluster: dict[int, set] = {}
    for sp in result.spikes:
        if sp.is_anomaly:
            anomaly_buckets_by_cluster.setdefault(sp.cluster_id, set()).add(sp.bucket_time)

    predicted_spike_topics: set[str] = set()
    for summary in result.clusters:
        if not summary.has_active_spike:
            continue
        spike_buckets = anomaly_buckets_by_cluster.get(summary.cluster_id, set())
        topic_counts: dict[str, int] = {}
        for pt in result.points:
            if pt.cluster_id != summary.cluster_id:
                continue
            t_obj = ticket_map.get(pt.ticket_id)
            if t_obj is None:
                continue
            hour_bucket = t_obj.timestamp.replace(minute=0, second=0, microsecond=0)
            if spike_buckets and hour_bucket not in spike_buckets:
                continue
            gt = t_obj.ground_truth_topic or "unknown"
            topic_counts[gt] = topic_counts.get(gt, 0) + 1
        if topic_counts:
            predicted_spike_topics.add(max(topic_counts, key=topic_counts.get))

    tp = len(predicted_spike_topics & ground_truth_spikes)
    fp = len(predicted_spike_topics - ground_truth_spikes)
    fn = len(ground_truth_spikes - predicted_spike_topics)
    return tp, fp, fn


def run_evaluation_suite(seeds: list[int] | None = None, output_path: Path | None = None) -> EvalMetrics:
    """Execute benchmark across spiked and quiet scenarios and optionally save JSON report."""
    seeds = seeds or [42, 101, 2026]
    silhouettes: list[float] = []
    groundings: list[float] = []
    latencies: list[float] = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for seed in seeds:
        tickets, gt_spikes = generate_signal_dataset(days=7, baseline_per_hour=4, inject_spikes=True, seed=seed)
        result = run_signal_pipeline(tickets, z_threshold=2.5, max_clusters=8, persist=False)
        tp, fp, fn = _match_predicted_spike_topics(tickets, result, gt_spikes)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        silhouettes.append(result.silhouette_score)
        groundings.append(result.avg_grounding_score)
        latencies.append(result.processing_ms)

    # Negative control: steady-state stream with zero injected spikes
    quiet_tickets, _ = generate_signal_dataset(days=7, baseline_per_hour=4, inject_spikes=False, seed=777)
    quiet_result = run_signal_pipeline(quiet_tickets, z_threshold=2.5, max_clusters=8, persist=False)
    quiet_fps = sum(1 for c in quiet_result.clusters if c.has_active_spike)

    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    f1 = (2 * precision * recall) / max(1e-9, precision + recall)

    metrics = EvalMetrics(
        scenarios_evaluated=len(seeds) + 1,
        avg_silhouette_score=round(sum(silhouettes) / len(silhouettes), 4),
        spike_precision=round(precision, 4),
        spike_recall=round(recall, 4),
        spike_f1=round(f1, 4),
        quiet_stream_false_positives=quiet_fps,
        avg_grounding_score=round(sum(groundings) / len(groundings), 4),
        avg_latency_ms=round(sum(latencies) / len(latencies), 2),
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(asdict(metrics), indent=2), encoding="utf-8")

    return metrics


if __name__ == "__main__":
    report_file = Path(__file__).resolve().parent / "last_eval_report.json"
    scorecard = run_evaluation_suite(output_path=report_file)
    print(json.dumps(asdict(scorecard), indent=2))
