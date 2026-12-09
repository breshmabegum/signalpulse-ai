"""Integration tests for FastAPI endpoint contracts and SQLite persistence."""

from pathlib import Path

import pytest
from fastapi import HTTPException

from src.api.main import analyze_signals, get_demo_data, get_run, health, list_runs
from src.schemas import AnalyzeRequest


def test_api_analyze_and_retrieve_run(monkeypatch, tmp_path: Path) -> None:
    db_file = tmp_path / "test_signalpulse.db"
    monkeypatch.setenv("SIGNALPULSE_DB_PATH", str(db_file))

    assert health()["status"] == "ok"

    tickets = get_demo_data(days=4, inject_spikes=True)
    assert len(tickets) > 50

    result = analyze_signals(
        AnalyzeRequest(
            tickets=tickets,
            z_threshold=2.5,
            max_clusters=8,
            llm_provider="local",
        )
    )
    assert result.anomaly_count >= 1
    assert result.avg_grounding_score == 1.0

    fetched = get_run(result.run_id)
    assert fetched.run_id == result.run_id

    runs_list = list_runs()
    assert any(r["run_id"] == result.run_id for r in runs_list)

    with pytest.raises(HTTPException) as exc_info:
        get_run("nonexistent-run-id")
    assert exc_info.value.status_code == 404
