"""SQLite persistence layer for SignalPulse AI analysis runs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

from src.schemas import AnalysisResult


class SignalStorage:
    """Lightweight SQLite store for saving and retrieving analysis runs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    total_tickets INTEGER NOT NULL,
                    num_clusters INTEGER NOT NULL,
                    silhouette_score REAL NOT NULL,
                    anomaly_count INTEGER NOT NULL,
                    avg_grounding_score REAL NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_run(self, result: AnalysisResult) -> None:
        """Persist an AnalysisResult snapshot."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analysis_runs (
                    run_id, created_at, total_tickets, num_clusters,
                    silhouette_score, anomaly_count, avg_grounding_score, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    result.created_at.isoformat(),
                    result.total_tickets,
                    result.num_clusters,
                    result.silhouette_score,
                    result.anomaly_count,
                    result.avg_grounding_score,
                    result.model_dump_json(),
                ),
            )
            conn.commit()

    def list_runs(self, limit: int = 20) -> list[dict[str, object]]:
        """List recent analysis runs without loading full ticket payloads."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, created_at, total_tickets, num_clusters,
                       silhouette_score, anomaly_count, avg_grounding_score
                FROM analysis_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_run(self, run_id: str) -> Optional[AnalysisResult]:
        """Load a full AnalysisResult by run_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM analysis_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return AnalysisResult.model_validate(json.loads(row["payload_json"]))
