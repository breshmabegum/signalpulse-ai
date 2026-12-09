"""Pydantic schemas for SignalPulse AI data contracts and outputs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class SignalTicket(BaseModel):
    """Single incoming customer signal (support ticket, app review, or error log)."""

    ticket_id: str
    timestamp: datetime
    text: str
    channel: str = "support"
    user_tier: Literal["free", "pro", "enterprise"] = "free"
    app_version: str = "unknown"
    ground_truth_topic: Optional[str] = None


class ClusterPoint(BaseModel):
    """2D projected coordinate of a ticket for interactive cluster visualization."""

    ticket_id: str
    cluster_id: int
    x: float
    y: float
    text_preview: str
    user_tier: str
    timestamp: datetime


class SpikeWindow(BaseModel):
    """Detected time-series spike within a specific cluster or overall volume."""

    cluster_id: int
    cluster_label: str
    bucket_time: datetime
    observed_count: int
    baseline_mean: float
    z_score: float
    multiplier: float
    is_anomaly: bool


class TicketCitation(BaseModel):
    """Verified reference to an actual source ticket supporting an AI claim."""

    ticket_id: str
    excerpt: str
    verified: bool = True


class RootCauseReport(BaseModel):
    """Grounded AI root-cause diagnosis & engineering action plan for a cluster."""

    cluster_id: int
    cluster_label: str
    severity: Literal["critical", "high", "medium", "low"]
    impact_score: float = Field(ge=0.0, le=100.0)
    root_cause_summary: str
    affected_surface: str
    recommended_fix: str
    jira_title: str
    jira_body: str
    citations: list[TicketCitation]
    grounding_score: float = Field(ge=0.0, le=1.0)
    provider_used: str


class ClusterSummary(BaseModel):
    """Aggregated statistics and ML metrics for one discovered signal cluster."""

    cluster_id: int
    label: str
    keywords: list[str]
    ticket_count: int
    enterprise_share: float
    avg_urgency: float
    impact_score: float
    has_active_spike: bool
    peak_z_score: float
    peak_multiplier: float
    sample_ticket_ids: list[str]


class AnalysisResult(BaseModel):
    """Full end-to-end result of a SignalPulse analysis run."""

    run_id: str
    created_at: datetime
    total_tickets: int
    num_clusters: int
    silhouette_score: float
    anomaly_count: int
    avg_grounding_score: float
    processing_ms: float
    clusters: list[ClusterSummary]
    spikes: list[SpikeWindow]
    reports: list[RootCauseReport]
    points: list[ClusterPoint]


class AnalyzeRequest(BaseModel):
    """API request payload for running SignalPulse analysis."""

    tickets: list[SignalTicket]
    z_threshold: float = Field(default=2.5, ge=1.0, le=6.0)
    max_clusters: int = Field(default=8, ge=2, le=15)
    llm_provider: Optional[str] = None
