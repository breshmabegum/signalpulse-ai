"""FastAPI REST API for SignalPulse AI."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from src import __version__
from src.config import get_settings
from src.data_generator import generate_signal_dataset
from src.ml.pipeline import run_signal_pipeline
from src.schemas import AnalysisResult, AnalyzeRequest, SignalTicket
from src.storage import SignalStorage

app = FastAPI(
    title="SignalPulse AI API",
    description="Autonomous Customer Signal Clustering, Spike Detection, and Grounded Root-Cause Engine.",
    version=__version__,
)


def _get_storage() -> SignalStorage:
    return SignalStorage(get_settings().db_path)


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "version": __version__}


@app.get("/demo-data", response_model=list[SignalTicket])
def get_demo_data(days: int = 7, inject_spikes: bool = True) -> list[SignalTicket]:
    """Generate a realistic synthetic ticket stream for quick testing."""
    tickets, _ = generate_signal_dataset(days=days, inject_spikes=inject_spikes)
    return tickets


@app.post("/analyze", response_model=AnalysisResult)
def analyze_signals(req: AnalyzeRequest) -> AnalysisResult:
    """Run full ML + Grounded Agent analysis on incoming customer signals."""
    if not req.tickets:
        raise HTTPException(status_code=400, detail="tickets list cannot be empty")
    return run_signal_pipeline(
        tickets=req.tickets,
        z_threshold=req.z_threshold,
        max_clusters=req.max_clusters,
        llm_provider=req.llm_provider,
        persist=True,
        storage=_get_storage(),
    )


@app.get("/runs")
def list_runs(limit: int = 20) -> list[dict[str, object]]:
    """List recent saved analysis runs."""
    return _get_storage().list_runs(limit=limit)


@app.get("/runs/{run_id}", response_model=AnalysisResult)
def get_run(run_id: str) -> AnalysisResult:
    """Retrieve a specific analysis run by ID."""
    result = _get_storage().get_run(run_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return result
