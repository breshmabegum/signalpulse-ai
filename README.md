# SignalPulse AI 📡

**Autonomous Customer Signal Clustering, Time-Series Anomaly Detection & Citation-Verified Root-Cause Intelligence Engine**

> Turn thousands of noisy support tickets, app reviews, and error logs into early outage alerts, impact-ranked clusters, and **zero-hallucination** Jira/GitHub bug reports.

![SignalPulse AI Dashboard Preview](docs/dashboard-preview.png)

> 🎥 **[Watch Full Walkthrough Demo Video (MP4, 2.95 MB)](docs/signalpulse-demo.mp4)** — Live demonstration of quiet-baseline verification, outage spike detection, citation-verified Jira drafts, and automated ML/LLM eval benchmarks.

---

## Why SignalPulse AI?

Most AI ticket tools are simple prompt wrappers that summarize text without statistical rigor or proof. **SignalPulse AI** combines **Data Science + AI Agents + Automated Evals**:

1. **Semantic Topic Discovery (`src/ml/clustering.py`):** TF-IDF (1–2 n-grams) + TruncatedSVD + silhouette-optimized K-Means automatically groups raw customer signals into labeled problem themes.
2. **Causal Time-Series Spike Detection (`src/ml/anomaly.py`):** Hourly rolling baselines with a Poisson variance floor detect sudden product regressions (e.g., `502` payment outages or OAuth login loops) while keeping quiet-stream false positives at zero.
3. **Impact & Churn Prioritization:** Ranks clusters `[0–100]` using spike Z-score, urgency lexicon severity, Enterprise user share, and ticket volume.
4. **Grounded Root-Cause Agent (`src/agent/root_cause.py`):** Generates structured root-cause diagnoses, recommended engineering fixes, and ready-to-file Jira/GitHub issues using **Gemini / Groq / OpenAI** or an offline **Deterministic Local Mode**.
5. **Anti-Hallucination Citation Verifier:** Cross-checks every cited `ticket_id` and excerpt against source tickets in that cluster and computes a `grounding_score` (`0.0–1.0`).
6. **Built-in Eval Harness (`evals/run_evals.py`):** Measures clustering silhouette score, spike detection Precision/Recall/F1, quiet-stream false positives, citation grounding rate, and end-to-end latency.

---

## Architecture

```mermaid
flowchart LR
    A["Support Tickets / CSV / Incident Simulator"] --> B["TF-IDF + TruncatedSVD + Auto-K Clustering"]
    B --> C["Causal Hourly Z-Score Anomaly Detector"]
    C --> D["Impact & Enterprise Priority Scorer"]
    D --> E["Grounded Root-Cause Agent (Gemini / Groq / OpenAI / Local)"]
    E --> F["Citation Verifier (Anti-Hallucination Check)"]
    F --> G["SQLite Store + FastAPI REST API + Streamlit Plotly UI"]
```

---

## Quickstart (Windows / Linux / macOS)

### 1. Setup Virtual Environment & Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Optional: Add an LLM Key (Works Offline Without Any Key)
Copy `.env.example` to `.env` and set `SIGNALPULSE_LLM_PROVIDER=gemini` with `GEMINI_API_KEY=...` (or leave as `local` for 100% offline deterministic mode).

### 3. Run the Interactive Dashboard
```bash
streamlit run app/dashboard.py
```

### 4. Run the FastAPI Backend
```bash
uvicorn src.api.main:app --reload --port 8000
```
Interactive API docs will be available at `http://localhost:8000/docs`.

### 5. Run Tests & Automated Eval Benchmark
```bash
pytest -v
python -m evals.run_evals
```

### Measured Benchmark (`evals/run_evals.py`)

Evaluated across 4 synthetic scenarios (3 seeded multi-day outage streams + 1 quiet steady-state negative control, `local-deterministic` agent mode):

| Metric | Measured Result |
| --- | --- |
| Unit & API Integration Tests | **7 / 7 passed** |
| Spike Detection Precision | **1.0000 (100%)** |
| Spike Detection Recall | **0.8333 (83.3%)** |
| Spike Detection F1 | **0.9091 (90.9%)** |
| Quiet-Stream False Positives | **0** |
| Avg Topic Silhouette Score | **0.3714** |
| Citation Grounding Score | **1.0000 (100%)** |
| Avg End-to-End Latency | **737.26 ms** |

---

## Project Structure

```text
signalpulse-ai/
├── app/
│   └── dashboard.py           # Interactive Streamlit + Plotly UI
├── evals/
│   └── run_evals.py           # Multi-seed ML & Citation Grounding benchmark
├── src/
│   ├── agent/
│   │   ├── llm_client.py      # Gemini, Groq, OpenAI & deterministic fallback
│   │   └── root_cause.py      # Grounded diagnosis + citation verifier
│   ├── api/
│   │   └── main.py            # FastAPI endpoints (/health, /analyze, /runs)
│   ├── ml/
│   │   ├── anomaly.py         # Causal Z-score spike detector + impact scoring
│   │   ├── clustering.py      # TF-IDF + SVD + silhouette K-Means
│   │   └── pipeline.py        # End-to-end orchestrator
│   ├── config.py              # Environment & provider configuration
│   ├── data_generator.py      # Multi-day SaaS/Fintech spike simulator
│   ├── schemas.py             # Pydantic data contracts
│   └── storage.py             # SQLite run persistence
├── tests/                     # Pytest unit & FastAPI integration suite
├── Dockerfile
└── requirements.txt
```
