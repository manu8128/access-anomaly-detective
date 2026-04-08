"""
routes.py
---------
FastAPI route handlers for all endpoints.

Endpoints:
  POST /query              — natural language query → answer + sources
  GET  /anomalies          — proactive scan → all flagged users
  GET  /anomalies/summary  — count of each anomaly type (lightweight)
  POST /ingest             — re-trigger the ingestion pipeline
  GET  /health             — system health check
  DELETE /sessions/{id}   — clear conversation history for a session
"""

import os
import sys
import time
import logging
import subprocess
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from reasoning.anomaly_detector import AnomalyDetector, DetectedUser

from api.schemas import (
    QueryRequest, QueryResponse, SourceRecord,
    AnomalyResponse, AnomalyRecord, AnomalySummary, AllAnomalySummary,
    IngestRequest, IngestResponse,
    HealthResponse,
    SessionClearResponse,
    ANOMALY_TYPES,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# ── dependency helpers ────────────────────────────────────────────────────────
# These are injected via app.state, set during startup in main.py

def get_chain_for_session(app_state, session_id: Optional[str]):
    """
    Returns the AccessAnomalyChain for the given session.
    Each unique session_id gets its own chain instance with its own
    conversation history. Sessions without an ID share the default chain.
    """
    key = session_id or "__default__"
    if key not in app_state.sessions:
        from reasoning.chain import AccessAnomalyChain
        is_verbose = os.getenv("VERBOSE", "false").lower() == "true"
        app_state.sessions[key] = AccessAnomalyChain(verbose=is_verbose)
        logger.info(f"Created new chain for session: {key}")
    return app_state.sessions[key]


def _detected_user_to_anomaly_record(u: DetectedUser) -> AnomalyRecord:
    """Maps AnomalyDetector output to API schema."""
    return AnomalyRecord(
        user_id              = u.user_id,
        name                 = u.name,
        email                = u.email,
        department           = u.department,
        job_title            = u.job_title,
        status               = u.status,
        hire_date            = u.hire_date,
        termination_date     = u.termination_date,
        role_names           = u.role_names,
        systems_with_access  = u.systems_with_access,
        anomaly_types        = u.anomaly_types,
        risk_score           = u.risk_score,
        has_sod_violation    = u.has_sod_violation,
        sod_violation_pairs  = u.sod_violation_pairs,
        is_orphaned          = u.is_orphaned,
        has_dormant_access   = u.has_dormant_access,
        dormant_role_count   = u.dormant_role_count,
        has_critical_access  = u.has_critical_access,
        after_hours_count    = u.after_hours_count,
        days_since_login     = u.days_since_login,
        denied_count         = u.denied_count,
    )


# ── POST /query ───────────────────────────────────────────────────────────────

@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a natural language question about user access",
    description=(
        "Runs the full RAG pipeline: routes the query, retrieves relevant user records "
        "from Qdrant, and generates a grounded answer using the configured LLM. "
        "Pass a `session_id` to maintain conversation history across follow-up questions."
    ),
)
async def query_endpoint(request: QueryRequest, app_state=None):
    from fastapi import Request
    # app_state injected via dependency — see main.py for how this is wired
    raise NotImplementedError("Use the version in main.py which injects app.state")


# We define the actual handler as a plain function so main.py can register it
# with the app.state dependency properly. See main.py for the registration.
async def handle_query(request: QueryRequest, state) -> QueryResponse:
    t_start = time.time()

    chain = get_chain_for_session(state, request.session_id)

    try:
        result = chain.ask(request.question, top_k=request.top_k)
    except Exception as e:
        logger.error(f"Chain error: {e}")
        raise HTTPException(status_code=500, detail=f"Chain error: {e}")

    sources = [
        SourceRecord(
            user_id       = s.get("user_id", ""),
            name          = s.get("name", ""),
            department    = s.get("department", ""),
            job_title     = s.get("job_title", ""),
            status        = s.get("status", ""),
            anomaly_types = s.get("anomaly_types", []),
            risk_score    = float(s.get("risk_score", 0) or 0),
            similarity    = float(s.get("similarity", 0) or 0),
        )
        for s in result.sources
    ]

    return QueryResponse(
        answer        = result.answer,
        sources       = sources,
        strategy_used = result.strategy_used,
        total_found   = result.total_found,
        session_id    = request.session_id,
        latency_ms    = result.latency_ms,
    )


# ── GET /anomalies ────────────────────────────────────────────────────────────

async def handle_anomalies(anomaly_type: str, limit: int, state) -> AnomalyResponse:
    """
    Proactive anomaly scan — fetches all flagged users directly from Qdrant
    payload filters. No LLM call, no embedding. Pure structured retrieval.
    """
    if state.qdrant is None:
        raise HTTPException(status_code=503, detail="Qdrant unavailable.")

    detector = AnomalyDetector(state.qdrant)

    try:
        result = detector.scan(anomaly_type, limit=limit)
    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e),
        ) from e
    except RuntimeError as e:
        logger.error(f"Qdrant scan error: {e}")
        raise HTTPException(status_code=503, detail=f"Qdrant error: {e}") from e

    records = [_detected_user_to_anomaly_record(u) for u in result.records]

    summary = AnomalySummary(
        anomaly_type   = anomaly_type,
        total_users    = result.total_found,
        critical_count = result.critical_count,
        high_count     = result.high_count,
        medium_count   = result.medium_count,
    )

    return AnomalyResponse(
        anomaly_type = anomaly_type,
        total_found  = result.total_found,
        summary      = summary,
        records      = records,
        scan_time_ms = result.scan_time_ms,
    )


# ── GET /anomalies/summary ────────────────────────────────────────────────────

async def handle_anomaly_summary(state) -> AllAnomalySummary:
    """
    Returns counts for all anomaly types in one lightweight request.
    Used by the Streamlit dashboard metric cards.
    """
    if state.qdrant is None:
        raise HTTPException(status_code=503, detail="Qdrant unavailable.")

    detector = AnomalyDetector(state.qdrant)

    try:
        org = detector.summary()
    except Exception as e:
        logger.error(f"Anomaly summary failed: {e}")
        raise HTTPException(status_code=503, detail=str(e)) from e

    return AllAnomalySummary(
        total_anomalous_users = org.total_anomalous_users,
        by_type               = org.by_type,
        scan_time_ms          = org.scan_time_ms,
    )


# ── POST /ingest ──────────────────────────────────────────────────────────────

async def handle_ingest(request: IngestRequest, state) -> IngestResponse:
    """
    Re-triggers the ingestion pipeline:
      1. Optionally regenerates synthetic data
      2. Runs normaliser.py
      3. Runs indexer.py (with optional --recreate flag)

    This is a long-running operation — expect 3–8 minutes depending
    on machine speed and whether Ollama is warmed up.
    """
    t_start = time.time()
    base_dir = os.path.join(os.path.dirname(__file__), "..")

    try:
        # Step 1: optionally regenerate data
        if request.regenerate_data:
            logger.info("Re-generating synthetic data...")
            result = subprocess.run(
                [sys.executable, os.path.join(base_dir, "data", "generate_data.py")],
                capture_output=True, text=True, timeout=120,
            )
            if result.returncode != 0:
                raise RuntimeError(f"generate_data.py failed:\n{result.stderr}")

        # Step 2: normalise
        logger.info("Running normaliser...")
        result = subprocess.run(
            [sys.executable, os.path.join(base_dir, "ingestion", "normaliser.py")],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            raise RuntimeError(f"normaliser.py failed:\n{result.stderr}")

        # Step 3: index
        logger.info("Running indexer...")
        cmd = [sys.executable, os.path.join(base_dir, "ingestion", "indexer.py")]
        if request.recreate_collection:
            cmd.append("--recreate")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            raise RuntimeError(f"indexer.py failed:\n{result.stderr}")

        # Count indexed points
        info = state.qdrant.get_collection("access_anomaly_detective")
        chunks_indexed = info.points_count

        return IngestResponse(
            status         = "success",
            chunks_indexed = chunks_indexed,
            message        = "Ingestion pipeline completed successfully.",
            duration_ms    = int((time.time() - t_start) * 1000),
        )

    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Ingestion timed out. Try again.")
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")


# ── GET /health ───────────────────────────────────────────────────────────────

async def handle_health(state) -> HealthResponse:
    """
    Checks Qdrant connectivity and LLM reachability.
    Returns degraded if Qdrant is up but LLM is unreachable.
    Returns unhealthy if Qdrant is down.
    """
    llm_provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    llm_model    = (
        os.getenv("OLLAMA_MODEL", "llama3.2")
        if llm_provider == "ollama"
        else os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )

    # Check Qdrant
    qdrant_ok = False
    qdrant_points = 0
    try:
        info = state.qdrant.get_collection("access_anomaly_detective")
        qdrant_points = info.points_count
        qdrant_ok = True
    except Exception:
        pass

    # Check LLM
    llm_ok = False
    try:
        if llm_provider == "ollama":
            import ollama
            ollama.embed(model="nomic-embed-text", input=["health check"])
            llm_ok = True
        else:
            import openai
            openai.models.list()
            llm_ok = True
    except Exception:
        pass

    if not qdrant_ok:
        overall = "unhealthy"
    elif not llm_ok:
        overall = "degraded"
    else:
        overall = "healthy"

    return HealthResponse(
        status           = overall,
        qdrant_connected = qdrant_ok,
        qdrant_points    = qdrant_points,
        llm_provider     = llm_provider,
        llm_model        = llm_model,
        llm_reachable    = llm_ok,
    )


# ── DELETE /sessions/{session_id} ─────────────────────────────────────────────

async def handle_clear_session(session_id: str, state) -> SessionClearResponse:
    """Clears conversation history for a specific session."""
    if session_id in state.sessions:
        state.sessions[session_id].clear_history()
        del state.sessions[session_id]
        return SessionClearResponse(
            session_id = session_id,
            cleared    = True,
            message    = f"Session '{session_id}' cleared successfully.",
        )
    return SessionClearResponse(
        session_id = session_id,
        cleared    = False,
        message    = f"Session '{session_id}' not found — nothing to clear.",
    )