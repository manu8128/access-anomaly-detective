"""
main.py
-------
FastAPI application entry point for the Access Anomaly Detective API.

Run:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Interactive docs:
    http://localhost:8000/docs     Swagger UI
    http://localhost:8000/redoc    ReDoc
"""

import os
import sys
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── shared application state ──────────────────────────────────────────────────

class AppState:
    """
    Resources initialised once at startup and shared across all requests.
    Storing chains here enables conversation history across API calls
    when the client passes the same session_id.
    """
    qdrant: Any = None
    sessions: dict = {}    # session_id → AccessAnomalyChain instance


state = AppState()

# ── lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Access Anomaly Detective API...")

    # Connect to Qdrant
    try:
        from qdrant_client import QdrantClient
        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        state.qdrant = QdrantClient(url=qdrant_url)
        info = state.qdrant.get_collection("access_anomaly_detective")
        logger.info(f"Qdrant connected — {info.points_count} records indexed.")
    except Exception as e:
        logger.error(f"Qdrant connection failed: {e}")
        logger.error("Start Qdrant: docker run -p 6333:6333 qdrant/qdrant")

    # Warm up default chain
    try:
        from reasoning.chain import AccessAnomalyChain
        is_verbose = os.getenv("VERBOSE", "false").lower() == "true"
        state.sessions["__default__"] = AccessAnomalyChain(verbose=is_verbose)
        provider = os.getenv("LLM_PROVIDER", "ollama")
        model    = os.getenv("OLLAMA_MODEL", "llama3.2") if provider == "ollama" \
                   else os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        logger.info(f"Chain ready — LLM: {provider}/{model}")
    except Exception as e:
        logger.warning(f"Chain warm-up failed: {e}. /query unavailable until LLM is reachable.")

    logger.info("API ready. Docs: http://localhost:8000/docs")
    yield

    logger.info("Shutting down — clearing sessions...")
    state.sessions.clear()
    logger.info("Shutdown complete.")


# ── app ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Access Anomaly Detective API",
    description=(
        "AI-powered IAM audit assistant. Query enterprise access records "
        "in natural language, detect violations, and generate audit-ready findings."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
    )

# ── routes ────────────────────────────────────────────────────────────────────

from api.schemas import (
    QueryRequest, QueryResponse,
    AnomalyResponse, AllAnomalySummary,
    IngestRequest, IngestResponse,
    HealthResponse, SessionClearResponse,
    ANOMALY_TYPES,
)
from api.routes import (
    handle_query,
    handle_anomalies,
    handle_anomaly_summary,
    handle_ingest,
    handle_health,
    handle_clear_session,
)


@app.get("/", include_in_schema=False)
async def root():
    return {"name": "Access Anomaly Detective API", "version": "1.0.0", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Admin"],
         summary="System health check")
async def health_endpoint():
    return await handle_health(state)


@app.post("/query", response_model=QueryResponse, tags=["Query"],
          summary="Ask a natural language question about user access")
async def query_endpoint(request: QueryRequest):
    return await handle_query(request, state)


@app.get("/anomalies/summary", response_model=AllAnomalySummary, tags=["Anomalies"],
         summary="Get counts for all anomaly types in one request")
async def anomaly_summary_endpoint():
    return await handle_anomaly_summary(state)


@app.get("/anomalies", response_model=AnomalyResponse, tags=["Anomalies"],
         summary="Proactive scan — retrieve all flagged users by anomaly type")
async def anomalies_endpoint(
    anomaly_type: str = Query(
        default="all",
        description=f"One of: {', '.join(ANOMALY_TYPES)}",
    ),
    limit: int = Query(default=100, ge=1, le=500),
):
    return await handle_anomalies(anomaly_type, limit, state)


@app.post("/ingest", response_model=IngestResponse, tags=["Admin"],
          summary="Re-trigger the ingestion pipeline")
async def ingest_endpoint(request: IngestRequest):
    return await handle_ingest(request, state)


@app.delete("/sessions/{session_id}", response_model=SessionClearResponse,
            tags=["Sessions"], summary="Clear conversation history for a session")
async def clear_session_endpoint(session_id: str):
    return await handle_clear_session(session_id, state)


# ── dev entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)