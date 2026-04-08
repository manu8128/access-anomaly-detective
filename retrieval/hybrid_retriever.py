"""
hybrid_retriever.py
-------------------
Executes retrieval against Qdrant based on the RouteResult from router.py.

Three execution paths:

  filter_only   → client.scroll() with payload filters
                  Returns all matching users (up to limit), sorted by risk score.
                  No embedding call needed. Fast.

  semantic_only → client.query_points() with query vector
                  Returns top-k semantically similar chunks.

  hybrid        → client.query_points() with query vector + query_filter
                  Semantic ranking within a filtered subset.
                  Best of both worlds: precision from filters,
                  relevance from vectors.

Post-retrieval:
  - Deduplicates results (same user can't appear twice)
  - Computes a risk score for each retrieved user
  - Builds a formatted context block for the LLM
  - Returns sources list for citation in the UI
"""

import os
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Filter,
        FieldCondition,
        MatchValue,
        MatchAny,
        Range,
    )
except ImportError:
    raise ImportError("Install missing: pip install qdrant-client")

try:
    import ollama
except ImportError:
    raise ImportError("Install missing: pip install ollama")

try:
    from retrieval.router import RouteResult, Strategy
except ImportError:
    from router import RouteResult, Strategy

# ── configuration ─────────────────────────────────────────────────────────────
QDRANT_URL       = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME  = "access_anomaly_detective"
EMBED_MODEL      = "nomic-embed-text"
DEFAULT_TOP_K    = 8     # max results for semantic / hybrid search
FILTER_SCAN_LIMIT= 50    # max results for filter-only full scans
MAX_CONTEXT_CHARS= 12000 # hard cap on context sent to LLM

# ── result models ─────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    user_id:      str
    name:         str
    department:   str
    job_title:    str
    status:       str
    chunk_text:   str
    score:        float          # semantic similarity score (0–1), or 0 for filter-only
    risk_score:   float          # computed composite risk score (0–10)
    anomaly_types:list[str]
    metadata:     dict[str, Any]


@dataclass
class RetrievalResult:
    chunks:        list[RetrievedChunk]
    context_block: str           # formatted text sent to LLM
    sources:       list[dict]    # for UI citations
    strategy_used: str
    total_found:   int
    query_used:    str


# ── Qdrant filter builder ─────────────────────────────────────────────────────

def build_qdrant_filter(filters: dict) -> Optional[Filter]:
    """
    Converts the router's filter dict into a Qdrant Filter object.

    Supported filter dict keys:
      <field>              → MatchValue (exact equality)
      <field>__gte         → Range (greater than or equal)
      <field>__lte         → Range (less than or equal)
      <field>__contains    → MatchAny on list fields (Qdrant matches if any element matches)

    Boolean fields are stored as 'true'/'false' keyword strings.
    """
    if not filters:
        return None

    must_conditions = []

    for key, value in filters.items():
        if key.endswith("__gte"):
            field_name = key[:-5]
            must_conditions.append(
                FieldCondition(key=field_name, range=Range(gte=value))
            )
        elif key.endswith("__lte"):
            field_name = key[:-5]
            must_conditions.append(
                FieldCondition(key=field_name, range=Range(lte=value))
            )
        elif key.endswith("__contains"):
            field_name = key[:-10]
            # Qdrant matches if the list payload field contains this value
            must_conditions.append(
                FieldCondition(key=field_name, match=MatchAny(any=[value]))
            )
        else:
            # Exact match — handles strings, keyword booleans, and integers
            must_conditions.append(
                FieldCondition(key=key, match=MatchValue(value=value))
            )

    if not must_conditions:
        return None

    return Filter(must=must_conditions)


# ── risk scorer ───────────────────────────────────────────────────────────────

def compute_risk_score(metadata: dict) -> float:
    """
    Computes a composite risk score (0.0 – 10.0) from payload metadata.
    Higher = more concerning. Used to rank filter-only results where
    there's no semantic similarity score to sort by.

    Scoring logic mirrors what a real IAM analyst would prioritise:
      - SoD violations are the most critical (fraud enablement)
      - Orphaned accounts on terminated users are high risk
      - Over-privileged users are medium-high
      - Dormant access and after-hours are medium
    """
    score = 0.0

    if metadata.get("has_sod_violation") == "true":
        score += 4.0

    if metadata.get("is_orphaned") == "true":
        score += 3.0

    if metadata.get("has_critical_access") == "true":
        if metadata.get("job_title") in ("Analyst", "Senior Analyst"):
            score += 2.5   # over-privileged
        else:
            score += 1.0   # expected for senior roles

    if metadata.get("has_dormant_access") == "true":
        score += 1.5

    after_hours = metadata.get("after_hours_count", 0)
    if isinstance(after_hours, (int, float)) and after_hours >= 3:
        score += 1.0 + min(after_hours / 20, 1.0)   # caps at +2.0

    denied = metadata.get("denied_count", 0)
    if isinstance(denied, (int, float)) and denied >= 5:
        score += 0.5

    if metadata.get("status") == "terminated":
        score += 0.5   # extra weight beyond orphan flag

    return round(min(score, 10.0), 2)


# ── payload → RetrievedChunk ──────────────────────────────────────────────────

def payload_to_chunk(payload: dict, score: float = 0.0) -> RetrievedChunk:
    metadata = {k: v for k, v in payload.items()
                if k not in ("chunk_text", "chunk_id")}
    return RetrievedChunk(
        user_id       = payload.get("user_id", "unknown"),
        name          = payload.get("name", "unknown"),
        department    = payload.get("department", "unknown"),
        job_title     = payload.get("job_title", "unknown"),
        status        = payload.get("status", "unknown"),
        chunk_text    = payload.get("chunk_text", ""),
        score         = round(score, 4),
        risk_score    = compute_risk_score(payload),
        anomaly_types = payload.get("anomaly_types", []),
        metadata      = metadata,
    )


# ── retrieval strategies ──────────────────────────────────────────────────────

def retrieve_filter_only(
    client: QdrantClient,
    filters: dict,
    limit: int = FILTER_SCAN_LIMIT,
) -> list[RetrievedChunk]:
    """
    Scrolls the collection with payload filters. No embedding needed.
    Returns results sorted by risk score (highest first).
    """
    qdrant_filter = build_qdrant_filter(filters)

    results, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=qdrant_filter,   # None = scan all points
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    chunks = [payload_to_chunk(r.payload) for r in results]
    chunks.sort(key=lambda c: c.risk_score, reverse=True)
    return chunks


def retrieve_semantic_only(
    client: QdrantClient,
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[RetrievedChunk]:
    """
    Embeds the query and runs a pure vector search.
    Returns results ranked by cosine similarity.
    """
    response = ollama.embed(model=EMBED_MODEL, input=[query])
    query_vector = response["embeddings"][0]

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )

    return [payload_to_chunk(r.payload, score=r.score) for r in response.points]


def retrieve_hybrid(
    client: QdrantClient,
    query: str,
    filters: dict,
    top_k: int = DEFAULT_TOP_K,
) -> list[RetrievedChunk]:
    """
    Combines payload filtering with semantic search.
    The filter narrows the candidate set; the vector ranks within it.
    This is the most powerful mode — precise AND semantically ranked.
    """
    response = ollama.embed(model=EMBED_MODEL, input=[query])
    query_vector = response["embeddings"][0]

    qdrant_filter = build_qdrant_filter(filters)

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=qdrant_filter,
        limit=top_k,
        with_payload=True,
    )

    chunks = [payload_to_chunk(r.payload, score=r.score) for r in response.points]

    # If hybrid returned fewer than 3 results, the filter may be too narrow.
    # Fall back to a broader semantic search and apply filters in post-processing.
    if len(chunks) < 3:
        logger.debug(
            f"Hybrid returned {len(chunks)} results. "
            "Filter may be too narrow — running semantic fallback."
        )
        semantic_chunks = retrieve_semantic_only(client, query, top_k=top_k * 2)

        # Apply filter conditions manually as best-effort post-filter
        def matches_filters(c: RetrievedChunk) -> bool:
            for key, value in filters.items():
                if key.endswith("__gte"):
                    field = key[:-5]
                    if c.metadata.get(field, 0) < value:
                        return False
                elif key.endswith("__contains"):
                    field = key[:-10]
                    field_val = c.metadata.get(field, [])
                    if isinstance(field_val, list) and value not in field_val:
                        return False
                elif key not in ("__gte", "__lte", "__contains"):
                    if str(c.metadata.get(key, "")) != str(value):
                        return False
            return True

        filtered = [c for c in semantic_chunks if matches_filters(c)]
        combined = {c.user_id: c for c in chunks}
        for c in filtered:
            if c.user_id not in combined:
                combined[c.user_id] = c
        chunks = sorted(combined.values(), key=lambda x: x.score, reverse=True)[:top_k]

    return chunks


# ── deduplication ─────────────────────────────────────────────────────────────

def deduplicate(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """One chunk per user — keep the highest-scoring occurrence."""
    seen: dict[str, RetrievedChunk] = {}
    for c in chunks:
        if c.user_id not in seen or c.score > seen[c.user_id].score:
            seen[c.user_id] = c
    return list(seen.values())


# ── context block builder ─────────────────────────────────────────────────────

def build_context_block(chunks: list[RetrievedChunk], strategy: str) -> str:
    """
    Formats retrieved chunks into a clean context block for the LLM.

    Each chunk is wrapped with a numbered header so the LLM can cite
    specific users by number in its response (e.g. "[User 3]").

    The context block is capped at MAX_CONTEXT_CHARS to prevent
    blowing the LLM's context window on large filter-only result sets.
    """
    if not chunks:
        return "No relevant user records found in the access control database."

    lines = [
        f"RETRIEVED ACCESS RECORDS ({len(chunks)} users, strategy: {strategy})",
        "=" * 60,
        "",
    ]

    total_chars = 0
    included = 0

    for i, chunk in enumerate(chunks, 1):
        header = (
            f"[User {i}] {chunk.name} ({chunk.user_id}) "
            f"| {chunk.department} | {chunk.job_title} | {chunk.status.upper()}"
        )
        if chunk.risk_score > 0:
            header += f" | Risk score: {chunk.risk_score}/10"
        if chunk.anomaly_types:
            header += f" | Anomalies: {', '.join(chunk.anomaly_types)}"

        entry = f"{header}\n{'-' * len(header)}\n{chunk.chunk_text}\n"

        if total_chars + len(entry) > MAX_CONTEXT_CHARS and included >= 3:
            lines.append(
                f"[{len(chunks) - included} additional records truncated "
                f"to fit context window]"
            )
            break

        lines.append(entry)
        total_chars += len(entry)
        included += 1

    return "\n".join(lines)


def build_sources(chunks: list[RetrievedChunk]) -> list[dict]:
    """Builds a clean sources list for UI citation display."""
    return [
        {
            "user_id":      c.user_id,
            "name":         c.name,
            "department":   c.department,
            "job_title":    c.job_title,
            "status":       c.status,
            "anomaly_types":c.anomaly_types,
            "risk_score":   c.risk_score,
            "similarity":   c.score,
        }
        for c in chunks
    ]


# ── public interface ──────────────────────────────────────────────────────────

def retrieve(
    route_result: RouteResult,
    client: Optional[QdrantClient] = None,
    top_k: int = DEFAULT_TOP_K,
    verbose: bool = False,
) -> RetrievalResult:
    """
    Main entry point. Takes a RouteResult and returns a RetrievalResult
    with the context block and sources ready for the LLM chain.

    Args:
        route_result : Output from router.route()
        client       : Optional pre-built QdrantClient (reuse across calls)
        top_k        : Max results for semantic / hybrid search
        verbose      : Print retrieval details to stdout
    """
    if client is None:
        client = QdrantClient(url=QDRANT_URL)

    strategy = route_result.strategy
    filters  = route_result.filters
    sem_query= route_result.semantic_query or ""

    if verbose:
        print(f"\n[Retriever] Strategy: {strategy.value}")
        print(f"  Filters : {filters}")
        print(f"  Query   : {sem_query[:80]}")

    # ── Execute retrieval ──────────────────────────────────────────────────
    if strategy == Strategy.FILTER_ONLY:
        chunks = retrieve_filter_only(client, filters, limit=FILTER_SCAN_LIMIT)

    elif strategy == Strategy.SEMANTIC_ONLY:
        query = sem_query or "access anomalies and violations"
        chunks = retrieve_semantic_only(client, query, top_k=top_k)

    else:   # HYBRID
        query = sem_query or "access violations and anomalies"
        chunks = retrieve_hybrid(client, query, filters, top_k=top_k)

    # ── Post-processing ───────────────────────────────────────────────────
    chunks = deduplicate(chunks)
    total_found = len(chunks)

    if verbose:
        print(f"  Retrieved {total_found} unique users after deduplication.")

    # Sort: for filter-only use risk score; for semantic use similarity score
    if strategy == Strategy.FILTER_ONLY:
        chunks.sort(key=lambda c: c.risk_score, reverse=True)
    else:
        chunks.sort(key=lambda c: c.score, reverse=True)

    context_block = build_context_block(chunks, strategy.value)
    sources = build_sources(chunks)

    return RetrievalResult(
        chunks        = chunks,
        context_block = context_block,
        sources       = sources,
        strategy_used = strategy.value,
        total_found   = total_found,
        query_used    = sem_query,
    )


# ── standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        from retrieval.router import route
    except ImportError:
        from router import route
    client = QdrantClient(url=QDRANT_URL)

    test_cases = [
        ("List all terminated users who still have active role assignments.",
         "filter_only — should return orphaned accounts"),

        ("Which Finance analysts have critical-level access they shouldn't have?",
         "hybrid — Finance + Analyst filter + semantic risk concept"),

        ("Find users with unusual access patterns.",
         "semantic — no structural field, conceptual query"),

        ("Show me all users with SoD violations.",
         "filter_only — direct flag query"),
    ]

    print("\n=== Retriever Standalone Test ===\n")

    for query, description in test_cases:
        print(f"Query    : {query}")
        print(f"Expected : {description}")

        route_result = route(query, verbose=False)
        result = retrieve(route_result, client=client, verbose=True)

        print(f"Found    : {result.total_found} users")
        print(f"Strategy : {result.strategy_used}")
        if result.chunks:
            print(f"Top result: {result.chunks[0].name} "
                  f"(risk={result.chunks[0].risk_score}, "
                  f"anomalies={result.chunks[0].anomaly_types})")
        print("-" * 60)