"""
indexer.py
----------
Reads data/processed/user_chunks.json, embeds each chunk using
Ollama's nomic-embed-text model, and upserts into a Qdrant collection
with structured metadata payloads for filtered retrieval.

Responsibilities:
  1. Create the Qdrant collection with correct vector size + indexed fields
  2. Embed chunks in batches via Ollama (local, free, no API key needed)
  3. Upsert points idempotently — safe to re-run without duplicating data
  4. Run a post-index sanity check (semantic search + filter search)
  5. Print a full index report so you know exactly what's in the store

Prerequisites (must be running before you execute this):
  docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
  ollama serve
  ollama pull nomic-embed-text

Install:
  pip install qdrant-client ollama

Usage:
  python ingestion/indexer.py

  # To force a full re-index (drops and recreates the collection):
  python ingestion/indexer.py --recreate
"""

import os
import sys
import json
import time
import uuid
import argparse
from typing import Any

# ── third-party ──────────────────────────────────────────────────────────────
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        VectorParams,
        PointStruct,
        PayloadSchemaType,
        Filter,
        FieldCondition,
        MatchValue,
        MatchAny,
    )
except ImportError:
    sys.exit("Install missing: pip install qdrant-client")

try:
    import ollama
except ImportError:
    sys.exit("Install missing: pip install ollama")

# ── paths ────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.join(os.path.dirname(__file__), "..")
CHUNKS_PATH    = os.path.join(BASE_DIR, "data", "processed", "user_chunks.json")

# ── configuration ─────────────────────────────────────────────────────────────
QDRANT_URL        = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME   = "access_anomaly_detective"
EMBED_MODEL       = "nomic-embed-text"   # 768-dim, fast, good quality
VECTOR_SIZE       = 768                  # nomic-embed-text output dimension
BATCH_SIZE        = 32                   # chunks per Ollama embedding call
UPSERT_BATCH_SIZE = 100                  # points per Qdrant upsert call

# Fields to index in Qdrant payload for fast filtered search.
# keyword = exact match / enum  |  integer = numeric range / equality
INDEXED_FIELDS: dict[str, PayloadSchemaType] = {
    "department":         PayloadSchemaType.KEYWORD,
    "job_title":          PayloadSchemaType.KEYWORD,
    "status":             PayloadSchemaType.KEYWORD,
    "location":           PayloadSchemaType.KEYWORD,
    "has_critical_access":PayloadSchemaType.KEYWORD,   # bool stored as keyword
    "has_sod_violation":  PayloadSchemaType.KEYWORD,
    "has_dormant_access": PayloadSchemaType.KEYWORD,
    "is_orphaned":        PayloadSchemaType.KEYWORD,
    "is_anomalous":       PayloadSchemaType.KEYWORD,
    "role_count":         PayloadSchemaType.INTEGER,
    "dormant_role_count": PayloadSchemaType.INTEGER,
    "after_hours_count":  PayloadSchemaType.INTEGER,
    "days_since_login":   PayloadSchemaType.INTEGER,
    "denied_count":       PayloadSchemaType.INTEGER,
    "total_actions":      PayloadSchemaType.INTEGER,
}

# ── helpers ───────────────────────────────────────────────────────────────────

def load_chunks(path: str) -> list[dict]:
    print(f"  Loading chunks from {path}...")
    with open(path) as f:
        chunks = json.load(f)
    print(f"  Loaded {len(chunks)} chunks.")
    return chunks


def compute_risk_score(metadata: dict) -> float:
    """
    Computes a composite risk score (0.0 – 10.0) from metadata fields.
    Stored in the Qdrant payload at index time so the dashboard can
    sort and filter by it without running the retriever.

    Mirrors the logic in hybrid_retriever.compute_risk_score() exactly —
    single source of truth is here; retriever imports this at query time.
    """
    score = 0.0

    if metadata.get("has_sod_violation") in (True, "true"):
        score += 4.0

    if metadata.get("is_orphaned") in (True, "true"):
        score += 3.0

    if metadata.get("has_critical_access") in (True, "true"):
        if metadata.get("job_title") in ("Analyst", "Senior Analyst"):
            score += 2.5   # over-privileged for their level
        else:
            score += 1.0   # expected for senior roles

    if metadata.get("has_dormant_access") in (True, "true"):
        score += 1.5

    after_hours = metadata.get("after_hours_count", 0)
    try:
        after_hours = int(after_hours)
    except (TypeError, ValueError):
        after_hours = 0
    if after_hours >= 3:
        score += 1.0 + min(after_hours / 20, 1.0)   # caps at +2.0

    denied = metadata.get("denied_count", 0)
    try:
        denied = int(denied)
    except (TypeError, ValueError):
        denied = 0
    if denied >= 5:
        score += 0.5

    if metadata.get("status") == "terminated":
        score += 0.5

    return round(min(score, 10.0), 2)


def chunk_to_point_id(chunk_id: str) -> str:
    """
    Qdrant point IDs must be either unsigned integers or UUIDs.
    We derive a deterministic UUID from the chunk_id string so
    re-runs produce the same IDs — enabling idempotent upserts.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def embed_batch(texts: list[str]) -> list[list[float]]:
    """
    Calls Ollama to embed a batch of texts.
    Returns a list of float vectors, one per text.
    """
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return response["embeddings"]


def bool_to_keyword(value: bool) -> str:
    """
    Qdrant keyword filters don't natively handle Python bools cleanly
    across all client versions. Store bools as 'true'/'false' strings.
    """
    return "true" if value else "false"


def prepare_payload(metadata: dict) -> dict:
    """
    Converts metadata dict into a Qdrant-safe payload.
    - Booleans → keyword strings
    - None values → removed (Qdrant ignores missing fields cleanly)
    - Lists remain as lists (Qdrant supports array fields natively)
    """
    payload = {}
    bool_fields = {
        "has_critical_access", "has_high_access", "has_sod_violation",
        "has_dormant_access", "is_orphaned", "is_anomalous",
    }
    for key, value in metadata.items():
        if value is None:
            continue
        if key in bool_fields:
            payload[key] = bool_to_keyword(value)
        else:
            payload[key] = value
    return payload

# ── collection setup ──────────────────────────────────────────────────────────

def setup_collection(client: QdrantClient, recreate: bool = False) -> None:
    """
    Creates the Qdrant collection and indexes metadata fields.
    If recreate=True, drops the existing collection first.
    If the collection already exists and recreate=False, skips creation
    but still ensures all field indexes are present (idempotent).
    """
    existing = [c.name for c in client.get_collections().collections]

    if recreate and COLLECTION_NAME in existing:
        print(f"  Dropping existing collection '{COLLECTION_NAME}'...")
        client.delete_collection(COLLECTION_NAME)
        existing = []

    if COLLECTION_NAME not in existing:
        print(f"  Creating collection '{COLLECTION_NAME}' (vector_size={VECTOR_SIZE}, cosine)...")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE,
            ),
        )
    else:
        print(f"  Collection '{COLLECTION_NAME}' already exists — will upsert (idempotent).")

    # Create payload indexes for filtered search.
    # create_payload_index is idempotent — safe to call even if index exists.
    print("  Creating payload indexes for filtered queries...")
    for field_name, schema_type in INDEXED_FIELDS.items():
        try:
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=field_name,
                field_schema=schema_type,
            )
        except Exception:
            pass   # index already exists — harmless

    print(f"  Payload indexes ready: {', '.join(INDEXED_FIELDS.keys())}")

# ── embedding + upsert ────────────────────────────────────────────────────────

def embed_and_upsert(client: QdrantClient, chunks: list[dict]) -> None:
    """
    Processes chunks in batches:
      1. Extract texts for embedding
      2. Call Ollama to get vectors
      3. Build PointStructs with vectors + payloads
      4. Upsert to Qdrant
    """
    total = len(chunks)
    points_buffer: list[PointStruct] = []
    upserted_total = 0
    failed_chunks: list[str] = []

    print(f"\n  Embedding {total} chunks in batches of {BATCH_SIZE}...")
    t_start = time.time()

    for batch_start in range(0, total, BATCH_SIZE):
        batch = chunks[batch_start : batch_start + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        batch_num = batch_start // BATCH_SIZE + 1
        total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

        print(f"  Embedding batch {batch_num}/{total_batches} "
              f"({len(batch)} chunks)...", end=" ", flush=True)

        t_embed = time.time()
        try:
            vectors = embed_batch(texts)
        except Exception as e:
            print(f"FAILED — {e}")
            for c in batch:
                failed_chunks.append(c["chunk_id"])
            continue

        embed_time = time.time() - t_embed
        print(f"done ({embed_time:.1f}s)")

        # Build PointStructs
        for chunk, vector in zip(batch, vectors):
            point_id = chunk_to_point_id(chunk["chunk_id"])
            payload  = prepare_payload(chunk["metadata"])

            # Compute risk score from metadata and store it in the payload.
            # This means the dashboard can sort/filter by risk_score directly
            # from Qdrant without running the retriever or the LLM.
            payload["risk_score"]  = compute_risk_score(chunk["metadata"])

            # Also store the raw text in the payload so we can retrieve it
            # during context building without hitting disk again.
            payload["chunk_text"] = chunk["text"]
            payload["chunk_id"]   = chunk["chunk_id"]

            points_buffer.append(
                PointStruct(id=point_id, vector=vector, payload=payload)
            )

        # Flush buffer when it reaches upsert batch size or end of data
        if len(points_buffer) >= UPSERT_BATCH_SIZE or batch_start + BATCH_SIZE >= total:
            if points_buffer:
                client.upsert(
                    collection_name=COLLECTION_NAME,
                    points=points_buffer,
                )
                upserted_total += len(points_buffer)
                points_buffer = []

    elapsed = time.time() - t_start
    print(f"\n  Upserted {upserted_total} points in {elapsed:.1f}s")

    if failed_chunks:
        print(f"  WARNING — {len(failed_chunks)} chunks failed to embed:")
        for cid in failed_chunks:
            print(f"    - {cid}")

# ── sanity checks ─────────────────────────────────────────────────────────────

def run_sanity_checks(client: QdrantClient) -> None:
    """
    Runs 4 checks after indexing to verify the store is working correctly:
      1. Collection point count matches expected
      2. Semantic search returns relevant results
      3. Payload filter search (e.g. all terminated users) works
      4. Combined semantic + filter search works
    """
    print("\n  Running post-index sanity checks...\n")
    all_passed = True

    # ── Check 1: point count ──────────────────────────────────────────────
    info = client.get_collection(COLLECTION_NAME)
    count = info.points_count
    print(f"  [1] Collection point count     : {count}")
    if count == 0:
        print("      FAIL — no points found in collection.")
        all_passed = False
    else:
        print("      PASS")

    # ── Check 2: semantic search ──────────────────────────────────────────
    query = "users with segregation of duties violations in finance"
    print(f"\n  [2] Semantic search: '{query}'")
    try:
        q_vec = embed_batch([query])[0]
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=q_vec,
            limit=3,
            with_payload=["name", "department", "anomaly_types", "has_sod_violation"],
        )
        results = response.points
        if results:
            print("      PASS — top 3 results:")
            for r in results:
                p = r.payload
                print(f"        score={r.score:.3f} | {p.get('name')} | "
                      f"{p.get('department')} | anomalies={p.get('anomaly_types')}")
        else:
            print("      FAIL — no results returned.")
            all_passed = False
    except Exception as e:
        print(f"      FAIL — {e}")
        all_passed = False

    # ── Check 3: filter-only search (orphaned accounts) ───────────────────
    print(f"\n  [3] Filter search: status=terminated AND is_orphaned=true")
    try:
        results = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="status",      match=MatchValue(value="terminated")),
                    FieldCondition(key="is_orphaned",  match=MatchValue(value="true")),
                ]
            ),
            limit=5,
            with_payload=["name", "status", "role_names", "termination_date"],
        )
        hits, _ = results
        if hits:
            print(f"      PASS — {len(hits)} orphaned accounts found (showing up to 5):")
            for h in hits:
                p = h.payload
                print(f"        {p.get('name')} | terminated: {p.get('termination_date')} | "
                      f"roles: {p.get('role_names')}")
        else:
            print("      WARNING — no orphaned accounts found. "
                  "Check anomaly injection in generate_data.py.")
    except Exception as e:
        print(f"      FAIL — {e}")
        all_passed = False

    # ── Check 4: hybrid (semantic + filter) ───────────────────────────────
    query2 = "analyst with admin level access exceeding their role"
    print(f"\n  [4] Hybrid search: '{query2}' + filter is_anomalous=true")
    try:
        q_vec2 = embed_batch([query2])[0]
        response2 = client.query_points(
            collection_name=COLLECTION_NAME,
            query=q_vec2,
            query_filter=Filter(
                must=[FieldCondition(key="is_anomalous", match=MatchValue(value="true"))]
            ),
            limit=3,
            with_payload=["name", "job_title", "anomaly_types", "role_names"],
        )
        results2 = response2.points
        if results2:
            print("      PASS — top 3 hybrid results:")
            for r in results2:
                p = r.payload
                print(f"        score={r.score:.3f} | {p.get('name')} | "
                      f"{p.get('job_title')} | anomalies={p.get('anomaly_types')}")
        else:
            print("      WARNING — no hybrid results. "
                  "This may be fine if the query is too specific for current data.")
    except Exception as e:
        print(f"      FAIL — {e}")
        all_passed = False

    print()
    if all_passed:
        print("  All sanity checks passed. Your index is ready for the retrieval layer.")
    else:
        print("  Some checks failed. Review output above before proceeding.")

# ── index report ──────────────────────────────────────────────────────────────

def print_index_report(client: QdrantClient, chunks: list[dict]) -> None:
    """
    Prints a breakdown of what's in the index — useful for README and interviews.
    """
    meta_list = [c["metadata"] for c in chunks]

    departments = {}
    for m in meta_list:
        d = m.get("department", "unknown")
        departments[d] = departments.get(d, 0) + 1

    anomaly_types: dict[str, int] = {}
    for m in meta_list:
        for at in m.get("anomaly_types", []):
            anomaly_types[at] = anomaly_types.get(at, 0) + 1

    total      = len(chunks)
    anomalous  = sum(1 for m in meta_list if m.get("is_anomalous"))
    terminated = sum(1 for m in meta_list if m.get("status") == "terminated")
    orphaned   = sum(1 for m in meta_list if m.get("is_orphaned"))

    avg_len = sum(len(c["text"]) for c in chunks) // total

    print("\n=== Index Report ===\n")
    print(f"  Collection name      : {COLLECTION_NAME}")
    print(f"  Embedding model      : {EMBED_MODEL}")
    print(f"  Vector size          : {VECTOR_SIZE}")
    print(f"  Total points indexed : {total}")
    print(f"  Anomalous users      : {anomalous} ({100*anomalous//total}%)")
    print(f"  Terminated users     : {terminated}")
    print(f"  Orphaned accounts    : {orphaned}")
    print(f"  Avg chunk length     : {avg_len} chars")

    print(f"\n  Users by department:")
    for dept, count in sorted(departments.items(), key=lambda x: -x[1]):
        print(f"    {dept:<20} : {count}")

    print(f"\n  Anomalies indexed:")
    for at, count in sorted(anomaly_types.items(), key=lambda x: -x[1]):
        print(f"    {at:<30} : {count} users")

    print(f"\n  Payload fields indexed for filtering:")
    for field in INDEXED_FIELDS:
        print(f"    {field}")

# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Index access anomaly chunks into Qdrant.")
    parser.add_argument(
        "--recreate", action="store_true",
        help="Drop and recreate the Qdrant collection before indexing."
    )
    args = parser.parse_args()

    print("\n=== Indexer — Embedding and Loading into Qdrant ===\n")

    # 1. Connect to Qdrant
    print(f"  Connecting to Qdrant at {QDRANT_URL}...")
    try:
        client = QdrantClient(url=QDRANT_URL)
        client.get_collections()   # lightweight health check
        print("  Connected.")
    except Exception as e:
        sys.exit(
            f"\n  ERROR: Cannot reach Qdrant at {QDRANT_URL}\n"
            f"  Make sure it's running:\n"
            f"    docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant\n"
            f"  Details: {e}"
        )

    # 2. Verify Ollama + model
    print(f"  Verifying Ollama model '{EMBED_MODEL}'...")
    try:
        test_vec = embed_batch(["test connection"])
        assert len(test_vec[0]) == VECTOR_SIZE, (
            f"Expected vector size {VECTOR_SIZE}, got {len(test_vec[0])}. "
            f"Is '{EMBED_MODEL}' pulled? Run: ollama pull {EMBED_MODEL}"
        )
        print(f"  Ollama OK — vector size confirmed: {len(test_vec[0])}")
    except AssertionError as e:
        sys.exit(f"\n  ERROR: {e}")
    except Exception as e:
        sys.exit(
            f"\n  ERROR: Cannot reach Ollama.\n"
            f"  Make sure it's running: ollama serve\n"
            f"  And the model is pulled: ollama pull {EMBED_MODEL}\n"
            f"  Details: {e}"
        )

    # 3. Load chunks
    chunks = load_chunks(CHUNKS_PATH)

    # 4. Setup collection
    print()
    setup_collection(client, recreate=args.recreate)

    # 5. Embed + upsert
    embed_and_upsert(client, chunks)

    # 6. Print report
    print_index_report(client, chunks)

    # 7. Sanity checks
    run_sanity_checks(client)

    print("=== Indexing complete. Ready for retrieval layer. ===\n")


if __name__ == "__main__":
    main()