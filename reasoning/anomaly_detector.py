"""
anomaly_detector.py
-------------------
Proactive anomaly scanner — detects all 5 violation types by querying
Qdrant payload filters directly. No LLM, no embeddings, pure structured retrieval.

This is the canonical source of truth for:
  - Anomaly type definitions and their Qdrant filter mappings
  - Risk score computation from payload fields
  - Scanning logic for both single-type and full-org scans
  - Result models consumed by app.py (dashboard) and routes.py (/anomalies)

Why a dedicated module?
  Before this file, detection logic was duplicated across app.py and routes.py:
    - filter definitions defined twice
    - risk score computed differently in each place
    - no way to unit test detection independently of HTTP or Streamlit context

  Now both consumers import from here. One change propagates everywhere.

Usage:
    from reasoning.anomaly_detector import AnomalyDetector

    detector = AnomalyDetector(qdrant_client)

    # Full org scan — all anomaly types
    summary = detector.summary()

    # Scan one type
    result = detector.scan("sod_violation", limit=50)
    for user in result.records:
        print(user.name, user.risk_score, user.anomaly_types)
"""

import logging
from dataclasses import dataclass, field
from typing import Optional
import time

logger = logging.getLogger(__name__)

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Filter,
        FieldCondition,
        MatchValue,
        Range,
    )
except ImportError:
    raise ImportError("Install missing: pip install qdrant-client")

# ── constants ─────────────────────────────────────────────────────────────────

COLLECTION_NAME = "access_anomaly_detective"

# All valid anomaly type identifiers — single source of truth.
# "all" is a meta-type meaning any anomalous user.
ANOMALY_TYPES = [
    "sod_violation",
    "orphaned_account",
    "dormant_access",
    "over_privileged",
    "after_hours_access",
    "all",
]

# Maps anomaly type → (qdrant_field, match_value, range_gte)
# range_gte is used for numeric thresholds (after_hours_count >= 3)
# match_value is used for boolean keyword fields
_FILTER_SPEC: dict[str, tuple[str, Optional[str], Optional[int]]] = {
    "sod_violation":     ("has_sod_violation",   "true", None),
    "orphaned_account":  ("is_orphaned",          "true", None),
    "dormant_access":    ("has_dormant_access",   "true", None),
    "over_privileged":   ("has_critical_access",  "true", None),
    "after_hours_access":("after_hours_count",    None,   3),
    "all":               ("is_anomalous",         "true", None),
}

# Risk score weights — mirrors indexer.py compute_risk_score() exactly.
# Defined once here so the dashboard, API, and tests all use the same logic.
_RISK_WEIGHTS = {
    "sod":        4.0,
    "orphaned":   3.0,
    "critical_analyst": 2.5,   # critical access + analyst job level
    "critical_other":   1.0,   # critical access + senior job level (expected)
    "dormant":    1.5,
    "terminated": 0.5,
    "denied_gte5":0.5,
    # after_hours: 1.0 base + min(count/20, 1.0) bonus, capped at +2.0
}

ANALYST_TITLES = {"Analyst", "Senior Analyst"}

# ── result models ─────────────────────────────────────────────────────────────

@dataclass
class DetectedUser:
    """A single user record returned from an anomaly scan."""
    user_id:             str
    name:                str
    email:               str
    department:          str
    job_title:           str
    status:              str
    location:            str
    hire_date:           Optional[str]
    termination_date:    Optional[str]
    role_names:          list[str]
    role_count:          int
    systems_with_access: list[str]
    anomaly_types:       list[str]
    risk_score:          float
    has_sod_violation:   bool
    sod_violation_pairs: list[list[str]]
    is_orphaned:         bool
    has_dormant_access:  bool
    dormant_role_count:  int
    has_critical_access: bool
    after_hours_count:   int
    days_since_login:    int
    denied_count:        int
    total_actions:       int


@dataclass
class ScanResult:
    """Returned by AnomalyDetector.scan()."""
    anomaly_type:  str
    total_found:   int
    critical_count:int   # risk_score >= 6
    high_count:    int   # risk_score 4–5.9
    medium_count:  int   # risk_score 2–3.9
    low_count:     int   # risk_score 0–1.9
    records:       list[DetectedUser]
    scan_time_ms:  int


@dataclass
class OrgSummary:
    """Returned by AnomalyDetector.summary() — counts for all types."""
    total_anomalous_users: int
    by_type:               dict[str, int]
    scan_time_ms:          int


# ── core functions ────────────────────────────────────────────────────────────

def build_qdrant_filter(anomaly_type: str) -> Filter:
    """
    Returns the Qdrant Filter for a given anomaly type.
    Raises ValueError for unknown types.
    """
    if anomaly_type not in _FILTER_SPEC:
        raise ValueError(
            f"Unknown anomaly_type '{anomaly_type}'. "
            f"Valid values: {ANOMALY_TYPES}"
        )

    field, match_val, gte_val = _FILTER_SPEC[anomaly_type]

    if gte_val is not None:
        return Filter(must=[FieldCondition(key=field, range=Range(gte=gte_val))])

    return Filter(must=[FieldCondition(key=field, match=MatchValue(value=match_val))])


def compute_risk_score(payload: dict) -> float:
    """
    Computes a composite risk score (0.0 – 10.0) from a Qdrant payload dict.

    This is THE canonical implementation. It is called:
      - By indexer.py at index time (score stored in payload)
      - By this module at scan time (fallback if stored score is 0)
      - By app.py via get_risk_score() as a live fallback for the dashboard

    Keeping one implementation here and importing it everywhere ensures
    the score means the same thing regardless of where it's computed.
    """
    score = 0.0

    def as_bool(val) -> bool:
        return val in (True, "true", "True", 1)

    def as_int(val) -> int:
        try:
            return int(val or 0)
        except (TypeError, ValueError):
            return 0

    if as_bool(payload.get("has_sod_violation")):
        score += _RISK_WEIGHTS["sod"]

    if as_bool(payload.get("is_orphaned")):
        score += _RISK_WEIGHTS["orphaned"]

    if as_bool(payload.get("has_critical_access")):
        if payload.get("job_title") in ANALYST_TITLES:
            score += _RISK_WEIGHTS["critical_analyst"]
        else:
            score += _RISK_WEIGHTS["critical_other"]

    if as_bool(payload.get("has_dormant_access")):
        score += _RISK_WEIGHTS["dormant"]

    after_hours = as_int(payload.get("after_hours_count"))
    if after_hours >= 3:
        score += 1.0 + min(after_hours / 20, 1.0)

    if as_int(payload.get("denied_count")) >= 5:
        score += _RISK_WEIGHTS["denied_gte5"]

    if payload.get("status") == "terminated":
        score += _RISK_WEIGHTS["terminated"]

    return round(min(score, 10.0), 2)


def get_risk_score(payload: dict) -> float:
    """
    Returns the stored risk_score from a Qdrant payload if present and > 0.
    Falls back to live computation via compute_risk_score().

    This handles two cases:
      1. Records indexed after the fix — have risk_score stored. Fast path.
      2. Records indexed before the fix — score is 0 or missing. Recomputes.
    """
    stored = payload.get("risk_score")
    try:
        stored = float(stored)
        if stored > 0:
            return stored
    except (TypeError, ValueError):
        pass
    return compute_risk_score(payload)


def payload_to_detected_user(payload: dict) -> DetectedUser:
    """Converts a raw Qdrant payload dict to a DetectedUser dataclass."""
    def as_bool(val) -> bool:
        return val in (True, "true", "True", 1)

    def as_int(val, default=0) -> int:
        try:
            return int(val or default)
        except (TypeError, ValueError):
            return default

    return DetectedUser(
        user_id             = payload.get("user_id", ""),
        name                = payload.get("name", ""),
        email               = payload.get("email", ""),
        department          = payload.get("department", ""),
        job_title           = payload.get("job_title", ""),
        status              = payload.get("status", ""),
        location            = str(payload.get("location", "") or ""),
        hire_date           = payload.get("hire_date"),
        termination_date    = payload.get("termination_date"),
        role_names          = payload.get("role_names", []),
        role_count          = as_int(payload.get("role_count")),
        systems_with_access = payload.get("systems_with_access", []),
        anomaly_types       = payload.get("anomaly_types", []),
        risk_score          = get_risk_score(payload),
        has_sod_violation   = as_bool(payload.get("has_sod_violation")),
        sod_violation_pairs = payload.get("sod_violation_pairs", []),
        is_orphaned         = as_bool(payload.get("is_orphaned")),
        has_dormant_access  = as_bool(payload.get("has_dormant_access")),
        dormant_role_count  = as_int(payload.get("dormant_role_count")),
        has_critical_access = as_bool(payload.get("has_critical_access")),
        after_hours_count   = as_int(payload.get("after_hours_count")),
        days_since_login    = as_int(payload.get("days_since_login", 9999)),
        denied_count        = as_int(payload.get("denied_count")),
        total_actions       = as_int(payload.get("total_actions")),
    )

# ── detector class ────────────────────────────────────────────────────────────

class AnomalyDetector:
    """
    Proactive anomaly scanner. Operates entirely on Qdrant payload filters —
    no LLM calls, no embeddings, no network calls beyond Qdrant.

    Instantiate once and reuse across requests (the Qdrant client is thread-safe).

    Example:
        client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
        detector = AnomalyDetector(client)

        summary = detector.summary()
        print(summary.by_type)
        # {'sod_violation': 10, 'orphaned_account': 15, ...}

        result = detector.scan("sod_violation", limit=50)
        for user in result.records:
            print(f"{user.name} — risk: {user.risk_score}/10")
    """

    def __init__(self, client: QdrantClient, collection: str = COLLECTION_NAME):
        self._client     = client
        self._collection = collection

    def scan(
        self,
        anomaly_type: str = "all",
        limit: int = 200,
        min_risk_score: float = 0.0,
        department: Optional[str] = None,
    ) -> ScanResult:
        """
        Scans for users matching the given anomaly type.

        Args:
            anomaly_type    : One of ANOMALY_TYPES. "all" returns every flagged user.
            limit           : Max records to retrieve from Qdrant (pre-filter).
            min_risk_score  : Post-filter — only return users with score >= this value.
            department      : Optional — restrict to a single department.

        Returns:
            ScanResult with ranked records and summary counts.
        """
        if anomaly_type not in ANOMALY_TYPES:
            raise ValueError(
                f"Unknown anomaly_type '{anomaly_type}'. Valid: {ANOMALY_TYPES}"
            )

        t_start = time.time()
        qdrant_filter = build_qdrant_filter(anomaly_type)

        try:
            results, _ = self._client.scroll(
                collection_name=self._collection,
                scroll_filter=qdrant_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as e:
            logger.error(f"Qdrant scroll failed for anomaly_type={anomaly_type}: {e}")
            raise RuntimeError(f"Qdrant scan failed: {e}") from e

        records: list[DetectedUser] = []
        for r in results:
            try:
                user = payload_to_detected_user(r.payload)
            except Exception as e:
                logger.warning(f"Skipping malformed record {r.id}: {e}")
                continue

            # Post-filters (applied in Python after Qdrant retrieval)
            if user.risk_score < min_risk_score:
                continue
            if department and user.department != department:
                continue

            records.append(user)

        # Sort by risk score descending — highest risk users first
        records.sort(key=lambda u: u.risk_score, reverse=True)

        critical = sum(1 for u in records if u.risk_score >= 6)
        high     = sum(1 for u in records if 4 <= u.risk_score < 6)
        medium   = sum(1 for u in records if 2 <= u.risk_score < 4)
        low      = sum(1 for u in records if 0 <= u.risk_score < 2)

        return ScanResult(
            anomaly_type   = anomaly_type,
            total_found    = len(records),
            critical_count = critical,
            high_count     = high,
            medium_count   = medium,
            low_count      = low,
            records        = records,
            scan_time_ms   = int((time.time() - t_start) * 1000),
        )

    def summary(self) -> OrgSummary:
        """
        Returns counts for all anomaly types in a single method call.
        Runs 6 parallel-equivalent scroll queries (one per type).

        Used by:
          - Dashboard metric cards (Streamlit)
          - GET /anomalies/summary (FastAPI)
        """
        t_start = time.time()
        counts: dict[str, int] = {}

        for at in ANOMALY_TYPES:
            try:
                qdrant_filter = build_qdrant_filter(at)
                hits, _ = self._client.scroll(
                    collection_name=self._collection,
                    scroll_filter=qdrant_filter,
                    limit=1000,
                    with_payload=False,
                    with_vectors=False,
                )
                counts[at] = len(hits)
            except Exception as e:
                logger.warning(f"Summary count failed for {at}: {e}")
                counts[at] = -1   # -1 signals error for this type

        total_anomalous = counts.pop("all", 0)

        return OrgSummary(
            total_anomalous_users = total_anomalous,
            by_type               = counts,
            scan_time_ms          = int((time.time() - t_start) * 1000),
        )

    def top_risks(self, n: int = 10) -> list[DetectedUser]:
        """
        Returns the n highest-risk users across all anomaly types.
        Useful for a "critical alerts" view or a daily digest report.
        """
        result = self.scan("all", limit=500)
        return result.records[:n]

    def users_by_department(self, department: str) -> ScanResult:
        """
        Returns all anomalous users in a specific department.
        Convenience wrapper around scan() with department filter.
        """
        return self.scan("all", limit=500, department=department)


# ── standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("\n=== AnomalyDetector Standalone Test ===\n")

    try:
        client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
        client.get_collections()
        print("  Qdrant connected.\n")
    except Exception as e:
        sys.exit(f"  Cannot reach Qdrant: {e}\n  Run: docker run -p 6333:6333 qdrant/qdrant")

    detector = AnomalyDetector(client)

    # Test 1 — full org summary
    print("[1] Organisation-wide anomaly summary:")
    summary = detector.summary()
    print(f"    Total anomalous users : {summary.total_anomalous_users}")
    for at, count in summary.by_type.items():
        status = "ERROR" if count == -1 else str(count)
        print(f"    {at:<25} : {status}")
    print(f"    Scan time             : {summary.scan_time_ms}ms\n")

    # Test 2 — scan each type
    for at in [at for at in ANOMALY_TYPES if at != "all"]:
        result = detector.scan(at, limit=50)
        top = result.records[0] if result.records else None
        print(f"[2] {at}")
        print(f"    Found     : {result.total_found}  "
              f"(critical={result.critical_count},high={result.high_count}, "
              f"medium={result.medium_count}, low={result.low_count})")
        if top:
            print(f"    Top risk  : {top.name} ({top.user_id}) — "
                  f"score={top.risk_score}/10 — "
                  f"anomalies={top.anomaly_types}")
        print(f"    Scan time : {result.scan_time_ms}ms\n")

    # Test 3 — top 5 risks across the org
    print("[3] Top 5 highest-risk users across the organisation:")
    top_risks = detector.top_risks(n=5)
    for i, u in enumerate(top_risks, 1):
        print(f"    {i}. {u.name} ({u.user_id}) | {u.department} | "
              f"risk={u.risk_score}/10 | {u.anomaly_types}")

    # Test 4 — risk score computation
    print("\n[4] Risk score computation test:")
    test_cases = [
        ({"has_sod_violation": "true", "is_orphaned": "true",
          "job_title": "Analyst", "has_critical_access": "true",
          "status": "terminated"}, "SoD + Orphaned + Over-priv + Terminated → expect 10.0"),
        ({"has_dormant_access": "true", "after_hours_count": 6,
          "denied_count": 7}, "Dormant + After-hours + Denied → expect 3.3"),
        ({"has_critical_access": "true", "job_title": "Director"},
         "Critical access, Director level → expect 1.0"),
        ({}, "No anomalies → expect 0.0"),
    ]
    for payload, description in test_cases:
        score = compute_risk_score(payload)
        print(f"    {description}")
        print(f"    Score: {score}/10\n")

    print("=== All tests complete ===\n")