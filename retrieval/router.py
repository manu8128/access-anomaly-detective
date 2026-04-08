"""
router.py
---------
Classifies every incoming user question into one of three retrieval strategies:

  STRATEGY 1 — filter_only
    The question has a direct structural answer. No semantic search needed.
    Answer comes purely from Qdrant payload filters.
    Examples:
      "List all terminated users with active roles"
      "Which users have roles unused for 90 days?"
      "Show me all Finance department users"
      "How many users have critical access?"

  STRATEGY 2 — semantic_only
    The question is conceptual or investigative. No specific structured
    field maps to the intent. Needs vector similarity search.
    Examples:
      "Find users with unusual access patterns"
      "Who might be a fraud risk?"
      "Summarise the overall access health of the organisation"

  STRATEGY 3 — hybrid
    The question combines a structured constraint with a semantic concept.
    Filter narrows the search space; semantic ranks within it.
    Examples:
      "Which Finance analysts have admin-level access?"
      "Are there over-privileged users in the IT department?"
      "Show me terminated users who accessed sensitive systems"

The router uses a two-step approach:
  Step 1 — Rule-based fast path: catches obvious filter patterns with
            regex/keyword matching. No LLM call needed. Fast + free.
  Step 2 — LLM classification: for ambiguous questions, calls the local
            Ollama LLM to classify intent and extract filter parameters.

This layered approach means simple structured queries cost zero tokens.
"""

import re
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

# ── retrieval strategy ────────────────────────────────────────────────────────

class Strategy(str, Enum):
    FILTER_ONLY   = "filter_only"
    SEMANTIC_ONLY = "semantic_only"
    HYBRID        = "hybrid"


@dataclass
class RouteResult:
    """
    The router's output. Consumed by hybrid_retriever.py to execute retrieval.
    """
    strategy:      Strategy
    filters:       dict = field(default_factory=dict)
    semantic_query:str  = ""
    reasoning:     str  = ""    # why the router chose this strategy
    confidence:    str  = "high"  # high | medium | low

    def __repr__(self):
        return (
            f"RouteResult(strategy={self.strategy.value}, "
            f"filters={self.filters}, "
            f"semantic_query='{self.semantic_query[:60]}...', "
            f"confidence={self.confidence})"
        )


# ── filter extraction helpers ─────────────────────────────────────────────────

# Canonical values as stored in Qdrant payloads
DEPARTMENTS  = ["Finance", "IT", "HR", "Sales", "Operations", "Legal", "Procurement"]
JOB_TITLES   = ["Analyst", "Senior Analyst", "Manager", "Senior Manager",
                 "Director", "VP", "C-Suite"]
STATUSES     = ["active", "inactive", "terminated"]
SENSITIVITIES= ["low", "medium", "high", "critical"]
SYSTEMS      = ["SAP", "Salesforce", "Workday", "Oracle", "ServiceNow",
                "GitHub", "AWS", "Jira"]

# Anomaly type keywords → payload field
ANOMALY_KEYWORD_MAP = {
    "sod":                "has_sod_violation",
    "segregation":        "has_sod_violation",
    "conflict":           "has_sod_violation",
    "orphan":             "is_orphaned",
    "terminated":         None,   # handled separately via status filter
    "dormant":            "has_dormant_access",
    "unused":             "has_dormant_access",
    "over-privileged":    None,   # handled via job_title + sensitivity
    "overprivileged":     None,
    "after.hours":        None,   # handled via after_hours_count
    "after hours":        None,
    "after-hours":        None,
    "anomal":             "is_anomalous",
    "violation":          "is_anomalous",
    "suspicious":         "is_anomalous",
    "risk":               "is_anomalous",
}


def extract_department(text: str) -> Optional[str]:
    t = text.lower()
    for dept in DEPARTMENTS:
        if dept.lower() in t:
            return dept
    return None


def extract_job_title(text: str) -> Optional[str]:
    t = text.lower()
    # Check longest first to avoid "Analyst" matching "Senior Analyst"
    for title in sorted(JOB_TITLES, key=len, reverse=True):
        if title.lower() in t:
            return title
    return None


def extract_status(text: str) -> Optional[str]:
    t = text.lower()
    if "terminat" in t or "ex-employee" in t or "offboard" in t:
        return "terminated"
    if "inactive" in t:
        return "inactive"
    if "active" in t and "terminat" not in t:
        return "active"
    return None


def extract_sensitivity(text: str) -> Optional[str]:
    t = text.lower()
    for s in reversed(SENSITIVITIES):   # critical first
        if s in t:
            return s
    if "admin" in t or "privilege" in t or "superuser" in t:
        return "critical"
    return None


def extract_system(text: str) -> Optional[str]:
    t = text.lower()
    for sys in SYSTEMS:
        if sys.lower() in t:
            return sys
    return None


def extract_days_threshold(text: str) -> Optional[int]:
    """Extracts a day count from phrases like 'unused for 90 days', '60+ days'."""
    match = re.search(r"(\d+)\s*(?:\+\s*)?days?", text.lower())
    if match:
        return int(match.group(1))
    if "90" in text:
        return 90
    if "60" in text:
        return 60
    if "30" in text:
        return 30
    return None


def build_filters_from_text(text: str) -> dict:
    """
    Extracts structured filter parameters from raw query text.
    Returns a dict of Qdrant-compatible filter conditions.
    """
    filters = {}
    t = text.lower()

    dept = extract_department(text)
    if dept:
        filters["department"] = dept

    title = extract_job_title(text)
    if title:
        filters["job_title"] = title

    status = extract_status(text)
    if status:
        filters["status"] = status

    sensitivity = extract_sensitivity(text)
    if sensitivity:
        if sensitivity == "critical":
            filters["has_critical_access"] = "true"
        elif sensitivity in ("high", "critical"):
            filters["has_high_access"] = "true"

    system = extract_system(text)
    if system:
        filters["systems_with_access__contains"] = system

    days = extract_days_threshold(text)
    if days:
        filters["days_since_login__gte"] = days

    # Anomaly-specific flags
    if "orphan" in t or ("terminat" in t and ("role" in t or "access" in t)):
        filters["is_orphaned"] = "true"

    if any(k in t for k in ["sod", "segregation of duties", "conflict"]):
        filters["has_sod_violation"] = "true"

    if any(k in t for k in ["dormant", "unused", "not used", "never used"]):
        filters["has_dormant_access"] = "true"

    if any(k in t for k in ["anomal", "violation", "suspicious", "risk", "flag"]):
        filters["is_anomalous"] = "true"

    if "after" in t and "hour" in t:
        filters["after_hours_count__gte"] = 3

    return filters


# ── rule-based fast path ──────────────────────────────────────────────────────

# Patterns that are DEFINITIVELY filter-only — no ambiguity
FILTER_ONLY_PATTERNS = [
    r"\bhow many\b",
    r"\blist all\b",
    r"\bshow (me )?all\b",
    r"\bcount\b.*\busers?\b",
    r"\bwhich users?\b.*(department|team|group)",
    r"\ball (active|inactive|terminated)\b",
    r"\bstill have access\b",
    r"\bnot used in\b",
    r"\bunused for\b",
    r"\bnever (been )?used\b",
    r"\bgrant(ed)? (in|during|last|this)\b",
    r"\bnew (role|access)\b.*(last|past|this)\b",
]

# Patterns that are DEFINITIVELY semantic — no structural field maps to them
SEMANTIC_ONLY_PATTERNS = [
    r"\bunusual\b",
    r"\banomal(ous|y|ies)\b",
    r"\bfraud risk\b",
    r"\boverall (health|posture|status)\b",
    r"\bsummar(ise|ize|y)\b.*(organisation|organization|company|overall)",
    r"\bwhat (should|could|might)\b",
    r"\bexplain\b",
    r"\bwhy (does|do|did|is|are)\b",
    r"\bpattern\b",
    r"\bbehaviour\b",
    r"\bbehavior\b",
]


def rule_based_route(query: str) -> Optional[RouteResult]:
    """
    Fast path — classifies the query using regex patterns.
    Returns a RouteResult if confident, or None to fall through to LLM routing.
    """
    q = query.lower()
    filters = build_filters_from_text(query)

    # Check filter-only patterns
    for pattern in FILTER_ONLY_PATTERNS:
        if re.search(pattern, q):
            # If also has structural filters extracted, it's a pure filter query
            if filters:
                return RouteResult(
                    strategy=Strategy.FILTER_ONLY,
                    filters=filters,
                    semantic_query="",
                    reasoning=f"Matched filter-only pattern '{pattern}' with extracted filters {filters}.",
                    confidence="high",
                )
            # Even without filters, list/count queries are filter-only (scan all)
            return RouteResult(
                strategy=Strategy.FILTER_ONLY,
                filters={},
                semantic_query="",
                reasoning=f"Matched filter-only pattern '{pattern}' — full scan query.",
                confidence="high",
            )

    # Check semantic-only patterns
    for pattern in SEMANTIC_ONLY_PATTERNS:
        if re.search(pattern, q):
            return RouteResult(
                strategy=Strategy.SEMANTIC_ONLY,
                filters={},
                semantic_query=query,
                reasoning=f"Matched semantic-only pattern '{pattern}'.",
                confidence="high",
            )

    # Hybrid: has both structural keywords and semantic intent
    has_structural = bool(filters)
    # Semantic intent signals (beyond pure list/count)
    semantic_signals = any(kw in q for kw in [
        "risk", "suspicious", "exceed", "beyond", "inappropriate",
        "should not", "shouldn't", "unusual", "flag", "concern",
        "violat", "conflict", "problematic",
    ])

    if has_structural and semantic_signals:
        return RouteResult(
            strategy=Strategy.HYBRID,
            filters=filters,
            semantic_query=query,
            reasoning=f"Structural filters {list(filters.keys())} combined with semantic signals.",
            confidence="high",
        )

    # If only structural filters found with no semantic signals → filter_only
    if has_structural and not semantic_signals:
        return RouteResult(
            strategy=Strategy.FILTER_ONLY,
            filters=filters,
            semantic_query="",
            reasoning=f"Only structural filters found: {list(filters.keys())}.",
            confidence="medium",
        )

    return None   # fall through to LLM routing


# ── LLM-based routing (fallback for ambiguous queries) ───────────────────────

LLM_ROUTER_PROMPT = """You are a query router for an enterprise access control intelligence system.

Your job is to classify an incoming question into exactly one retrieval strategy
and extract any structured filter parameters present in the question.

Available strategies:
  - filter_only   : question has a direct structured answer (list, count, show all X where Y)
  - semantic_only : question is conceptual/investigative (unusual patterns, risk, summarise)
  - hybrid        : question combines a structural constraint with a semantic concept

Available filter fields:
  department         : Finance, IT, HR, Sales, Operations, Legal, Procurement
  job_title          : Analyst, Senior Analyst, Manager, Senior Manager, Director, VP, C-Suite
  status             : active, inactive, terminated
  has_critical_access: true / false
  has_sod_violation  : true / false
  is_orphaned        : true / false
  has_dormant_access : true / false
  is_anomalous       : true / false
  after_hours_count__gte : integer (e.g. 3)
  days_since_login__gte  : integer (e.g. 90)

Respond ONLY with a valid JSON object. No explanation outside the JSON.

{
  "strategy": "filter_only" | "semantic_only" | "hybrid",
  "filters": { <field>: <value> },
  "semantic_query": "<rephrased query optimised for vector search, or empty string>",
  "reasoning": "<one sentence>",
  "confidence": "high" | "medium" | "low"
}

Question: {question}"""


def llm_route(query: str, llm_model: str = "llama3.2") -> RouteResult:
    """
    Falls back to the local Ollama LLM for ambiguous queries.
    Returns a RouteResult parsed from the LLM's JSON response.
    """
    try:
        import ollama

        prompt = LLM_ROUTER_PROMPT.format(question=query)
        response = ollama.chat(
            model=llm_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},    # deterministic
        )
        raw = response["message"]["content"].strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("```").strip()

        parsed = json.loads(raw)

        return RouteResult(
            strategy=Strategy(parsed.get("strategy", "semantic_only")),
            filters=parsed.get("filters", {}),
            semantic_query=parsed.get("semantic_query", query),
            reasoning=parsed.get("reasoning", "LLM classified."),
            confidence=parsed.get("confidence", "medium"),
        )

    except json.JSONDecodeError as e:
        logger.warning(f"LLM router returned invalid JSON: {e}. Falling back to semantic.")
        return RouteResult(
            strategy=Strategy.SEMANTIC_ONLY,
            filters={},
            semantic_query=query,
            reasoning="LLM returned unparseable JSON — defaulted to semantic search.",
            confidence="low",
        )
    except Exception as e:
        logger.warning(f"LLM router failed: {e}. Falling back to semantic.")
        return RouteResult(
            strategy=Strategy.SEMANTIC_ONLY,
            filters={},
            semantic_query=query,
            reasoning=f"LLM unavailable ({e}) — defaulted to semantic search.",
            confidence="low",
        )


# ── public interface ──────────────────────────────────────────────────────────

def route(query: str, llm_model: str = "llama3.2", verbose: bool = False) -> RouteResult:
    """
    Main entry point. Call this from the retriever and the chain.

    Args:
        query     : The user's natural language question.
        llm_model : Ollama model name to use for fallback classification.
        verbose   : If True, prints routing decision to stdout.

    Returns:
        RouteResult with strategy, filters, and semantic_query populated.
    """
    query = query.strip()

    # Step 1 — fast rule-based path
    result = rule_based_route(query)

    # Step 2 — LLM fallback for ambiguous queries
    if result is None:
        logger.debug("Rule-based router returned None — falling back to LLM router.")
        result = llm_route(query, llm_model=llm_model)

    if verbose:
        print(f"\n[Router]")
        print(f"  Query    : {query}")
        print(f"  Strategy : {result.strategy.value}")
        print(f"  Filters  : {result.filters}")
        print(f"  Sem query: {result.semantic_query}")
        print(f"  Reason   : {result.reasoning}")
        print(f"  Confidence: {result.confidence}")

    return result


# ── standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_queries = [
        # Should be filter_only
        "List all terminated users who still have active role assignments.",
        "How many users have critical-sensitivity access?",
        "Show me all Finance department users.",
        "Which users have roles unused for 90 days?",
        "Which users were granted new roles in the last 30 days?",
        # Should be semantic_only
        "Find users with unusual access patterns.",
        "Summarise the overall access health of the organisation.",
        "Who might be a fraud risk based on their access?",
        # Should be hybrid
        "Which Finance analysts have critical-level access they shouldn't have?",
        "Are there over-privileged users in the IT department?",
        "Show me terminated users in HR who still have Workday access.",
        "Which IT users have suspicious after-hours login activity?",
    ]

    print("\n=== Router Standalone Test ===\n")
    for q in test_queries:
        result = route(q, verbose=False)
        print(f"  [{result.strategy.value:<14}] {q}")
        if result.filters:
            print(f"    filters: {result.filters}")
    print()