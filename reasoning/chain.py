"""
chain.py
--------
The core RAG chain. Connects router → retriever → prompt → LLM → answer.

Public interface:
    chain = AccessAnomalyChain()
    result = chain.ask("Which users have SoD violations?")

    result.answer        — the LLM's response
    result.sources       — list of user records cited
    result.strategy_used — filter_only / semantic_only / hybrid
    result.total_found   — number of users retrieved
    result.conversation  — full conversation history

Design decisions:

  1. Stateful conversation history
     The chain remembers the last N exchanges. Follow-up questions like
     "which of those users also have dormant access?" work correctly
     because prior context is injected into every new prompt.

  2. Two prompt templates
     ANALYSIS_PROMPT  — used when retrieved chunks are present.
                        Instructs the LLM to ground every claim in
                        the retrieved records and cite user IDs.
     FALLBACK_PROMPT  — used when retrieval returns nothing.
                        LLM explains why it found nothing and suggests
                        a reformulation.

  3. LLM-agnostic design
     Supports Ollama (local, free) and OpenAI (demo/production).
     Switch by setting LLM_PROVIDER in your .env file.
     The rest of the chain is identical.

  4. Structured output
     Every ask() returns a ChainResult dataclass — not a raw string.
     This makes the Streamlit UI, FastAPI, and RAGAS evaluation all
     consume the same interface without parsing LLM text.

  5. LangSmith tracing
     If LANGCHAIN_API_KEY is set in .env, every chain run is traced
     automatically. No code changes needed.

Environment variables (.env):
    LLM_PROVIDER=ollama          # "ollama" or "openai"
    OLLAMA_MODEL=llama3.2        # model name for Ollama
    OPENAI_API_KEY=sk-...        # only needed if LLM_PROVIDER=openai
    OPENAI_MODEL=gpt-4o-mini     # only needed if LLM_PROVIDER=openai
    LANGCHAIN_API_KEY=ls__...    # optional, enables LangSmith tracing
    LANGCHAIN_PROJECT=access-anomaly-detective
"""

import os
import sys
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

# ── LangSmith tracing (automatic if API key present) ─────────────────────────
if os.getenv("LANGCHAIN_API_KEY"):
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_PROJECT", "access-anomaly-detective")

# ── third-party ───────────────────────────────────────────────────────────────
try:
    from qdrant_client import QdrantClient
except ImportError:
    sys.exit("Install missing: pip install qdrant-client")

try:
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    from langchain_core.output_parsers import StrOutputParser
except ImportError:
    sys.exit("Install missing: pip install langchain langchain-core")

# ── local modules ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from retrieval.router import route, RouteResult
from retrieval.hybrid_retriever import retrieve, RetrievalResult

# ── configuration ─────────────────────────────────────────────────────────────
QDRANT_URL        = os.getenv("QDRANT_URL", "http://localhost:6333")
LLM_PROVIDER      = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_MODEL      = os.getenv("OLLAMA_MODEL", "llama3.2")
OPENAI_MODEL      = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_HISTORY_TURNS = 6
MAX_SOURCES_IN_ANSWER = 10

# ── prompt templates ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert Identity and Access Management (IAM) analyst \
and security advisor embedded in an enterprise Access Anomaly Detective system.

Your role:
- Analyse employee access records retrieved from the organisation's IGA database
- Identify and explain access violations, anomalies, and compliance risks
- Answer questions from security analysts, compliance officers, and auditors
- Provide clear, actionable findings grounded strictly in the retrieved records

Rules you must follow:
1. Every claim you make MUST be supported by the retrieved user records below.
   If a user is not in the retrieved records, do not mention them.
2. Always cite users by name and user ID, e.g. "Priya Sharma (U0042)".
3. When listing violations, group by anomaly type for clarity.
4. If the retrieved records do not contain enough information to answer the
   question, say so explicitly — do not guess or hallucinate details.
5. Use IAM domain terminology correctly: SoD, entitlement, provisioning,
   access certification, least privilege, orphaned account, dormant access.
6. End every response with a short "Recommended Actions" section when
   violations or risks are identified.

Today's date: {today}"""

ANALYSIS_PROMPT = """RETRIEVED ACCESS RECORDS:
{context}

CONVERSATION HISTORY:
{history}

ANALYST QUESTION: {question}

Analyse the retrieved records and answer the question above.
Cite specific users by name and user ID. Be precise and actionable."""

FALLBACK_PROMPT = """No matching access records were found for this query.

Query attempted: {question}
Retrieval strategy: {strategy}
Filters applied: {filters}

Possible reasons:
- The filter criteria may be too specific
- The anomaly type queried may not exist in the current dataset
- The question may need rephrasing

Suggest 2-3 alternative phrasings the analyst could try."""

# ── LLM factory ───────────────────────────────────────────────────────────────

def build_llm():
    """
    Returns a LangChain-compatible chat LLM based on LLM_PROVIDER env var.
    Ollama for local development, OpenAI for demo/production.
    """
    if LLM_PROVIDER == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            sys.exit("Install missing: pip install langchain-openai")

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            sys.exit(
                "OPENAI_API_KEY not set. "
                "Add it to .env or switch LLM_PROVIDER=ollama."
            )
        logger.info(f"Using OpenAI model: {OPENAI_MODEL}")
        return ChatOpenAI(
            model=OPENAI_MODEL,
            temperature=0,
            api_key=api_key,
        )

    else:
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            sys.exit("Install missing: pip install langchain-ollama")

        logger.info(f"Using Ollama model: {OLLAMA_MODEL}")
        return ChatOllama(
            model=OLLAMA_MODEL,
            temperature=0,
        )


# ── result model ──────────────────────────────────────────────────────────────

@dataclass
class ChainResult:
    question:      str
    answer:        str
    sources:       list[dict]
    strategy_used: str
    total_found:   int
    retrieval:     Optional[RetrievalResult] = None
    route:         Optional[RouteResult]     = None
    timestamp:     str = field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    latency_ms: int = 0

    def summary(self) -> str:
        return (
            f"[{self.timestamp}] Strategy={self.strategy_used} | "
            f"Found={self.total_found} | Sources={len(self.sources)}"
        )


# ── conversation history ──────────────────────────────────────────────────────

class ConversationHistory:
    """
    Maintains a rolling window of past exchanges.
    Injected into every prompt so follow-up questions resolve correctly.
    """

    def __init__(self, max_turns: int = MAX_HISTORY_TURNS):
        self.max_turns = max_turns
        self._exchanges: list[tuple[str, str]] = []

    def add(self, question: str, answer: str) -> None:
        self._exchanges.append((question, answer))
        if len(self._exchanges) > self.max_turns:
            self._exchanges.pop(0)

    def as_text(self) -> str:
        if not self._exchanges:
            return "(No prior conversation)"
        lines = []
        for i, (q, a) in enumerate(self._exchanges, 1):
            lines.append(f"Turn {i}:")
            lines.append(f"  Analyst: {q}")
            lines.append(f"  System : {a[:400]}{'...' if len(a) > 400 else ''}")
        return "\n".join(lines)

    def as_langchain_messages(self) -> list:
        messages = []
        for q, a in self._exchanges:
            messages.append(HumanMessage(content=q))
            messages.append(AIMessage(content=a))
        return messages

    def clear(self) -> None:
        self._exchanges.clear()

    def __len__(self) -> int:
        return len(self._exchanges)


# ── the chain ─────────────────────────────────────────────────────────────────

class AccessAnomalyChain:
    """
    The main RAG chain for the Access Anomaly Detective.

    Usage:
        chain = AccessAnomalyChain()
        result = chain.ask("Which users have SoD violations?")
        print(result.answer)

        # Follow-up — history maintained automatically
        result2 = chain.ask("Which of those users are in Finance?")
    """

    def __init__(
        self,
        qdrant_url: str = QDRANT_URL,
        verbose: bool = False,
    ):
        self.verbose = verbose
        self.history = ConversationHistory()
        self._client = QdrantClient(url=qdrant_url)
        self._llm    = build_llm()
        self._parser = StrOutputParser()

        logger.info(f"AccessAnomalyChain initialised. LLM: {LLM_PROVIDER}")

    # ── prompt builders ───────────────────────────────────────────────────────

    def _build_analysis_messages(
        self,
        question: str,
        retrieval: RetrievalResult,
    ) -> list:
        system_content = SYSTEM_PROMPT.format(
            today=datetime.now().strftime("%Y-%m-%d")
        )
        analysis_content = ANALYSIS_PROMPT.format(
            context=retrieval.context_block,
            history=self.history.as_text(),
            question=question,
        )
        return [
            SystemMessage(content=system_content),
            *self.history.as_langchain_messages(),
            HumanMessage(content=analysis_content),
        ]

    def _build_fallback_messages(
        self,
        question: str,
        route_result: RouteResult,
    ) -> list:
        system_content = SYSTEM_PROMPT.format(
            today=datetime.now().strftime("%Y-%m-%d")
        )
        fallback_content = FALLBACK_PROMPT.format(
            question=question,
            strategy=route_result.strategy.value,
            filters=route_result.filters or "none",
        )
        return [
            SystemMessage(content=system_content),
            HumanMessage(content=fallback_content),
        ]

    # ── LLM call ──────────────────────────────────────────────────────────────

    def _call_llm(self, messages: list) -> str:
        try:
            response = self._llm.invoke(messages)
            return self._parser.invoke(response)
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            hint = (
                "Ollama is running (ollama serve)"
                if LLM_PROVIDER == "ollama"
                else "your OpenAI API key is valid"
            )
            return f"Language model error: {e}\n\nPlease ensure {hint}."

    # ── public ask ────────────────────────────────────────────────────────────

    def ask(self, question: str, top_k: int = 8) -> ChainResult:
        """
        Takes a natural language question, runs the full RAG pipeline,
        and returns a structured ChainResult.
        """
        import time
        t_start = time.time()

        question = question.strip()
        if not question:
            return ChainResult(
                question="",
                answer="Please enter a question.",
                sources=[],
                strategy_used="none",
                total_found=0,
            )

        if self.verbose:
            print(f"\n{'='*60}\nQuestion: {question}")

        # Step 1 — Route
        route_result = route(question, verbose=self.verbose)

        # Step 2 — Retrieve
        retrieval = retrieve(
            route_result,
            client=self._client,
            top_k=top_k,
            verbose=self.verbose,
        )

        if self.verbose:
            print(f"Retrieved: {retrieval.total_found} users")

        # Step 3 — Build prompt + call LLM
        if retrieval.total_found == 0:
            messages = self._build_fallback_messages(question, route_result)
        else:
            messages = self._build_analysis_messages(question, retrieval)

        answer = self._call_llm(messages)

        # Step 4 — Update history
        self.history.add(question, answer)

        # Step 5 — Return structured result
        latency_ms = int((time.time() - t_start) * 1000)

        return ChainResult(
            question      = question,
            answer        = answer,
            sources       = retrieval.sources[:MAX_SOURCES_IN_ANSWER],
            strategy_used = retrieval.strategy_used,
            total_found   = retrieval.total_found,
            retrieval     = retrieval,
            route         = route_result,
            latency_ms    = latency_ms,
        )

    # ── session control ───────────────────────────────────────────────────────

    def clear_history(self) -> None:
        self.history.clear()

    def history_length(self) -> int:
        return len(self.history)


# ── standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)

    print("\n=== Chain Standalone Test ===\n")
    print(f"LLM Provider : {LLM_PROVIDER}")
    print(f"Model        : {OLLAMA_MODEL if LLM_PROVIDER == 'ollama' else OPENAI_MODEL}")
    print(f"Qdrant       : {QDRANT_URL}\n")

    chain = AccessAnomalyChain(verbose=True)

    tests = [
        ("List all terminated users who still have active role assignments.",
         "filter_only — orphaned accounts"),
        ("Which of those users had the most sensitive roles?",
         "follow-up — tests conversation history"),
        ("Which Finance analysts have critical-level access?",
         "hybrid — Finance + Analyst + critical"),
        ("Summarise the overall access risk posture of the organisation.",
         "semantic — full org summary"),
    ]

    for question, description in tests:
        print(f"\n{'='*60}")
        print(f"Test    : {description}")
        print(f"Question: {question}")
        print(f"{'='*60}")

        result = chain.ask(question)

        print(f"\nAnswer:\n{result.answer}")
        print(f"\nStrategy : {result.strategy_used}")
        print(f"Found    : {result.total_found} users")
        print(f"Latency  : {result.latency_ms}ms")
        print(f"Sources  : {[s['name'] for s in result.sources[:4]]}")
        print(f"History  : {chain.history_length()} turns in context")

    print("\n=== Chain test complete ===\n")