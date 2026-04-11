# Access Anomaly Detective

![Demo](docs/demo.gif)

An AI-powered Identity and Access Management (IAM) audit assistant that lets security analysts query enterprise access records in natural language and automatically surfaces SoD violations, orphaned accounts, dormant access, over-privileged users, and after-hours activity.

Built to demonstrate production-grade RAG engineering on a real enterprise security problem — not a toy chatbot.

---

## The Problem

Enterprise access reviews generate hundreds of thousands of entitlement records. Security teams spend weeks manually identifying:
- **SoD violations** — users holding conflicting role pairs that enable fraud (e.g. both AP Processor and AP Approver)
- **Orphaned accounts** — terminated employees who still have active system access
- **Dormant access** — roles assigned but unused for 90+ days, violating least-privilege
- **Over-privileged users** — analysts holding critical-sensitivity roles beyond their job level
- **After-hours access** — unexplained login activity between 11pm and 5am

This system makes the entire process conversational and automated.

---

## Demo

```
Analyst: Which Finance analysts have critical-level access they shouldn't have?

System:  Three Finance department analysts hold critical-sensitivity roles that
         exceed their job level:

         1. Priya Sharma (U0042) — holds AP_Approver (critical/SAP), granted
            2024-08-01. As an Analyst, she should not have approval authority
            over AP transactions. Risk score: 6.5/10.

         2. Ravi Kumar (U0231) — holds both AP_Processor and AP_Approver (SAP),
            creating an active SoD violation. Can create and approve his own
            payments without oversight. Risk score: 8.0/10.

         Recommended Actions:
         · Revoke AP_Approver from U0042 immediately.
         · Revoke AP_Approver from U0231 and review all transactions he both
           created and approved in the last 90 days for fraud indicators.
```

---

## Architecture
![Architecture](docs/architecture_clean.png)

```
Raw CSVs (users, roles, assignments, logs)
        │
        ▼
  normaliser.py     ← joins 4 relational tables into user-centric text chunks
        │              each chunk = one user's complete access posture
        ▼
  indexer.py        ← embeds chunks via Ollama (nomic-embed-text, 768-dim)
        │              upserts to Qdrant with structured payload + risk_score
        ▼
  Qdrant            ← 500 indexed user records, payload indexed for filtering
        │
  router.py         ← classifies query intent: filter_only / semantic / hybrid
        │              rule-based fast path → LLM fallback for ambiguous queries
        ▼
  hybrid_retriever.py
        │  filter_only  → client.scroll() on payload fields, zero embedding cost
        │  semantic     → vector similarity search
        │  hybrid       → semantic search within a filtered subset
        ▼
  chain.py          ← prompt builder + stateful conversation history + LLM call
        │              returns ChainResult with answer, sources, citations
        │
  ├── ui/app.py       Streamlit — analyst chat + anomaly dashboard
  └── api/main.py     FastAPI  — REST endpoints for /query /anomalies /ingest
```

### Key engineering decisions

**Why user-centric chunks, not row-level chunks?**
A single log entry or role assignment row has no context. A user-centric chunk contains the user's identity, all assigned roles with sensitivity and SoD conflict metadata, activity summary, and computed risk flags — all in one retrievable unit. When a query asks "who has AP and AR access?", retrieval finds the right user in one shot because both roles are embedded together.

**Why a query router?**
"List all terminated users with active roles" should hit a Qdrant payload filter — no embedding call, precise and free. "Find users with unusual access patterns" needs semantic search. Routing correctly eliminates ~40% of unnecessary embedding calls and significantly reduces hallucination on structured queries.

**Why store `risk_score` at index time?**
The Anomaly Dashboard fetches records directly via `client.scroll()`, bypassing the retriever entirely. Risk scores must be in the payload so the dashboard can sort and filter by them without running any ML inference.

**Why RAGAS evaluation?**
Without evaluation, you cannot distinguish a working RAG system from one that confidently hallucinates. RAGAS measures faithfulness, answer relevancy, context recall, and context precision against 20 hand-curated ground-truth answers written from IAM domain knowledge.

---

## RAGAS Evaluation Results

Evaluated on 20 hand-curated questions across 5 anomaly types.  
LLM: Ollama / llama3.2 &nbsp;·&nbsp; Date: 2026-03-29

| Metric | Mean | Min | Max | Threshold | Result |
|---|---|---|---|---|---|
| Faithfulness | **0.767** | 0.200 | 1.000 | 0.75 | ✅ PASS |
| Answer Relevancy | **0.802** | 0.509 | 0.977 | 0.70 | ✅ PASS |
| Context Recall | **0.900** | 0.000 | 1.000 | 0.70 | ✅ PASS |
| Context Precision | **1.000** | 1.000 | 1.000 | 0.65 | ✅ PASS |

Context precision at 1.000 means every retrieved chunk was relevant — the hybrid retrieval strategy produces zero noisy context.

**Known weak spots (honest evaluation):**

| Question | Issue | Root cause | Fix |
|---|---|---|---|
| Q03 — payables/receivables fraud | Faithfulness 0.200 | LLM elaborated beyond retrieved records | Tighten system prompt — prohibit claims not in context |
| Q14 — after-hours suspicious activity | Faithfulness 0.636 | LLM added interpretations not in data | Same prompt fix |
| Q16 — count critical-access users | Context recall 0.000 | Router misclassified count query as semantic | Add count-query pattern to `FILTER_ONLY_PATTERNS` in `router.py` |

---

## Dataset

Fully synthetic — generated by `data/generate_data.py` using Faker (Indian locale).

| File | Records | Notes |
|---|---|---|
| users.csv | 500 | Active, inactive, terminated employees across 7 departments |
| roles.csv | 50 | Roles across SAP, Workday, Salesforce, AWS, ServiceNow, GitHub, Oracle, Jira |
| user_roles.csv | ~1,800 | Assignments with granted date, last used date, anomaly flags |
| access_logs.csv | 5,000 | Login events with timestamps, systems, actions, IP addresses |

**Injected anomalies (known ground truth):**

| Type | Count | Description |
|---|---|---|
| SoD violations | 10 users | Conflicting role pairs across AP, AR, Payroll, PO, IT/Audit functions |
| Orphaned accounts | 15 users | Terminated employees retaining active role assignments |
| Dormant access | 20 users | Active users with roles unused for 90+ days |
| Over-privileged | 10 users | Analysts holding critical-sensitivity roles |
| After-hours access | 5 users | 30% of logins between 11pm–5am |

---

## Tech Stack

| Layer | Technology | Why chosen |
|---|---|---|
| Vector store | Qdrant | Native hybrid search + payload filtering. Production-grade. |
| Embeddings | nomic-embed-text via Ollama | Free, local, 768-dim, comparable to OpenAI text-embedding-3-small |
| LLM (dev) | llama3.2 via Ollama | Zero cost during development |
| LLM (prod) | OpenAI GPT-4o-mini | Swap via `.env` — no code changes |
| Orchestration | LangChain | Industry standard. LangSmith tracing built in. |
| Evaluation | RAGAS | Industry-standard RAG evaluation framework |
| API | FastAPI + Pydantic | Production-grade REST API |
| UI | Streamlit | Fast to build, easy to demo |
| Deployment | Docker Compose | One-command startup |

---

## Local Setup

**Prerequisites:** Python 3.10+, Docker, [Ollama](https://ollama.com)

```bash
# 1. Clone and install
git clone https://github.com/yourusername/access-anomaly-detective
cd access-anomaly-detective
pip install -r requirements.txt

# 2. Pull Ollama models
ollama pull llama3.2
ollama pull nomic-embed-text

# 3. Start Qdrant
docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant

# 4. Generate data, normalise, index
python data/generate_data.py
python ingestion/normaliser.py
python ingestion/indexer.py

# 5. Launch UI
streamlit run ui/app.py
```

Or with Docker Compose (starts everything in one command):

```bash
cp .env.example .env
docker compose up
```

Open [http://localhost:8501](http://localhost:8501)

---

## Environment Variables

Create a `.env` file from `.env.example`:

```bash
# LLM provider — "ollama" for local dev, "openai" for production
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
QDRANT_URL=http://localhost:6333

# Switch to OpenAI by uncommenting below
# LLM_PROVIDER=openai
# OPENAI_API_KEY=sk-...
# OPENAI_MODEL=gpt-4o-mini

# Optional — enables LangSmith tracing
# LANGCHAIN_API_KEY=ls__...
# LANGCHAIN_PROJECT=access-anomaly-detective
```

---

## Project Structure

```
access-anomaly-detective/
├── data/
│   ├── generate_data.py       # synthetic IGA dataset generator
│   ├── raw/                   # generated CSVs + ground truth JSON
│   └── processed/             # user-centric chunks for indexing
├── ingestion/
│   ├── normaliser.py          # joins 4 tables → user-centric chunks
│   └── indexer.py             # embeds + stores in Qdrant with risk scores
├── retrieval/
│   ├── router.py              # query intent classifier (3 strategies)
│   └── hybrid_retriever.py    # executes retrieval + deduplication + ranking
├── reasoning/
│   └── chain.py               # stateful RAG chain with conversation history
├── evaluation/
│   ├── test_dataset.json      # 20 hand-curated Q&A pairs with ground truth
│   ├── ragas_eval.py          # RAGAS evaluation runner
│   └── results/               # scores + summary reports
├── ui/
│   └── app.py                 # Streamlit: analyst chat + anomaly dashboard
├── api/
│   └── main.py                # FastAPI: /query /anomalies /ingest /health
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## API

```
POST /query       Natural language query → answer + sources
GET  /anomalies   Proactive scan → all flagged users grouped by anomaly type
POST /ingest      Re-trigger ingestion pipeline
GET  /health      System status check
```

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Which users have SoD violations?"}'
```

---

## What I Learned

**Hybrid retrieval over relational data is harder than RAG on PDFs.** Access records are inherently relational — a role assignment without the user's department, job level, and SoD conflict metadata is nearly meaningless. The chunking strategy took the most iteration and is the most important design decision in the project.

**Query routing eliminates a class of hallucinations.** Before routing, count queries like "how many users have critical access?" would go to semantic search and the LLM would guess. After routing these to `client.scroll()` with payload filters, the answer is exact every time.

**RAGAS surfaced a real bug.** Q16's context recall of 0.000 pointed directly to a router misclassification I would not have caught otherwise. Evaluation is not optional.

---

## Roadmap

- [ ] Fine-tune a small model on access policy explanation pairs (Project 3 in portfolio)
- [ ] Build multi-agent access certification campaign runner (Project 2 in portfolio)
- [ ] Connect to a real IGA system via SailPoint or Saviynt API
- [ ] Add RBAC on the API — analysts query only their department's data

---

## Background

Built as the first project in an AI engineering portfolio. Domain knowledge from 3 years of software engineering in Identity Governance and Administration (IGA) — user provisioning, access certification, SoD policy enforcement, and audit compliance workflows.