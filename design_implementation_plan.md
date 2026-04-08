# Access Anomaly Detective - Design and Implementation Plan

Tech stack: Python + LangChain + Qdrant + Ollama (dev) / OpenAI (demo) + RAGAS + FastAPI + Streamlit + Docker + LangSmith

## System architecture — how data flows

### Ingestion pipeline (run once / on schedule)

CSV / JSON logs → Data normaliser → Chunker + metadata tagger → Embeddings (nomic-embed) → Qdrant vector store

### Query pipeline (every user question)

User question → Query router → Hybrid retriever → Context builder → LLM (Ollama / OpenAI) → Answer + citations

Note: The query router is the key engineering piece — it decides whether the question needs vector search, structured SQL-style filtering, or both. "Who has admin access?" needs a filter. "Is this access pattern unusual?" needs semantic search. Most RAG tutorials skip this entirely.

# Project folder structure
access-anomaly-detective/ 
├── data/ 
│ ├── raw/ # synthetic CSVs you generate 
│ ├── processed/ # normalised JSON chunks 
│ └── generate_data.py # synthetic data generator 
├── ingestion/ 
│ ├── normaliser.py # cleans + structures raw data 
│ ├── chunker.py # splits into indexable chunks 
│ └── indexer.py # embeds + stores in Qdrant 
├── retrieval/ 
│ ├── router.py # decides vector vs filter vs hybrid 
│ ├── hybrid_retriever.py # combines semantic + keyword 
│ └── context_builder.py # assembles context window 
├── reasoning/ 
│ ├── prompts.py # all prompt templates 
│ ├── chain.py # LangChain RAG chain 
│ └── anomaly_detector.py # SoD + orphan account logic 
├── evaluation/ 
│ ├── test_dataset.json # 20 Q&A pairs with ground truth 
│ └── ragas_eval.py # faithfulness + relevancy scores 
├── api/ 
│ ├── main.py # FastAPI app 
│ ├── routes.py # /query, /ingest, /anomalies 
│ └── schemas.py # Pydantic models 
├── ui/ 
│ └── app.py # Streamlit frontend 
├── docker-compose.yml # Qdrant + API + UI 
├── requirements.txt 
├── .env.example 
└── README.md

# Synthetic data — what to generate and why
1. users.csv
user_id — U001..U500
name — faker name
department — Finance, IT, HR, Sales, Ops
job_title — Manager, Analyst, Engineer
status — active / inactive / terminated
manager_id — reference to another user
hire_date / termination_date

2. roles.csv
role_id — R001..R50
role_name — AP_Processor, AR_Manager, etc.
sensitivity — low / medium / high / critical
system — SAP, Salesforce, Workday, etc.
sod_conflicts — list of conflicting role IDs
description — plain English role purpose

3. user_roles.csv
assignment_id
user_id — FK to users
role_id — FK to roles
granted_date
granted_by — manager user_id
last_used_date — null = never used
expiry_date — null = no expiry

4. access_logs.csv
log_id
user_id
resource — system + object accessed
action — read / write / delete / approve
timestamp
ip_address
status — success / denied / error

Note: Intentionally inject anomalies into your synthetic data: 10 users with SoD-conflicting role pairs, 15 terminated users who still have active roles, 20 users with roles unused for 90+ days, 5 users accessing systems outside business hours. These become your ground truth for evaluation.


## 4-step implementation plan

### Step 1: Data + ingestion pipeline

Write generate_data.py — 500 users, 50 roles, 2000 log entries using Faker
Inject the 5 anomaly types deliberately
Write normaliser.py — merge tables, resolve FKs, build rich text chunks
Write chunker.py — each chunk = one user's full access summary
Set up Qdrant in Docker, write indexer.py
Use nomic-embed-text via Ollama for embeddings (free, good quality)
Verify: run a raw similarity search and inspect results

### Step 2: Retrieval + query routing

Write router.py — classify query intent using an LLM call
3 intents: filter (structured), semantic (vector), hybrid (both)
Write hybrid_retriever.py — Qdrant supports sparse+dense hybrid natively
Write context_builder.py — format retrieved chunks into prompt context
Write chain.py — LangChain RAG chain with citation tracking
Set up LangSmith tracing — every query traced from day 1
Test all 5 anomaly query types manually

### Step 3: API + evaluation

Build FastAPI with 3 endpoints: /query, /anomalies, /ingest
Write anomaly_detector.py — proactive scan, not just Q&A
Build test_dataset.json — 20 questions with ground truth answers
Run RAGAS evaluation: faithfulness, answer relevancy, context recall
Iterate on prompts until RAGAS scores are above 0.75
Add Pydantic schemas + error handling to API

### Step 4: UI + deployment + README

Build Streamlit UI — chat interface + anomaly dashboard tab
Show source citations in the UI alongside answers
Wire up Docker Compose: Qdrant + FastAPI + Streamlit
Deploy to Render.com or HuggingFace Spaces (both free)
Write the README (architecture diagram + demo GIF + RAGAS scores)
Record a 2-minute Loom walkthrough


Note: 
* The chunking strategy is the most important design decision in this entire project. Most people who learn RAG chunk by fixed token count — 512 tokens, slide a window. That works for PDFs. It breaks completely for relational access data because a log entry without context means nothing. Your chunks should be user-centric: one chunk per user, containing their name, department, all assigned roles, last login date, and a summary of recent activity. When someone asks "who has AP and AR access?", the retriever finds the right user chunks immediately because the roles are embedded together with the user identity.
* The query router is the second most important piece. Start simple — just an LLM call that classifies the intent into three categories. You don't need anything fancy. As you test more queries, you'll naturally refine it.
* Don't jump into the LLM at first. Just build the data generator, the normaliser, and verify that Qdrant is storing and retrieving chunks correctly. Get the ingestion pipeline solid before adding any AI on top. This is how real engineers build — bottom up, each layer verified before the next is added.