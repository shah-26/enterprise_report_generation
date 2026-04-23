# Enterprise RAG Report Generation System

> A production-grade, modular pipeline for generating structured reports from enterprise documents — with full citations, zero hallucination, and no OpenAI dependency.

---

## Table of Contents

1. [What This System Does](#what-this-system-does)
2. [Architecture Overview](#architecture-overview)
3. [Design Decisions](#design-decisions)
   - [Why Hybrid Retrieval?](#1-why-hybrid-retrieval)
   - [Why Section-Aware Chunking?](#2-why-section-aware-chunking)
   - [Why Per-Question Answering?](#3-why-per-question-answering)
   - [Why Free Models?](#4-why-free-models)
   - [Why RRF Over Score Averaging?](#5-why-rrf-over-score-averaging)
   - [Why a Cross-Encoder Reranker?](#6-why-a-cross-encoder-reranker)
   - [Why Jinja2 for Templates?](#7-why-jinja2-for-templates)
   - [Why StrictUndefined in Jinja2?](#8-why-strictundefined-in-jinja2)
   - [Why Celery + Redis?](#9-why-celery--redis)
   - [Why FAISS for MVP, Qdrant for Production?](#10-why-faiss-for-mvp-qdrant-for-production)
4. [Tech Stack](#tech-stack)
5. [Folder Structure](#folder-structure)
6. [Data Flow — Step by Step](#data-flow--step-by-step)
7. [Prompt Design Rationale](#prompt-design-rationale)
8. [Citation Strategy](#citation-strategy)
9. [Hallucination Prevention](#hallucination-prevention)
10. [Scalability Notes](#scalability-notes)
11. [Phase 1 vs Phase 2](#phase-1-mvp-vs-phase-2-production)
12. [Common Pitfalls](#common-pitfalls)
13. [Environment Setup](#environment-setup)

---

## What This System Does

This system takes:

- **Source documents** (PDF, DOCX, TXT, databases, REST APIs)
- **A report template** with named placeholders
- **A questionnaire** (list of questions or a structured form like an FDA submission checklist)

And produces:

- A **fully filled report** (DOCX / PDF) with every section answered
- A **citation manifest** (source document + page number + section heading per claim)
- A **confidence gap report** flagging questions where the source documents had insufficient information

The key constraint: **every answer must come exclusively from the provided documents**. No general knowledge. No inference. No hallucination.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                          INPUT SOURCES                              │
│                                                                     │
│   PDF / DOCX     TXT / CSV     Databases     APIs     Questionnaire │
│       │              │             │           │           │        │
└───────┴──────────────┴─────────────┴───────────┴───────────┴────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│               LAYER 1 — DOCUMENT INGESTION & PARSING                │
│                                                                     │
│  ┌──────────────┐  ┌───────────────┐  ┌────────────┐  ┌─────────┐  │
│  │ Layout parser│  │Table extractor│  │DB/API conn.│  │Normalise│  │
│  │  unstructured│  │camelot/pandas │  │SQLAlchemy  │  │→ JSON   │  │
│  └──────────────┘  └───────────────┘  └────────────┘  └─────────┘  │
│                                                                     │
│  Output: ParsedElement[] { text, type, doc_id, page, section }      │
└─────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│               LAYER 2 — SECTION-AWARE CHUNKING                      │
│                                                                     │
│  ┌────────────────┐  ┌────────────────┐  ┌──────────┐  ┌────────┐  │
│  │Heading splitter│  │Overlap stitcher│  │Table→text│  │Metadata│  │
│  │H1 → H2 → H3   │  │128-token buffer│  │Markdown  │  │tagger  │  │
│  └────────────────┘  └────────────────┘  └──────────┘  └────────┘  │
│                                                                     │
│  Output: Chunk[] { chunk_id, text, doc_id, section, page_start,    │
│                    page_end, tokens }                               │
└─────────────────────────────────────────────────────────────────────┘
                          │                    │
              ┌───────────┘                    └───────────┐
              ▼                                            ▼
┌──────────────────────────────┐      ┌─────────────────────────────┐
│  LAYER 3a — DENSE INDEX      │      │  LAYER 3b — SPARSE INDEX    │
│                              │      │                             │
│  BGE embeddings (384 dims)   │      │  BM25Okapi (rank_bm25)      │
│  FAISS IndexFlatIP           │      │  Inverted token index       │
│  Cosine similarity via       │      │  Exact + fuzzy keyword      │
│  inner product after L2 norm │      │  match                      │
└──────────────────────────────┘      └─────────────────────────────┘
              │                                            │
              └───────────────────┬────────────────────────┘
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│               LAYER 4 — HYBRID RETRIEVAL PIPELINE                   │
│                                                                     │
│  Question ──► Query Rewriter (LLM) ──► 3–4 sub-queries             │
│                                              │                      │
│                        ┌─────────────────────┤                      │
│                         │                   │                      │
│                    Dense search         BM25 search                │
│                    (top-20 each)        (top-20 each)              │
│                         │                   │                      │
│                        └──────────┬──────────┘                      │
│                                   │                                 │
│                     Reciprocal Rank Fusion (RRF)                    │
│                     score = Σ 1 / (60 + rank)                      │
│                                   │                                 │
│                     Cross-encoder Reranker                          │
│                     ms-marco-MiniLM-L-6-v2                         │
│                     (top-25 in → top-5 out)                        │
└─────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│               LAYER 5 — PER-QUESTION ANSWER GENERATION              │
│                                                                     │
│  For each question (in parallel, batched):                          │
│                                                                     │
│  ┌─────────────┐   ┌────────────────┐   ┌────────────┐  ┌───────┐  │
│  │Grounded QA  │   │Citation        │   │Confidence  │  │Redis  │  │
│  │chain (LLM)  │   │extractor       │   │scorer      │  │cache  │  │
│  │context-only │   │source+page+sec │   │flag gaps   │  │       │  │
│  └─────────────┘   └────────────────┘   └────────────┘  └───────┘  │
│                                                                     │
│  Output: QuestionAnswer[] { answer, citations[], confidence,        │
│                             not_found }                             │
└─────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│               LAYER 6 — REPORT GENERATION ENGINE                    │
│                                                                     │
│  ┌──────────────────┐  ┌──────────────┐  ┌───────────┐  ┌───────┐  │
│  │Template filler   │  │DOCX renderer │  │PDF render │  │Audit  │  │
│  │Jinja2 strict mode│  │python-docx   │  │WeasyPrint │  │log DB │  │
│  └──────────────────┘  └──────────────┘  └───────────┘  └───────┘  │
└─────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│                            OUTPUT                                   │
│                                                                     │
│   Filled DOCX/PDF    Citation manifest    Confidence gap report     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Design Decisions

### 1. Why Hybrid Retrieval?

Semantic search (dense vectors) and keyword search (BM25) have orthogonal failure modes:

| Scenario                      | Dense (semantic)     | Sparse (BM25)                   |
| ----------------------------- | -------------------- | ------------------------------- |
| "What is the efficacy rate?"  | ✅ finds paraphrases | ❌ misses if worded differently |
| "Section 21 CFR 820.30"       | ❌ poor on codes/IDs | ✅ exact token match            |
| Synonyms / jargon variation   | ✅ excellent         | ❌ brittle                      |
| Rare proper nouns, drug names | ❌ often misses      | ✅ exact match                  |

By running both in parallel and fusing results, the pipeline gets the best of both worlds. On enterprise documents (which are full of regulatory codes, product IDs, and section references), hybrid retrieval consistently outperforms either approach alone by 15–25% on recall@5.

---

### 2. Why Section-Aware Chunking?

Naive chunking — splitting every N tokens — is the most common mistake in RAG systems built on enterprise documents. It produces chunks that:

- Start mid-sentence inside a regulatory clause
- Contain text from two completely unrelated sections
- Orphan table rows from their header row
- Lose all context about which part of the document the text came from

**Section-aware chunking** treats each heading-delimited section as the atomic unit. A chunk never spans a heading boundary. This means:

- Every chunk knows exactly which section it belongs to
- Table rows are always grouped with their header
- The section name becomes part of the citation automatically
- Retrieval is more precise because chunks are semantically coherent

The 128-token overlap buffer at section transitions prevents answers from being split across two chunks when a key sentence happens to fall at a section boundary.

---

### 3. Why Per-Question Answering?

The tempting approach is to feed the entire questionnaire + all retrieved context to the LLM at once and ask it to fill the whole report in one shot. This is a trap:

- **Context window overflow**: enterprise questionnaires can have 50–200 questions; a full-report prompt would be 50k–200k tokens
- **Attribution collapse**: the LLM loses track of which retrieved passage supports which answer
- **Error propagation**: one hallucinated answer early in the report biases all subsequent answers
- **No granular confidence**: you can't know which specific question the model was uncertain about

Per-question answering means each question gets exactly its own retrieval pass (fresh top-5 chunks), its own LLM call, and its own citation list. The report is then assembled deterministically from these structured answers. The LLM is never asked to "write a report" — it is only ever asked to answer one bounded question with specific supporting passages.

---

### 4. Why Free Models?

**Embeddings — `BAAI/bge-small-en-v1.5` (local):**

- Outperforms OpenAI's `text-embedding-ada-002` on the BEIR benchmark suite
- 384-dimensional vectors: FAISS index is 4× smaller than with OpenAI's 1536-dim vectors
- Runs on CPU at ~500 sentences/sec — fast enough for enterprise doc ingestion
- Zero ongoing cost, zero data leaving your network

**LLM — Groq API (free tier) with Llama 3.1 70B:**

- Groq's hardware (LPUs) delivers ~500 tokens/second — faster than OpenAI GPT-4o
- Llama 3.1 70B follows instructions reliably, handles the strict "INSUFFICIENT_CONTEXT" contract
- Free tier is generous for internal enterprise use
- Swap to Ollama (fully local) for air-gapped / sensitive data environments

**Reranker — `cross-encoder/ms-marco-MiniLM-L-6-v2` (local):**

- Was always local and free — no change from the OpenAI version
- Trained specifically on passage retrieval, not general NLI
- Runs on CPU in ~50ms for 25 candidates

**The core principle:** the LLM is the most expensive and least reliable component. The system is designed so the LLM does the least possible work — retrieval, ranking, and citation extraction are all deterministic or model-based without the LLM. The LLM only writes prose.

---

### 5. Why RRF Over Score Averaging?

Raw score distributions from dense and sparse retrievers are incompatible:

- Dense scores: cosine similarity, range roughly [0.5, 1.0] for relevant results
- BM25 scores: tf-idf derived, range [0, 30+] depending on document length

Averaging them directly gives BM25 scores ~30× more influence, making the "hybrid" retrieval effectively just BM25 with noise.

**Reciprocal Rank Fusion** works on rank positions, not raw scores:

```
RRF_score(document) = Σ_query [ 1 / (k + rank_of_document_in_query_results) ]
```

The constant `k=60` dampens the advantage of being ranked #1 vs #5, making the fusion robust to retriever idiosyncrasies. This is a parameter-free, proven formula (Cormack et al., 2009) that works well across domains without tuning.

---

### 6. Why a Cross-Encoder Reranker?

Bi-encoder embeddings (used for the initial dense retrieval) encode the query and document **independently** — the model never sees both at the same time. This is fast but imprecise; the representations are compressed to 384 numbers each.

A cross-encoder sees the **concatenated** query + document and produces a single relevance score. Because it can attend across both texts simultaneously, it is far more accurate at judging relevance.

The tradeoff is speed: a cross-encoder cannot be used for retrieval over millions of chunks (it would be too slow). The architecture uses it only for **reranking** the top 25 candidates from RRF — typically taking under 100ms on CPU for 25 pairs. This two-stage approach (fast retrieval → precise reranking) is the standard pattern in production IR systems.

---

### 7. Why Jinja2 for Templates?

Report templates are structured documents with dozens of named placeholders. Jinja2 is the right tool because:

- It is a **logic-free template engine** by default — no risk of business logic leaking into templates
- It supports conditional blocks: `{% if answer.not_found %}[DATA UNAVAILABLE]{% endif %}`
- Templates are plain text files that non-engineers (regulatory writers, document owners) can edit
- It is completely deterministic — same inputs always produce identical output
- The `StrictUndefined` mode (see below) makes it safe in production

The alternative — using the LLM to "write" the report from scratch — would be non-deterministic, uncitable, and would drift from the template structure unpredictably.

---

### 8. Why StrictUndefined in Jinja2?

By default, Jinja2 silently renders missing variables as empty strings. In a regulatory or enterprise report, an empty field is a critical failure — a question that was not answered could be mistaken for a negative answer, or worse, submitted as-is.

With `StrictUndefined`:

```python
env = Environment(undefined=StrictUndefined)
```

Any template variable that has no corresponding answer raises an exception immediately. This forces the system to either provide an answer (even `INSUFFICIENT_CONTEXT`) or explicitly mark a field as unavailable — never silently skip it.

---

### 9. Why Celery + Redis?

Report generation over a large document corpus is not a request-response operation. A 50-question report against 20 PDFs can take 3–8 minutes:

- Document parsing: 30–90 seconds per large PDF (hi-res layout analysis)
- Embedding generation: 10–30 seconds for 10,000 chunks
- 50 QA calls × 1–3 seconds each = 1–2.5 minutes

A synchronous FastAPI endpoint would timeout. Celery offloads the entire pipeline to background workers:

1. API receives the request, creates a job record, returns `{ job_id }` immediately
2. Celery worker picks up the task, runs the full pipeline
3. Client polls `GET /jobs/{job_id}` for status and result URL

Redis serves double duty: Celery's message broker + result backend, and a cache for repeated embeddings and QA answers (the same question against the same chunk set should not re-invoke the LLM).

---

### 10. Why FAISS for MVP, Qdrant for Production?

**FAISS (MVP):**

- Zero infrastructure — it's a library, runs in-process
- Instant to set up, file-backed persistence
- No network hops, lowest possible latency for single-tenant use
- Limitation: no metadata filtering, no multi-tenancy, full index must fit in RAM

**Qdrant (Production):**

- Supports payload filtering: `filter by doc_id` so different users' documents don't pollute each other's search results
- Persistent storage with incremental updates (no rebuild on new document ingestion)
- Supports named collections (one per project / tenant)
- REST + gRPC API, runs as a Docker container
- Approximate nearest-neighbour (HNSW index) scales to 100M+ vectors

The migration path is trivial — both expose the same `add` / `search` interface behind the `DenseStore` abstraction class.

---

## Tech Stack

| Layer              | Library                   | Version   | Rationale                                   |
| ------------------ | ------------------------- | --------- | ------------------------------------------- |
| Web framework      | FastAPI                   | 0.111     | Async, Pydantic-native, OpenAPI docs free   |
| Task queue         | Celery + Redis            | 5.4       | Reliable async job pipeline                 |
| PDF parsing        | unstructured[pdf]         | 0.13      | Layout-aware, table detection, OCR fallback |
| DOCX parsing       | python-docx               | 1.1       | Direct paragraph/table/style access         |
| Embeddings         | sentence-transformers     | 3.1       | BGE models, local, free, high quality       |
| Dense vector store | faiss-cpu → qdrant-client | 1.8 / 1.9 | MVP → Production upgrade path               |
| Sparse retrieval   | rank_bm25                 | 0.2.2     | Simple, correct, no infrastructure needed   |
| Reranker           | sentence-transformers     | 3.1       | CrossEncoder class, ms-marco models         |
| LLM                | groq (Llama 3.1 70B)      | latest    | Free, fast, instruction-following           |
| LLM (local)        | ollama + httpx            | —         | Air-gapped / sensitive data environments    |
| Template engine    | Jinja2                    | 3.1       | Deterministic, StrictUndefined, plain text  |
| DOCX rendering     | python-docx               | 1.1       | Citation superscripts, heading styles       |
| PDF rendering      | WeasyPrint                | 62        | HTML→PDF, full CSS control                  |
| Database           | PostgreSQL + SQLAlchemy   | 2.0       | Audit logs, job state, metadata             |
| Tokeniser          | tiktoken                  | 0.7       | Exact token counts for chunking             |
| Config             | pydantic-settings         | 2.2       | 12-factor env-var config                    |

---

## Folder Structure

```
enterprise-report-gen/
├── app/
│   ├── main.py                     # FastAPI entrypoint, router registration
│   ├── api/
│   │   └── routes/
│   │       ├── ingest.py           # POST /ingest — upload & parse documents
│   │       ├── report.py           # POST /report/generate — kick off pipeline
│   │       └── jobs.py             # GET  /jobs/{job_id} — poll status
│   ├── core/
│   │   ├── config.py               # Pydantic Settings (env vars)
│   │   └── celery_app.py           # Celery + Redis configuration
│   ├── ingestion/
│   │   ├── parsers/
│   │   │   ├── pdf_parser.py       # unstructured hi_res + table detection
│   │   │   ├── docx_parser.py      # python-docx paragraph + table walk
│   │   │   ├── db_connector.py     # SQLAlchemy query → ParsedElement
│   │   │   └── api_connector.py    # httpx REST → ParsedElement
│   │   ├── normaliser.py           # All parsers → unified ParsedElement schema
│   │   └── table_serialiser.py     # Table element → markdown string
│   ├── chunking/
│   │   ├── section_chunker.py      # Heading-boundary aware splitting
│   │   └── overlap_stitcher.py     # Sentence-level buffer at boundaries
│   ├── indexing/
│   │   ├── embedder.py             # BGE model wrapper, batch encoding
│   │   ├── dense_store.py          # FAISS add / search / save / load
│   │   └── sparse_store.py         # BM25Okapi build / search
│   ├── retrieval/
│   │   ├── query_rewriter.py       # LLM → 3 sub-queries per question
│   │   ├── hybrid_searcher.py      # Orchestrates full retrieval pipeline
│   │   ├── rrf_fusion.py           # Reciprocal Rank Fusion implementation
│   │   └── reranker.py             # CrossEncoder ms-marco reranker
│   ├── generation/
│   │   ├── llm_client.py           # Groq / Ollama unified chat() function
│   │   ├── qa_chain.py             # Per-question grounded answering
│   │   ├── citation_builder.py     # Extract + format citation objects
│   │   └── confidence.py           # Sigmoid on reranker logits → 0–1 score
│   ├── reporting/
│   │   ├── template_filler.py      # Jinja2 StrictUndefined renderer
│   │   ├── docx_renderer.py        # Filled text → styled python-docx Document
│   │   └── pdf_renderer.py         # HTML intermediate → WeasyPrint PDF
│   └── models/
│       ├── schemas.py              # All Pydantic models (ParsedElement, Chunk, etc.)
│       └── db.py                   # SQLAlchemy ORM models (Job, Document, AuditLog)
├── templates/                      # Jinja2 report templates (.j2 files)
│   ├── fda_510k.j2
│   └── clinical_study_report.j2
├── tests/
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   └── test_qa_chain.py
├── docker-compose.yml              # Redis, PostgreSQL, Qdrant, app services
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Data Flow — Step by Step

```
1. User uploads PDF + questionnaire + selects template
          │
          ▼
2. Ingest API creates a Job record (status=QUEUED) in PostgreSQL
   Returns job_id to client immediately
          │
          ▼
3. Celery worker picks up the job
          │
          ▼
4. Parser runs on each document:
   - PDF  → unstructured (hi_res layout)
   - DOCX → python-docx paragraph walk
   - Each element tagged with { doc_id, page, section, type }
          │
          ▼
5. Tables serialised to markdown strings (atomic, never split)
          │
          ▼
6. SectionChunker groups elements by heading boundary,
   splits oversized sections at sentence boundaries,
   stitches 128-token overlap buffer at boundaries
          │
          ▼
7. Embedder encodes all chunks in batches of 64
   BGE-small: ~500 chunks/sec on CPU
          │
          ├──────────────────────────────┐
          ▼                              ▼
8a. DenseStore.add()            8b. SparseStore.build()
    FAISS IndexFlatIP                BM25Okapi
    L2-normalised vectors            Tokenised corpus
          │                              │
          └──────────────┬───────────────┘
                         ▼
9. For each question in questionnaire (parallelised with asyncio):

   a. QueryRewriter generates 3 sub-queries via LLM
   b. Each sub-query runs dense + sparse search (top-20 each)
   c. Results deduplicated by chunk_id
   d. RRF fusion merges dense + sparse ranked lists
   e. CrossEncoder reranks top-25 → top-5
   f. QAChain prompts LLM with top-5 chunks as context
   g. Answer parsed for [SOURCE_N] markers → citation objects
   h. Confidence scored from reranker logits
   i. Result cached in Redis (key = hash(question + doc_ids))
          │
          ▼
10. TemplateFiller renders Jinja2 template with all QuestionAnswer objects
    StrictUndefined raises exception if any placeholder is missing
          │
          ├──────────────────────────────┐
          ▼                              ▼
11a. DOCXRenderer produces           11b. PDFRenderer produces
     styled .docx with                    .pdf via WeasyPrint
     citation superscripts               HTML intermediate
          │                              │
          └──────────────┬───────────────┘
                         ▼
12. Job record updated (status=COMPLETE, output_url=...)
    Audit log written (doc_ids, question_count, timestamp, user_id)
          │
          ▼
13. Client polls GET /jobs/{job_id} → receives download URLs
```

---

## Prompt Design Rationale

### Query Rewriter

```
Given a question, generate EXACTLY 3 alternative search queries.
Rules:
- Each query must be independently useful (different angle or phrasing)
- Preserve domain-specific terms verbatim
- Do not add information not in the original question
- Output ONLY a JSON array of 3 strings
```

**Why:** A single question often uses terminology that differs from how the source document phrases the same concept. Three sub-queries cast a wider retrieval net without multiplying cost excessively. The `temperature=0` constraint makes the output deterministic and parseable.

---

### Grounded QA

```
STRICT RULES:
1. Answer ONLY using information in the CONTEXT PASSAGES below.
2. If context is insufficient: output INSUFFICIENT_CONTEXT: <reason>
3. Never infer, extrapolate, or use general knowledge.
4. Never fabricate numbers, dates, names, or regulatory references.
5. Cite every factual claim as [SOURCE_N].
```

**Why:** The `INSUFFICIENT_CONTEXT` sentinel is machine-parseable — `qa_chain.py` detects it and sets `not_found=True` on the `QuestionAnswer` object. This propagates to the template as `[DATA UNAVAILABLE]` rather than a hallucinated answer. The explicit prohibition on fabricating numbers is critical for regulatory documents where an invented efficacy rate or dosage value is a serious safety issue.

---

### Table-to-Text Conversion

```
Convert the markdown table to concise prose.
- Preserve all numeric values exactly
- Mention column headers as context
- Do not interpret or analyse
- Flag regulatory data with [REGULATORY DATA]
```

**Why:** Tables embedded verbatim in retrieval chunks confuse the QA LLM — it struggles to extract a specific cell value from a markdown table. Converting the table to prose at parse time gives the embedder and the QA model a better signal. The `[REGULATORY DATA]` flag helps downstream filtering.

---

## Citation Strategy

Citations are not generated by the LLM. They are extracted deterministically:

1. Each retrieved chunk is numbered `[SOURCE_1]` through `[SOURCE_5]` in the context block passed to the LLM
2. The QA prompt instructs the LLM to reference these numbers inline
3. After generation, `citation_builder.py` scans the output for `[SOURCE_N]` patterns using regex
4. For each cited index, it looks up the chunk's metadata directly: `{ doc_id, page_start, section, text[:200] }`
5. The LLM never "knows" a page number — it just marks which passages it used

This means citations are always accurate because they are looked up from the source chunk metadata, not generated by the model. If the LLM cites `[SOURCE_3]` and `SOURCE_3` is page 47 of `clinical_report_2024.pdf`, section `3.2 Adverse Events`, that information is retrieved from the chunk record, not from the model's output.

---

## Hallucination Prevention

The system uses a defence-in-depth approach — no single layer is solely responsible:

| Layer           | Mechanism                                                           | Catches                                                           |
| --------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------- |
| Retrieval       | Only top-5 relevant chunks in context                               | Model cannot use out-of-scope knowledge if it isn't in the prompt |
| Prompt          | Explicit "context only" instruction + INSUFFICIENT_CONTEXT fallback | Catches when context genuinely lacks the answer                   |
| Prompt          | `temperature=0` on all LLM calls                                    | Eliminates creative sampling; outputs are deterministic           |
| Prompt          | "Never fabricate numbers, dates, names" explicit prohibition        | Reduces hallucinated specifics                                    |
| Post-processing | Regex check for INSUFFICIENT_CONTEXT sentinel                       | Flags unanswerable questions before they reach the template       |
| Template        | `StrictUndefined` + explicit `not_found` conditional                | Prevents empty or missing answers from silently passing through   |
| Audit log       | Every generation logged with doc_ids + chunk_ids used               | Full reproducibility; auditors can replay any report              |

---

## Scalability Notes

**Ingestion throughput:**

- PDF parsing (hi_res) is CPU-bound: ~30–90s per large document
- Run multiple Celery workers (`--concurrency=4`) to parallelise ingestion jobs
- Consider a dedicated `ingestion` queue vs a `generation` queue to avoid head-of-line blocking

**Embedding throughput:**

- BGE-small on CPU: ~500 sentences/sec
- BGE-base on GPU: ~2000+ sentences/sec
- Batch size of 64 is a good default; increase to 128 on GPU

**QA throughput:**

- Questions within a single report can be parallelised with `asyncio.gather`
- Groq rate limits: ~30 requests/minute on free tier; implement a simple token-bucket rate limiter
- Redis cache prevents re-invoking the LLM for duplicate questions across reports

**Index size:**

- FAISS IndexFlatIP: exact search, O(n) per query — fine up to ~500k chunks (~50–100 large documents)
- Beyond that: switch to HNSW index (Qdrant default) for approximate nearest-neighbour in O(log n)

**Multi-tenancy:**

- In FAISS: filter post-search by `doc_id` in metadata (add `allowed_doc_ids` parameter to `DenseStore.search`)
- In Qdrant: use named collections per project, or payload filters on `doc_id`

---

## Phase 1 (MVP) vs Phase 2 (Production)

### Phase 1 — MVP (Weeks 1–6)

- [x] PDF + DOCX parsing only
- [x] Section-aware chunking (no overlap stitching yet)
- [x] Dense-only retrieval (FAISS + BGE-small)
- [x] Single-query (no rewriting)
- [x] Cross-encoder reranker
- [x] Grounded QA with INSUFFICIENT_CONTEXT handling
- [x] Jinja2 template filling → DOCX output
- [x] Synchronous FastAPI (no Celery yet)
- [x] SQLite for job state

### Phase 2 — Production Hardening (Weeks 7–16)

- [ ] BM25 + RRF hybrid retrieval
- [ ] Query rewriting (3 sub-queries)
- [ ] Celery + Redis async job queue
- [ ] Migrate FAISS → Qdrant (persistent, filterable, multi-tenant)
- [ ] DB connector (SQLAlchemy) + REST API source connector
- [ ] OCR fallback for scanned PDFs (Tesseract via unstructured)
- [ ] Confidence scoring + gap report generation
- [ ] Redis caching of embeddings + QA answers
- [ ] PDF rendering (WeasyPrint)
- [ ] Full citation manifest with hyperlinks in DOCX
- [ ] Observability: structured logging, per-question trace IDs
- [ ] Role-based access control (which users can access which document sets)
- [ ] Incremental re-ingestion (only process new/changed documents)

---

## Common Pitfalls

| Pitfall                              | Symptom                                                     | Fix                                                                           |
| ------------------------------------ | ----------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Naive PDF splitting                  | Answers reference wrong page numbers; context is incoherent | Use `unstructured` hi_res; never use PyPDF2 text extraction                   |
| Table rows split across chunks       | LLM cannot read table data; hallucinates values             | Serialise entire table as one atomic markdown element before chunking         |
| Averaging dense + sparse raw scores  | BM25 dominates; semantic search has no effect               | Use RRF on rank positions, never average raw scores                           |
| Passing 50 questions to LLM at once  | Answers bleed into each other; citations are wrong          | Per-question answering only — one retrieval + one LLM call per question       |
| LLM inventing page numbers           | Citations point to wrong pages                              | Citations must be extracted from chunk metadata, not generated by LLM         |
| Jinja2 default undefined             | Missing answers render as empty strings silently            | Use `StrictUndefined` — fail loudly on any missing placeholder                |
| Cross-encoder on full retrieval pool | Reranking takes 30+ seconds                                 | Only rerank top-25 candidates from RRF, never the full pool                   |
| No chunk-level provenance            | Cannot trace which source supported which claim             | Assign `doc_id`, `page`, `section` at parse time; never compute retroactively |
| Single sync FastAPI endpoint         | Requests timeout on large document sets                     | Celery async jobs with polling endpoint from day one                          |

---

## Environment Setup

```bash
# 1. Clone and install dependencies
git clone https://github.com/your-org/enterprise-report-gen
cd enterprise-report-gen
pip install -r requirements.txt

# 2. Pull Ollama model (if using local LLM)
ollama pull llama3.1

# 3. Configure environment
cp .env.example .env
# Edit .env — set GROQ_API_KEY or OLLAMA_HOST

# 4. Start infrastructure
docker-compose up -d   # Starts Redis + PostgreSQL

# 5. Run the API
uvicorn app.main:app --reload --port 8000

# 6. Start Celery worker (separate terminal)
celery -A app.core.celery_app worker --loglevel=info --concurrency=4
```

### `.env.example`

```bash
# LLM — choose one
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx
# OLLAMA_HOST=http://localhost:11434
# OLLAMA_MODEL=llama3.1

# Embeddings (always local)
EMBED_MODEL=BAAI/bge-small-en-v1.5
EMBED_DIM=384

# Infrastructure
REDIS_URL=redis://localhost:6379/0
DATABASE_URL=postgresql://user:pass@localhost:5432/reportgen

# Storage
INDEX_PATH=data/faiss.index
OUTPUT_DIR=data/outputs/
TEMPLATE_DIR=templates/

# Tuning
CHUNK_MAX_TOKENS=512
CHUNK_OVERLAP_SENTENCES=2
RETRIEVAL_TOP_K=5
RERANK_CANDIDATES=25
RRF_K=60
```

---

## Key Design Philosophy

> **The LLM is the last resort, not the first tool.**

Every step before the LLM call — parsing, chunking, retrieval, ranking — is deterministic, traceable, and testable. The LLM's role is strictly bounded: given five specific passages, write one answer to one question in professional prose. It is never asked to know things, find things, or reason across the entire document set.

This constraint is what makes the system auditable, citation-complete, and safe to deploy in regulated industries.
