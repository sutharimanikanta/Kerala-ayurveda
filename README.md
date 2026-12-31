---
title: Compliance RAG Engine
emoji: 🔎
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Compliance and Fact-Checking RAG Engine

A self-hostable RAG application for grounded question answering, policy-aware
content generation, PDF/OCR ingestion, citations, and inspectable agent traces.
The default Healthcare/Ayurveda policy demonstrates the workflow; Financial and
Legal policies are examples that need corresponding domain sources.

## Features

- FastAPI production API and Vite/React interface
- Hybrid BM25 + semantic retrieval with persistent ChromaDB
- Outline, writer, fact-checker, and finalization workflow
- Policy-pack prompts, compliance rules, citations, retries, and traces
- Guest access and protected Admin corpus management
- Day/dark themes and sanitized Replay Mode
- Tesseract OCR and Poppler support

## Prerequisites

- A Groq API key
- Docker for the simplest deployment, or:
  - Python 3.10+
  - Node.js 20+
  - Tesseract OCR and Poppler
- Internet access for Groq and the initial embedding-model download

## Configuration

Copy the sanitized example:

```powershell
Copy-Item .env.example .env
```

Required for live generation:

```dotenv
GROQ_API_KEY=<your-secret>
```

Optional protected administration:

```dotenv
ENABLE_DOCUMENT_UPLOAD=true
ADMIN_API_TOKEN=<long-random-secret>
MAX_UPLOAD_MB=25
```

Never commit `.env`, API keys, admin tokens, uploaded PDFs, or generated
Chroma data. Browser-facing `VITE_*` variables are public at build time.

## Docker Compose

```powershell
docker compose up --build
```

Open `http://localhost:7860`.

The named `rag-data` volume persists:

```text
/data/chroma_db
/data/cache
/data/pdfs
/data/output
```

Stop without deleting data:

```powershell
docker compose down
```

Delete the corpus intentionally:

```powershell
docker compose down -v
```

The image:

- builds and serves the React frontend from FastAPI at the same origin
- installs Tesseract OCR and Poppler
- uses CPU-only PyTorch
- runs as UID/GID 1000
- uses one Uvicorn worker for embedded ChromaDB/SQLite safety
- reads secrets from the environment and not the image

## Local development

Backend:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn api_main:app --host 127.0.0.1 --port 8000
```

Frontend in a second terminal:

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Set `VITE_API_BASE_URL=http://localhost:8000` only for separate local Vite
development. Leave it blank when FastAPI serves the built frontend.

## Free public portfolio demo

The repository includes a static, replay-only build for GitHub Pages:

```powershell
cd frontend
npm ci
npm run build:demo
```

This build:

- requires no backend, API key, admin token, Docker, or paid hosting;
- uses sanitized cached question/content examples and execution traces;
- does not expose Admin login, PDF upload, corpus reset, or live API calls;
- keeps the complete local application unchanged for developers.

The workflow at `.github/workflows/deploy-demo.yml` publishes the static demo
automatically on pushes to `main`.

Expected URL:

```text
https://sutharimanikanta.github.io/Kerala-ayurveda/
```

In repository **Settings > Pages**, select **GitHub Actions** as the build
source. After the first deployment, the Pages URL appears in the workflow's
deployment summary.

## Hugging Face Spaces

This repository is prepared for a **Docker SDK** Space on port 7860.

1. Create a Docker Space.
2. Add `GROQ_API_KEY` as a Space Secret.
3. If uploads are intended, add `ADMIN_API_TOKEN` as a Space Secret and set
   `ENABLE_DOCUMENT_UPLOAD=true`.
4. Push the repository after tests and secret scanning pass.
5. Use the generated URL:

```text
https://huggingface.co/spaces/<namespace>/<space-name>
```

The final public URL is assigned by Hugging Face after the Space is created.
Do not place secrets in this README or frontend variables.

Free Spaces storage should be treated as ephemeral. Uploaded PDFs and Chroma
data may not survive a rebuild. For durable self-hosting, mount `/data` or use
persistent storage.

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for the full deployment and
troubleshooting guide.

## Corpus behavior

The application automatically loads an existing persisted corpus at startup.
The currently verified local installation contains:

- 15 Nalpamaradi product chunks
- 1,088 Ayurvedic reference chunks

Those generated files are intentionally not committed. A fresh clone or
container starts without private/generated source documents. Built-in
structured product knowledge can initialize at runtime, but Financial and Legal
responses require an Admin to upload relevant domain documents.

## API endpoints

```text
GET  /health/live
GET  /health/ready
GET  /v1/policy-packs
GET  /v1/corpus
POST /v1/documents
POST /v1/corpus/reset
POST /v1/query
POST /v1/generate
GET  /docs
```

Corpus management endpoints require `X-Admin-Token`.

## Tests

```powershell
python -m unittest discover -q
npm --prefix frontend run typecheck
npm --prefix frontend run build
docker compose config --quiet
```

## Troubleshooting

- **API unavailable:** check `/health/ready`; configuration/model initialization
  may have failed.
- **Changed `.env` but no change:** restart Uvicorn or recreate the container.
- **Port already in use:** stop the previous backend process or change the host
  port mapping.
- **OCR fails:** verify `tesseract --version` and `pdftoppm -v` in the container.
- **Invalid admin token:** restart the backend after changing the token.
- **Slow first response:** the sentence-transformer model may be downloading.
- **Corpus disappears after a restart:** use the Docker volume or persistent
  storage for `/data`.
- **Financial/Legal output lacks information:** upload matching domain PDFs as
  Admin before using those policy packs.

Generated content is for human review and is not a substitute for medical,
legal, or financial advice.

## Technical Project Knowledge

### Q1. Architecture & Workflow

The project is a policy-aware RAG and content-generation application. The
FastAPI entry point is `api_main.py`, which exports the `app` created in
`compliance_rag/api/app.py`. The React/Vite frontend calls the `/v1/*` API
routes, while the FastAPI service owns corpus access, policy selection,
retrieval and workflow orchestration.

At startup, `create_app()` builds a runtime, validates configuration and
selects a `RAGPipeline` implementation. `RAGPipeline.__init__()` in
`compliance_rag/rag_pipeline.py` initializes ChromaDB persistence, loads or
creates the collection, restores processed-document metadata, adds built-in
product knowledge, processes supplied PDFs, builds a BM25 index and prepares
the embedding model lazily. Important API entry routes include
`/v1/query`, `/v1/generate`, `/v1/documents`, `/v1/corpus/reset`,
`/v1/policy-packs`, and the live/ready health endpoints.

For a query, `POST /v1/query` resolves the requested policy pack, creates a
policy-scoped pipeline, and calls `MainOrchestrator.execute_workflow()` with
question-answering mode. `RAGPipeline.answer_query()` retrieves product and
reference chunks, combines lexical and semantic scores and sends the grounded
context to Groq. For content generation, `POST /v1/generate` uses
`MainOrchestrator` to run `OutlineAgent`, `WriterAgent`, `FactCheckerAgent`,
and `FinalizationAgent`, with bounded revision retries for blocking issues.

### Q2. Technical Decisions

ChromaDB is used for persistent semantic storage, while BM25 provides lexical
retrieval; `RAGPipeline.hybrid_retrieve()` combines both instead of relying on
one retrieval method. Sentence Transformers generate embeddings lazily, and
cosine similarity ranks semantic results. The hybrid approach is a practical
trade-off: semantic search handles paraphrases, while BM25 preserves exact
terms and domain vocabulary.

FastAPI is used for typed Pydantic API contracts, background thread execution
and request-level validation. React/Vite provides the browser interface and
can be served by FastAPI from the same container, reducing deployment
complexity. Policy packs are YAML files loaded and validated with Pydantic
through `PolicyRegistry` in `compliance_rag/policies.py`. This separates
domain rules and prompts from application code.

Groq is the configured LLM provider, but the implementation does not bundle
or claim a model fine-tuning step. PDF ingestion uses PyPDF2 with Tesseract OCR
fallback for image-based pages. ChromaDB, processed-document metadata and PDFs
are persisted under `/data` in the container, while one Uvicorn worker and an
asyncio corpus lock are used to avoid unsafe concurrent embedded Chroma
updates.

### Q3. Core Implementation & Engineering

`PDFProcessor.extract_pages()` processes PDFs page by page and continues after
individual page failures. It normalizes text, supports OCR fallback and creates
page-aware chunks without crossing page boundaries. Page metadata, language and
OCR origin are retained by `create_chunks()`.

In `RAGPipeline`, `_get_file_hash()` calculates SHA-256 hashes to avoid
re-processing unchanged documents. `_process_pdfs()` checks processed metadata
before extraction and replaces changed document chunks in ChromaDB. The corpus
stores product knowledge and uploaded/reference documents separately using
corpus-type metadata, enabling product-first or balanced retrieval.

`RAGPipeline.for_policy()` creates a policy-scoped pipeline, and
`PolicyRegistry.detect_intent()` identifies the request intent from validated
policy rules. `RAGPipeline.build_prompt()` separates product and reference
contexts and labels them with policy-specific citation types. Citation
extraction in the RAG or agent classes is used to expose source labels in the
answer or final content.

The multi-agent generation flow is implemented by `MainOrchestrator` in
`compliance_rag/orchestrator.py`. `OutlineAgent.generate_outline()` creates a
structured outline, `WriterAgent.generate_draft()` retrieves context for each
section, `FactCheckerAgent.check_draft()` identifies blocking issues, and
`FinalizationAgent.finalize()` prepares the final review-ready result.
`MainOrchestrator._generate_draft_with_retries()` repeats the write/check/revise
cycle until blocking issues are resolved or `MAX_RETRIES` is reached.

Document management routes in `compliance_rag/api/app.py` validate PDF
signatures and maximum upload size, require `X-Admin-Token` when enabled, and
remove uploaded files if ingestion fails. Request middleware records request
IDs, durations and failures for traceability.

### Q4. Challenges & Debugging

The implementation explicitly handles page-level PDF failures, short-text OCR
fallback, persisted-corpus restoration, duplicate PDF ingestion, changed PDF
hashes and invalid or failed document ingestion. `PDFProcessor.extract_pages()`
continues after a broken page instead of failing the complete document.

The API uses liveness and readiness endpoints: live reports process availability,
while ready fails closed if runtime initialization or corpus setup is not
complete. Request paths convert expected validation/runtime failures into
structured HTTP responses and use timeouts for RAG and generation workflows.

Known or source-visible limitations include:

- OCR quality depends on Tesseract and PDF rendering.
- Embedding-model and OCR setup can make first startup or ingestion slow.
- The quality of answers depends on available domain PDFs and policy packs.
- Docker storage is needed for durable ChromaDB and uploaded-PDF persistence.
- Live Groq output quality, model availability and external-provider failures
  were not verified by this README update.
- The README's documented 15 Nalpamaradi product chunks and 1,088 reference
  chunks are generated-local values and may differ in a fresh installation.

### Q5. Evaluation & Improvements

The repository contains `tests/test_api.py`, `test_regressions.py`,
`tests/test_package_structure.py`, `tests/test_policies.py`,
`tests/test_system.py`, and `tests/test_api.py` contract/package coverage.
Tests found in the source include FastAPI contract tests, policy validation,
PDF/ingestion regressions, duplicate-hash behavior, hybrid retrieval ranking,
admin-token authorization, PDF signature validation and API readiness failures.

The test suite uses `unittest` and mocked pipelines for API contract checks,
so passing tests have not been independently confirmed by running them in this
README update. No benchmark dataset, automated retrieval accuracy metric,
human fact-check score or published end-to-end result was verified.

Potential improvements include:

- Add end-to-end retrieval evaluation datasets with recall, precision and
  citation accuracy.
- Add a larger suite for real Chroma persistence and embedding behavior.
- Add provenance and confidence scoring for individual retrieved claims.
- Add automated policy and prompt regression tests across Healthcare,
  Financial and Legal policy packs.
- Add frontend component tests and API load/error-rate testing.
- Define an explicit model and embedding upgrade/rollback strategy.
- Add stronger telemetry for retrieval relevance, retry counts and generation
  latency.
