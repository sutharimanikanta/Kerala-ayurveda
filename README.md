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
