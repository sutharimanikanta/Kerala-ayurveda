# Deployment Guide

## Container architecture

The Docker build has three stages:

1. Node builds the Vite frontend using a same-origin API URL.
2. Python installs CPU-only Torch and production dependencies.
3. The slim runtime installs Tesseract, Poppler, and runs as UID/GID 1000.

The image exposes port 7860 and uses one Uvicorn worker. This is intentional
because the embedded ChromaDB/SQLite index should not have multiple in-process
writers.

## Secrets

Set secrets in the hosting platform's secret store:

| Variable | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes | Live LLM generation |
| `ADMIN_API_TOKEN` | When uploads are enabled | Protected corpus management |

Generate an admin token with a password manager or secure random generator.
Rotate it immediately if exposed.

## Environment profiles

Public demo:

```dotenv
ENABLE_DOCUMENT_UPLOAD=false
LOG_TO_FILE=false
ANONYMIZED_TELEMETRY=false
ALLOWED_ORIGINS=
```

Controlled Admin deployment:

```dotenv
ENABLE_DOCUMENT_UPLOAD=true
ADMIN_API_TOKEN=<secret-managed-value>
MAX_UPLOAD_MB=25
```

Never set `GROQ_API_KEY` or `ADMIN_API_TOKEN` as `VITE_*` variables.

## Local Docker

```powershell
Copy-Item .env.example .env
# Add local secrets to .env
docker compose up --build
```

Validate:

```powershell
curl.exe http://localhost:7860/health/live
curl.exe http://localhost:7860/health/ready
```

Open `http://localhost:7860`.

## Hugging Face Spaces

1. Create a Docker Space.
2. Add `GROQ_API_KEY` as a Space Secret.
3. Add `ADMIN_API_TOKEN` as a Secret if Admin uploads are enabled.
4. Set `ENABLE_DOCUMENT_UPLOAD=false` for a public read-only demo.
5. Push after tests and secret scanning pass.
6. Wait for `/health/ready`, then open the Space URL.

The URL is assigned after Space creation:

```text
https://huggingface.co/spaces/<namespace>/<space-name>
```

## Persistence

Generated corpus files are intentionally not committed. On a fresh container,
built-in structured knowledge can initialize, but uploaded PDF-derived chunks
must be supplied.

Treat free Spaces disk as ephemeral. For durable self-hosting, mount `/data`.
A backup should include:

```text
/data/chroma_db
/data/cache
/data/pdfs
```

## OCR

Verify in the running container:

```bash
tesseract --version
pdftoppm -v
```

`pytesseract` invokes Tesseract and `pdf2image` uses Poppler's `pdftoppm`.
Both system executables are installed in the image.

## Pre-deployment checks

```powershell
python -m unittest discover -q
npm --prefix frontend run typecheck
npm --prefix frontend run build
docker compose config --quiet
docker build -t compliance-rag:verify .
```

Run secret scanning and verify `.env`, PDFs, caches, and `/data` are absent from
the tracked build context.

## Troubleshooting

- **Healthcheck unhealthy:** inspect container logs and `/health/ready`.
- **Blank frontend:** confirm `frontend/dist/index.html` exists in the image.
- **CORS errors:** same-origin Docker hosting should not require CORS. For a
  split deployment, set the exact HTTPS frontend origin.
- **OCR failures:** verify Tesseract and Poppler inside the container.
- **Slow startup:** mount `/data` so model caches survive recreation.
- **Uploads disappear:** add persistent `/data` storage.
- **Port conflict:** publish another host port, such as `8080:7860`.
