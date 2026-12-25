"""Production FastAPI entry point."""

import asyncio
import json
import logging
import time
import uuid
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .. import config
from ..orchestrator import MainOrchestrator, WorkflowMode
from .runtime import RuntimeState
from .schemas import (
    CorpusResetResponse,
    CorpusStatusResponse,
    DocumentUploadResponse,
    ErrorResponse,
    GenerationRequest,
    GenerationResponse,
    HealthResponse,
    PolicyListResponse,
    QueryRequest,
    QueryResponse,
)

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    level = getattr(logging, config.LOG_LEVEL, logging.INFO)

    class JsonFormatter(logging.Formatter):
        def format(self, record):
            payload = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }
            for key in (
                "event",
                "request_id",
                "method",
                "path",
                "status_code",
                "elapsed_ms",
                "policy_pack",
                "model",
                "attempt",
                "error_type",
            ):
                value = getattr(record, key, None)
                if value is not None:
                    payload[key] = value
            if record.exc_info:
                payload["exception"] = self.formatException(record.exc_info)
            return json.dumps(payload, ensure_ascii=True)

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


def create_app(runtime_factory=RuntimeState) -> FastAPI:
    configure_logging()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        runtime = application.state.runtime
        await asyncio.to_thread(runtime.initialize)
        yield
        runtime.close()

    app = FastAPI(
        title="Compliance & Fact-Checking RAG Engine",
        version=config.SYSTEM_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.runtime = runtime_factory()
    app.state.corpus_lock = asyncio.Lock()

    if config.ALLOWED_ORIGINS:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.ALLOWED_ORIGINS,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-Request-ID", "X-Admin-Token"],
        )

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "Unhandled request failure",
                extra={
                    "event": "request_failed",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                },
            )
            response = JSONResponse(
                status_code=500,
                content=ErrorResponse(
                    error="internal_error",
                    message="The request could not be completed.",
                    request_id=request_id,
                ).model_dump(),
            )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "Request completed",
            extra={
                "event": "request_completed",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "elapsed_ms": elapsed_ms,
            },
        )
        return response

    def require_runtime(request: Request):
        runtime = request.app.state.runtime
        if not runtime.ready or runtime.pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Service is not ready.",
                headers={"Retry-After": "10"},
            )
        return runtime

    def require_admin(token):
        if not config.ENABLE_DOCUMENT_UPLOAD:
            raise HTTPException(status_code=403, detail="Document management is disabled.")
        if not token or not secrets.compare_digest(token, config.ADMIN_API_TOKEN):
            raise HTTPException(status_code=401, detail="Invalid admin token.")

    def corpus_status(runtime):
        stats = runtime.pipeline.get_knowledge_stats()
        return {
            "upload_enabled": config.ENABLE_DOCUMENT_UPLOAD,
            "total_chunks": stats["total_chunks"],
            "primary_chunks": stats["product_chunks"],
            "reference_chunks": stats["pdf_chunks"],
            "processed_documents": stats.get("processed_files", []),
            "persistent": stats.get("is_persistent", False),
        }

    @app.get("/health/live", response_model=HealthResponse)
    async def live():
        return HealthResponse(
            status="ok", ready=True, timestamp=datetime.now(timezone.utc)
        )

    @app.get("/health/ready", response_model=HealthResponse)
    async def ready(request: Request):
        runtime = request.app.state.runtime
        response = HealthResponse(
            status=runtime.status,
            ready=runtime.ready,
            timestamp=datetime.now(timezone.utc),
            detail=runtime.detail,
        )
        if not runtime.ready:
            return JSONResponse(status_code=503, content=jsonable_encoder(response))
        return response

    @app.get("/v1/policy-packs", response_model=PolicyListResponse)
    async def policy_packs(request: Request):
        registry = request.app.state.runtime.registry
        if registry is None:
            raise HTTPException(status_code=503, detail="Policy registry unavailable.")
        return {"items": registry.list_summaries()}

    @app.get("/v1/corpus", response_model=CorpusStatusResponse)
    async def corpus_status_route(
        request: Request,
        admin_token: str = Header(None, alias="X-Admin-Token"),
    ):
        runtime = require_runtime(request)
        require_admin(admin_token)
        return corpus_status(runtime)

    @app.post("/v1/documents", response_model=DocumentUploadResponse)
    async def upload_document(
        request: Request,
        file: UploadFile = File(...),
        admin_token: str = Header(None, alias="X-Admin-Token"),
    ):
        require_admin(admin_token)
        runtime = require_runtime(request)
        if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
            raise HTTPException(status_code=415, detail="Only PDF files are supported.")

        max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
        content = await file.read(max_bytes + 1)
        await file.close()
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"PDF exceeds the {config.MAX_UPLOAD_MB} MB upload limit.",
            )
        if not content.startswith(b"%PDF-"):
            raise HTTPException(status_code=415, detail="Uploaded content is not a valid PDF.")

        safe_name = Path(file.filename).name
        destination = config.PDF_DIR / safe_name
        async with request.app.state.corpus_lock:
            try:
                await run_in_threadpool(destination.write_bytes, content)
                runtime.pipeline = await run_in_threadpool(
                    type(runtime.pipeline),
                    [str(destination)],
                )
            except Exception as exc:
                logger.exception("Document ingestion failed")
                if destination.exists():
                    await run_in_threadpool(destination.unlink)
                raise HTTPException(
                    status_code=422,
                    detail=f"Document ingestion failed: {type(exc).__name__}.",
                ) from exc

        return {
            "request_id": request.state.request_id,
            "filename": safe_name,
            "corpus": corpus_status(runtime),
        }

    @app.post("/v1/corpus/reset", response_model=CorpusResetResponse)
    async def reset_corpus(
        request: Request,
        remove_files: bool = False,
        admin_token: str = Header(None, alias="X-Admin-Token"),
    ):
        require_admin(admin_token)
        runtime = require_runtime(request)
        async with request.app.state.corpus_lock:
            reset = await run_in_threadpool(
                type(runtime.pipeline).reset_persisted_corpus,
                remove_files,
            )
            if not reset:
                raise HTTPException(status_code=500, detail="Corpus reset failed.")
            runtime.pipeline = await run_in_threadpool(type(runtime.pipeline))
        return {
            "request_id": request.state.request_id,
            "reset": True,
            "corpus": corpus_status(runtime),
        }

    @app.post("/v1/query", response_model=QueryResponse)
    async def query(payload: QueryRequest, request: Request):
        runtime = require_runtime(request)
        try:
            policy = runtime.registry.get(payload.policy_pack)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        started = time.perf_counter()
        pipeline = runtime.pipeline.for_policy(
            policy, payload.additional_instructions
        )
        orchestrator = MainOrchestrator(pipeline)

        async def execute():
            return await run_in_threadpool(
                orchestrator.execute_workflow,
                WorkflowMode.QUESTION_ANSWERING.value,
                {
                    "query": payload.query,
                    "use_product_direct": payload.use_primary_direct,
                },
            )

        try:
            result = await asyncio.wait_for(
                execute(), timeout=config.API_REQUEST_TIMEOUT
            )
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=504, detail="Workflow timed out."
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        result["request_id"] = request.state.request_id
        result["elapsed_ms"] = elapsed_ms
        return result

    @app.post("/v1/generate", response_model=GenerationResponse)
    async def generate(payload: GenerationRequest, request: Request):
        runtime = require_runtime(request)
        try:
            policy = runtime.registry.get(payload.policy_pack)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        started = time.perf_counter()
        pipeline = runtime.pipeline.for_policy(
            policy, payload.additional_instructions
        )
        orchestrator = MainOrchestrator(pipeline)
        workflow_input = payload.model_dump(exclude_none=True)
        workflow_input.pop("policy_pack")

        async def execute():
            return await run_in_threadpool(
                orchestrator.execute_workflow,
                WorkflowMode.CONTENT_GENERATION.value,
                workflow_input,
            )

        try:
            result = await asyncio.wait_for(
                execute(), timeout=config.API_REQUEST_TIMEOUT
            )
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=504, detail="Workflow timed out."
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return {
            "request_id": request.state.request_id,
            "mode": result["mode"],
            "policy_pack": {
                "id": policy.id,
                "version": policy.version,
            },
            "final_output": result["final_output"],
            "outline": result["outline"],
            "fact_check": result["fact_check"],
            "execution_trace": result["execution_trace"],
            "total_retries": result["total_retries"],
            "elapsed_ms": elapsed_ms,
        }

    frontend_dir = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if frontend_dir.exists():
        app.mount(
            "/",
            StaticFiles(directory=str(frontend_dir), html=True),
            name="frontend",
        )

    return app


app = create_app()
