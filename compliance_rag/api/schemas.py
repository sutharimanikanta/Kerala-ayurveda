"""Public API contracts."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class PolicySummary(BaseModel):
    id: str
    version: str
    display_name: str
    domain: str
    description: str


class PolicyListResponse(BaseModel):
    items: List[PolicySummary]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    ready: bool
    timestamp: datetime
    detail: Optional[str] = None


class TraceEvent(BaseModel):
    timestamp: str
    step_type: str
    message: str
    state: str
    elapsed_ms: Optional[int] = None


class Source(BaseModel):
    label: str
    type: str
    chunk_id: Optional[str] = None
    doc_id: str
    page: int
    section: str = ""


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    page: int
    text: str
    corpus_type: str
    language: str = "unknown"
    section: str = "general"
    similarity: float
    semantic_score: Optional[float] = None
    bm25_score: Optional[float] = None
    hybrid_score: Optional[float] = None


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    policy_pack: str = Field(min_length=1, max_length=100)
    use_primary_direct: Optional[bool] = None
    additional_instructions: Optional[str] = Field(default=None, max_length=2000)


class PolicyReference(BaseModel):
    id: str
    version: str


class QueryResult(BaseModel):
    query: str
    answer: str
    citations: List[Source]
    primary_chunks: List[RetrievedChunk] = Field(alias="product_chunks")
    reference_chunks: List[RetrievedChunk] = Field(alias="pdf_chunks")
    retrieval_mode: str
    intent: str
    policy_pack: PolicyReference


class QueryResponse(BaseModel):
    request_id: str
    mode: Literal["question_answering"] = "question_answering"
    result: QueryResult
    execution_trace: List[TraceEvent]
    elapsed_ms: int


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brief: str = Field(min_length=1, max_length=8000)
    policy_pack: str = Field(min_length=1, max_length=100)
    product: Optional[str] = Field(default=None, max_length=200)
    audience: str = Field(default="general consumers", max_length=200)
    tone: str = Field(default="warm and educational", max_length=200)
    word_count: int = Field(default=800, ge=200, le=3000)
    additional_instructions: Optional[str] = Field(default=None, max_length=2000)


class GenerationResponse(BaseModel):
    request_id: str
    mode: Literal["content_generation"] = "content_generation"
    policy_pack: PolicyReference
    final_output: Dict[str, Any]
    outline: Dict[str, Any]
    fact_check: Dict[str, Any]
    execution_trace: List[TraceEvent]
    total_retries: int
    elapsed_ms: int


class ErrorResponse(BaseModel):
    error: str
    message: str
    request_id: str


class CorpusStatusResponse(BaseModel):
    upload_enabled: bool
    total_chunks: int
    primary_chunks: int
    reference_chunks: int
    processed_documents: List[str]
    persistent: bool


class DocumentUploadResponse(BaseModel):
    request_id: str
    filename: str
    corpus: CorpusStatusResponse


class CorpusResetResponse(BaseModel):
    request_id: str
    reset: bool
    corpus: CorpusStatusResponse
