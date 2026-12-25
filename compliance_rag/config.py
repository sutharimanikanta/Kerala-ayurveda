"""
Configuration Settings for Nalpamaradi Keram Content Generation System
Complete system configuration with validation and persistence settings
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default).strip().strip('"').strip("'")


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = _env_str(name, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    value = _env_str(name, str(default)).lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")

# ============================================================================
# PRODUCT INFO
# ============================================================================

PRODUCT_NAME = _env_str("PRODUCT_NAME", "Nalpamaradi Keram")
BRAND_NAME = _env_str("BRAND_NAME", "Kerala Ayurveda")
PRODUCT_CATEGORY = _env_str("PRODUCT_CATEGORY", "Ayurvedic Skincare Oil")

# ============================================================================
# API CONFIGURATION
# ============================================================================

# Groq API Key (REQUIRED)
GROQ_API_KEY = _env_str("GROQ_API_KEY", "")

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Embedding Model
EMBEDDING_MODEL = _env_str("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# LLM Model (Groq)
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
DEPRECATED_GROQ_MODELS = {
    "llama-3.1-8b-instant": GROQ_DEFAULT_MODEL,
    "llama-3.3-70b-versatile": GROQ_DEFAULT_MODEL,
}
requested_llm_model = _env_str("LLM_MODEL", GROQ_DEFAULT_MODEL)
LLM_MODEL = DEPRECATED_GROQ_MODELS.get(requested_llm_model, requested_llm_model)
if LLM_MODEL != requested_llm_model:
    logging.warning(
        "Groq model %s is unavailable; using %s instead",
        requested_llm_model,
        LLM_MODEL,
    )

# ============================================================================
# PDF PROCESSING CONFIGURATION
# ============================================================================

# OCR Settings
OCR_ENABLED = _env_bool("OCR_ENABLED", True)
OCR_MIN_TEXT_LENGTH = _env_int("OCR_MIN_TEXT_LENGTH", 30)

# Chunking Settings
CHUNK_SIZE = _env_int("CHUNK_SIZE", 300)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 50)
MIN_CHUNK_LENGTH = _env_int("MIN_CHUNK_LENGTH", 100)

# ============================================================================
# RETRIEVAL SETTINGS
# ============================================================================

TOP_K_RETRIEVAL = _env_int("TOP_K_RETRIEVAL", 5)
BM25_CANDIDATES = _env_int("BM25_CANDIDATES", 30)
SIMILARITY_THRESHOLD = _env_float("SIMILARITY_THRESHOLD", 0.3)

# Retrieval boost settings - DISABLED for balanced retrieval
PRODUCT_INFO_BOOST_AUTO = 1.0  # No boost
PRODUCT_INFO_BOOST_FORCED = 1.0  # No boost

# Hybrid search weights
BM25_WEIGHT = _env_float("BM25_WEIGHT", 0.3)
SEMANTIC_WEIGHT = _env_float("SEMANTIC_WEIGHT", 0.7)

# Intent-aware retrieval settings
PRODUCT_FIRST_RETRIEVAL = _env_int("PRODUCT_FIRST_RETRIEVAL", 2)
PDF_ENRICHMENT_RETRIEVAL = _env_int("PDF_ENRICHMENT_RETRIEVAL", 3)

# ============================================================================
# GENERATION SETTINGS
# ============================================================================

# Temperatures
OUTLINE_TEMPERATURE = _env_float("OUTLINE_TEMPERATURE", 0.4)
WRITER_TEMPERATURE = _env_float("WRITER_TEMPERATURE", 0.5)
FACT_CHECKER_TEMPERATURE = _env_float("FACT_CHECKER_TEMPERATURE", 0.2)

# Retry logic
MAX_RETRIES = _env_int("MAX_RETRIES", 3)

# ============================================================================
# SAFETY PATTERNS
# ============================================================================

MEDICAL_CLAIM_PATTERNS = [
    r"\b(cure|cures|cured|curing)\b",
    r"\b(treat|treats|treated|treating|treatment of)\b",
    r"\b(prevent|prevents|prevented|preventing|prevention of)\b",
    r"\b(diagnose|diagnosis)\b",
    r"\b(reverse|reverses|reversed)\b",
    r"\b(eliminate|eliminates|eliminated)\b",
]

PROHIBITED_MEDICAL_CLAIMS = MEDICAL_CLAIM_PATTERNS + [
    r"\b(guaranteed|guarantee|scientifically proven)\b",
]

SAFE_LANGUAGE = [
    "may support",
    "traditionally used for",
    "can help with",
    "associated with",
    "known to nourish",
    "may contribute to",
]

# ============================================================================
# STORAGE & CACHING - ENHANCED FOR PERSISTENCE
# ============================================================================

DATA_DIR = Path(_env_str("DATA_DIR", "data"))
if not DATA_DIR.is_absolute():
    DATA_DIR = PROJECT_ROOT / DATA_DIR
PDF_DIR = DATA_DIR / "pdfs"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = DATA_DIR / "output"
CHROMA_DIR = DATA_DIR / "chroma_db"  # Persistent vector DB

for directory in [DATA_DIR, PDF_DIR, CACHE_DIR, OUTPUT_DIR, CHROMA_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ChromaDB - Persistent Settings
CHROMA_COLLECTION_NAME = _env_str("CHROMA_COLLECTION_NAME", "nalpamaradi_corpus")
CHROMA_DISTANCE_METRIC = "cosine"
CHROMA_PERSIST_DIRECTORY = str(CHROMA_DIR)

# Corpus Management
ENABLE_CACHE = True
CACHE_EMBEDDINGS = True
CACHE_LLM_RESPONSES = False
PERSIST_CORPUS = True  # NEW: Enable persistent corpus
CORPUS_METADATA_FILE = CACHE_DIR / "corpus_metadata.json"  # Track processed files

# ============================================================================
# LOGGING
# ============================================================================

LOG_LEVEL = _env_str("LOG_LEVEL", "INFO").upper()
LOG_TO_FILE = _env_bool("LOG_TO_FILE", True)
LOG_FILE = DATA_DIR / "system.log"

SHOW_PROGRESS_BARS = True
LOG_CHUNK_STATISTICS = True

# ============================================================================
# PERFORMANCE
# ============================================================================

EMBEDDING_BATCH_SIZE = _env_int("EMBEDDING_BATCH_SIZE", 32)
LLM_REQUEST_TIMEOUT = _env_int("LLM_REQUEST_TIMEOUT", 60)
MAX_REQUESTS_PER_MINUTE = _env_int("MAX_REQUESTS_PER_MINUTE", 30)
REQUEST_DELAY = _env_float("REQUEST_DELAY", 0.1)
MAX_CHUNKS_IN_MEMORY = _env_int("MAX_CHUNKS_IN_MEMORY", 10000)
CLEAR_CACHE_ON_RESTART = _env_bool("CLEAR_CACHE_ON_RESTART", False)
DEFAULT_POLICY_PACK = _env_str("DEFAULT_POLICY_PACK", "healthcare-ayurveda")
POLICY_PACKS_DIR = Path(_env_str("POLICY_PACKS_DIR", "policy-packs"))
if not POLICY_PACKS_DIR.is_absolute():
    POLICY_PACKS_DIR = PROJECT_ROOT / POLICY_PACKS_DIR
LLM_FALLBACK_MODEL = _env_str("LLM_FALLBACK_MODEL", "")
LLM_MAX_RETRIES = _env_int("LLM_MAX_RETRIES", 2)
API_REQUEST_TIMEOUT = _env_int("API_REQUEST_TIMEOUT", 120)
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in _env_str("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]
ENABLE_DOCUMENT_UPLOAD = _env_bool("ENABLE_DOCUMENT_UPLOAD", False)
ADMIN_API_TOKEN = _env_str("ADMIN_API_TOKEN", "")
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 25)

# ============================================================================
# VALIDATION
# ============================================================================


def validate_config():
    """Validate configuration settings"""

    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        raise ValueError(
            "GROQ_API_KEY not configured. Please set it as an environment variable or in config.py"
        )

    if OCR_ENABLED:
        try:
            import pytesseract
            from pdf2image import convert_from_path
        except ImportError:
            raise ImportError(
                "OCR is enabled but dependencies are missing. "
                "Install with: pip install pytesseract pdf2image"
            )

    if CHUNK_SIZE <= CHUNK_OVERLAP:
        raise ValueError(
            f"CHUNK_SIZE ({CHUNK_SIZE}) must be greater than CHUNK_OVERLAP ({CHUNK_OVERLAP})"
        )

    if CHUNK_OVERLAP < 0:
        raise ValueError("CHUNK_OVERLAP cannot be negative")

    if TOP_K_RETRIEVAL > BM25_CANDIDATES:
        raise ValueError(
            f"TOP_K_RETRIEVAL ({TOP_K_RETRIEVAL}) cannot exceed BM25_CANDIDATES ({BM25_CANDIDATES})"
        )

    if abs((BM25_WEIGHT + SEMANTIC_WEIGHT) - 1.0) > 0.01:
        raise ValueError("BM25_WEIGHT + SEMANTIC_WEIGHT must equal 1.0")

    for name, temperature in {
        "OUTLINE_TEMPERATURE": OUTLINE_TEMPERATURE,
        "WRITER_TEMPERATURE": WRITER_TEMPERATURE,
        "FACT_CHECKER_TEMPERATURE": FACT_CHECKER_TEMPERATURE,
    }.items():
        if not 0 <= temperature <= 2:
            raise ValueError(f"{name} must be between 0 and 2")

    if MAX_RETRIES < 0:
        raise ValueError("MAX_RETRIES cannot be negative")

    if LLM_MAX_RETRIES < 0:
        raise ValueError("LLM_MAX_RETRIES cannot be negative")

    if LLM_REQUEST_TIMEOUT <= 0:
        raise ValueError("LLM_REQUEST_TIMEOUT must be positive")

    if API_REQUEST_TIMEOUT <= 0:
        raise ValueError("API_REQUEST_TIMEOUT must be positive")

    if MAX_UPLOAD_MB <= 0:
        raise ValueError("MAX_UPLOAD_MB must be positive")

    if ENABLE_DOCUMENT_UPLOAD and not ADMIN_API_TOKEN:
        raise ValueError(
            "ADMIN_API_TOKEN is required when ENABLE_DOCUMENT_UPLOAD is enabled"
        )

    logging.info("Configuration validated successfully")


# ============================================================================
# SYSTEM METADATA
# ============================================================================

SYSTEM_NAME = "Nalpamaradi Keram Agentic Content System"
SYSTEM_VERSION = "2.1.0"
RELEASE_DATE = "2024-12-17"

FEATURES = [
    "Persistent vector database",
    "Intent-aware Q&A with corpus type awareness",
    "Page-level PDF isolation",
    "OCR fallback",
    "Hybrid BM25 + semantic retrieval",
    "Agentic workflow with retries",
    "Medical claim safety enforcement",
]

# ============================================================================
# SUMMARY
# ============================================================================


def get_config_summary():
    return {
        "system": {
            "name": SYSTEM_NAME,
            "version": SYSTEM_VERSION,
            "brand": BRAND_NAME,
            "product": PRODUCT_NAME,
        },
        "models": {
            "embedding": EMBEDDING_MODEL,
            "llm": LLM_MODEL,
        },
        "retrieval": {
            "top_k": TOP_K_RETRIEVAL,
            "bm25_candidates": BM25_CANDIDATES,
            "similarity_threshold": SIMILARITY_THRESHOLD,
        },
        "persistence": {
            "enabled": PERSIST_CORPUS,
            "chroma_dir": CHROMA_PERSIST_DIRECTORY,
        },
        "policy": {
            "default_pack": DEFAULT_POLICY_PACK,
            "packs_dir": str(POLICY_PACKS_DIR),
        },
    }


# ============================================================================
# RUNTIME CHECK
# ============================================================================

if __name__ == "__main__":
    validate_config()
