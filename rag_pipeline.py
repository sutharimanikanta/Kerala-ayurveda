"""Backward-compatible module alias for the packaged RAG pipeline."""

import sys

from compliance_rag import rag_pipeline as _implementation

sys.modules[__name__] = _implementation
