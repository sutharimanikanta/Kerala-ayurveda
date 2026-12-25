"""Backward-compatible module alias for the packaged PDF processor."""

import sys

from compliance_rag import pdf_processor as _implementation

sys.modules[__name__] = _implementation
