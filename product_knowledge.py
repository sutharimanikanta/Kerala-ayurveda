"""Backward-compatible module alias for product knowledge."""

import sys

from compliance_rag import product_knowledge as _implementation

sys.modules[__name__] = _implementation
