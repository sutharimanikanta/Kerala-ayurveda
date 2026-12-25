"""Backward-compatible module alias for the packaged orchestrator."""

import sys

from compliance_rag import orchestrator as _implementation

sys.modules[__name__] = _implementation
