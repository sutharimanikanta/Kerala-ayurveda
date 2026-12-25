"""Backward-compatible module alias for the packaged agent workflow."""

import sys

from compliance_rag import agents as _implementation

sys.modules[__name__] = _implementation
