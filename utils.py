"""Backward-compatible module alias for shared utilities."""

import sys

from compliance_rag import utils as _implementation

sys.modules[__name__] = _implementation
