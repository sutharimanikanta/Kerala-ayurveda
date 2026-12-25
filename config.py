"""Backward-compatible module alias for packaged configuration."""

import sys

from compliance_rag import config as _implementation

sys.modules[__name__] = _implementation
