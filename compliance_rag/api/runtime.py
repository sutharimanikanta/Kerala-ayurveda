"""Application runtime state and initialization."""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from .. import config
from ..policies import PolicyRegistry
from ..rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)


@dataclass
class RuntimeState:
    started_at: float = field(default_factory=time.monotonic)
    ready: bool = False
    status: str = "starting"
    detail: Optional[str] = None
    registry: Optional[PolicyRegistry] = None
    pipeline: Optional[RAGPipeline] = None

    def initialize(self) -> None:
        try:
            self.registry = PolicyRegistry()
            self.registry.get(config.DEFAULT_POLICY_PACK)
            self.pipeline = RAGPipeline()
            self.ready = True
            self.status = "ok"
            self.detail = None
            logger.info(
                "API runtime ready",
                extra={"event": "runtime_ready", "chunks": len(self.pipeline.chunks)},
            )
        except Exception as exc:
            self.ready = False
            self.status = "unavailable"
            self.detail = f"{type(exc).__name__}: {exc}"
            logger.exception("API runtime initialization failed")

    def close(self) -> None:
        self.ready = False
        self.pipeline = None
        self.registry = None
