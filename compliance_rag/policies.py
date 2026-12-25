"""Validated policy-pack loading and runtime access."""

import re
from pathlib import Path
from typing import List, Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from . import config

Severity = Literal["low", "medium", "high"]


class IntentRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: str = Field(min_length=1)
    terms: List[str] = Field(min_length=1)


class PolicyRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    severity: Severity
    patterns: List[str] = Field(min_length=1)
    message: str = Field(min_length=1)
    suggestion: str = ""

    @field_validator("patterns")
    @classmethod
    def validate_patterns(cls, patterns: List[str]) -> List[str]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid regular expression {pattern!r}: {exc}") from exc
        return patterns


class PolicyPrompts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system: str = Field(min_length=1)
    outline: str = Field(min_length=1)
    writer: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    answer_instructions: List[str] = Field(min_length=1)


class PolicyPack(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    display_name: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    description: str = Field(min_length=1)
    primary_document_ids: List[str] = Field(default_factory=list)
    primary_terms: List[str] = Field(min_length=1)
    primary_context_label: str = "PRIMARY SOURCE"
    reference_context_label: str = "REFERENCE SOURCES"
    primary_citation_type: str = "product"
    prompts: PolicyPrompts
    intent_rules: List[IntentRule] = Field(min_length=1)
    claim_keywords: List[str] = Field(min_length=1)
    rules: List[PolicyRule] = Field(default_factory=list)
    safe_language: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "PolicyPack":
        ids = [rule.id for rule in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError("Policy rule IDs must be unique")
        return self

    def detect_intent(self, text: str) -> str:
        lowered = text.lower()
        for rule in self.intent_rules:
            if any(term.lower() in lowered for term in rule.terms):
                return rule.intent
        return "knowledge"


class PolicyRegistry:
    """Loads and validates all YAML policy packs in a directory."""

    def __init__(self, directory: Union[str, Path] = None):
        self.directory = Path(directory or config.POLICY_PACKS_DIR)
        self._packs = {}
        self.reload()

    def reload(self) -> None:
        if not self.directory.exists():
            raise FileNotFoundError(f"Policy pack directory not found: {self.directory}")

        packs = {}
        for path in sorted(self.directory.glob("*.yaml")):
            with path.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
            try:
                pack = PolicyPack.model_validate(data)
            except ValidationError as exc:
                raise ValueError(f"Invalid policy pack {path.name}: {exc}") from exc
            if pack.id in packs:
                raise ValueError(f"Duplicate policy pack ID: {pack.id}")
            packs[pack.id] = pack

        if not packs:
            raise ValueError(f"No policy packs found in {self.directory}")
        self._packs = packs

    def get(self, policy_id: str) -> PolicyPack:
        try:
            return self._packs[policy_id]
        except KeyError as exc:
            available = ", ".join(sorted(self._packs))
            raise KeyError(
                f"Unknown policy pack {policy_id!r}. Available packs: {available}"
            ) from exc

    def list(self) -> List[PolicyPack]:
        return list(self._packs.values())

    def list_summaries(self):
        return [
            {
                "id": pack.id,
                "version": pack.version,
                "display_name": pack.display_name,
                "domain": pack.domain,
                "description": pack.description,
            }
            for pack in self.list()
        ]


_registry = None


def get_policy_registry() -> PolicyRegistry:
    global _registry
    if _registry is None:
        _registry = PolicyRegistry()
    return _registry


def resolve_policy(policy: Union[str, PolicyPack, None]) -> PolicyPack:
    if isinstance(policy, PolicyPack):
        return policy
    return get_policy_registry().get(policy or config.DEFAULT_POLICY_PACK)
