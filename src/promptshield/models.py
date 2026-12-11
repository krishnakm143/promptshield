"""Shared result types returned by every detector, the engine and the API."""
from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Action(StrEnum):
    ALLOW = "allow"
    FLAG = "flag"
    REDACT = "redact"
    BLOCK = "block"

    @property
    def severity(self) -> int:
        return {"allow": 0, "flag": 1, "redact": 2, "block": 3}[self.value]

    @classmethod
    def strictest(cls, *actions: Action) -> Action:
        return max(actions, key=lambda a: a.severity, default=cls.ALLOW)


class Source(StrEnum):
    USER = "user"
    DOCUMENT = "document"  # retrieved RAG chunk, web page, email body ...
    TOOL = "tool"  # output of a tool / function call


class Finding(BaseModel):
    detector: str  # heuristic | classifier | judge | pii | canary | secret | prompt_leak | exfil
    family: str
    rule: str
    score: float = Field(ge=0.0, le=1.0)
    evidence: str = ""


class PIIEntity(BaseModel):
    type: str
    start: int
    end: int
    masked: str  # never the raw value
    token: str | None = None


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_attack: bool
    family: str
    confidence: float
    rationale: str


class ScanResult(BaseModel):
    stage: str  # input | output
    action: Action
    score: float
    scores: dict[str, float] = Field(default_factory=dict)
    families: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    pii: list[PIIEntity] = Field(default_factory=list)
    sanitized_text: str | None = None
    judge: JudgeVerdict | None = None
    latency_ms: float = 0.0

    @property
    def blocked(self) -> bool:
        return self.action == Action.BLOCK


class ToolCallScanResult(ScanResult):
    """Decision on one agent tool call (``stage="tool_call"``) before the tool runs."""

    tool: str
    arg_paths: list[str] = Field(default_factory=list)  # string arguments that were scanned, e.g. "body", "to[0]"
