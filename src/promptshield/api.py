"""FastAPI service: scanning endpoints + guarded reverse proxy + Prometheus metrics."""
from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import __version__, pii
from .audit import AuditLog
from .engine import Shield
from .metrics import Metrics
from .models import PIIEntity, ScanResult, Source
from .proxy import ChatRequest, ChatResponse, GuardedChat
from .upstream import Upstream
from .upstream import from_env as upstream_from_env


class InputScanRequest(BaseModel):
    text: str = Field(max_length=200_000)
    source: Source = Source.USER


class OutputScanRequest(BaseModel):
    text: str = Field(max_length=200_000)
    system_prompt: str | None = None
    canaries: list[str] = Field(default_factory=list)


class RedactRequest(BaseModel):
    text: str = Field(max_length=200_000)
    mode: str = Field("mask", pattern="^(mask|token)$")


class RedactResponse(BaseModel):
    text: str
    entities: list[PIIEntity]


def create_app(
    shield: Shield | None = None,
    upstream: Upstream | None = None,
    audit_path: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="PromptShield",
        version=__version__,
        description="Guardrail firewall for LLM apps: prompt-injection, jailbreak, PII and exfiltration defense.",
    )
    state: dict = {"shield": shield, "upstream": upstream or upstream_from_env()}
    metrics = Metrics()
    audit = AuditLog(audit_path)

    def get_shield() -> Shield:
        if state["shield"] is None:  # lazy: classifier trains/loads on first use, not at import
            state["shield"] = Shield()
        return state["shield"]

    def get_chat() -> GuardedChat:
        return GuardedChat(get_shield(), state["upstream"], audit=audit, metrics=metrics)

    app.state.metrics = metrics
    app.state.audit = audit

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        response = await call_next(request)
        metrics.inc("promptshield_http_requests_total", "HTTP requests by path and status",
                    path=request.url.path, status=str(response.status_code))
        return response

    @app.get("/health")
    def health() -> dict:
        s = get_shield()
        return {
            "status": "ok",
            "version": __version__,
            "policy": s.policy.name,
            "judge": s.judge.mode if s.judge else "disabled",
            "upstream": state["upstream"].name,
        }

    @app.post("/scan/input", response_model=ScanResult)
    def scan_input(req: InputScanRequest) -> ScanResult:
        res = get_shield().scan_input(req.text, req.source)
        metrics.record_scan(res, "/scan/input")
        audit.write(uuid.uuid4().hex[:16], "/scan/input", req.text, res, source=req.source.value)
        return res

    @app.post("/scan/output", response_model=ScanResult)
    def scan_output(req: OutputScanRequest) -> ScanResult:
        res = get_shield().scan_output(req.text, req.system_prompt, req.canaries)
        metrics.record_scan(res, "/scan/output")
        audit.write(uuid.uuid4().hex[:16], "/scan/output", req.text, res)
        return res

    @app.post("/pii/redact", response_model=RedactResponse)
    def redact(req: RedactRequest) -> RedactResponse:
        res = pii.redact(req.text, mode=req.mode)
        for e in res.entities:
            metrics.inc("promptshield_pii_entities_total", "PII entities detected", stage="redact", type=e.type)
        return RedactResponse(text=res.text, entities=res.entities)

    @app.post("/v1/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> JSONResponse:
        resp = get_chat().chat(req)
        metrics.inc("promptshield_chat_total", "Proxied chat requests by outcome",
                    outcome=f"blocked_{resp.blocked_stage}" if resp.blocked else "passed")
        return JSONResponse(resp.model_dump(mode="json"), headers={"X-PromptShield-Action": resp.action.value})

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus() -> PlainTextResponse:
        return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")

    return app


app = create_app()
