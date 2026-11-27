"""Append-only JSONL audit log.

Raw prompts are never written: each record keeps a SHA-256 of the input (for
correlation / dedup), the decision, scores and findings, plus a short preview of the
*redacted* text. That keeps the log useful for incident response without turning it
into a second copy of users' PII.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

from . import pii
from .models import ScanResult


class AuditLog:
    def __init__(self, path: str | Path | None = None, preview_chars: int = 120):
        self.path = Path(path or os.getenv("PROMPTSHIELD_AUDIT_LOG", "logs/audit.jsonl"))
        self.preview_chars = preview_chars
        self._lock = threading.Lock()

    def write(self, request_id: str, endpoint: str, text: str, result: ScanResult, **extra) -> dict:
        preview = pii.redact(text[: self.preview_chars * 2], mode="mask").text[: self.preview_chars]
        record = {
            "ts": round(time.time(), 3),
            "request_id": request_id,
            "endpoint": endpoint,
            "stage": result.stage,
            "action": result.action.value,
            "score": result.score,
            "scores": result.scores,
            "families": result.families,
            "rules": sorted({f.rule for f in result.findings}),
            "pii_types": sorted({e.type for e in result.pii}),
            "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "preview": preview,
            "latency_ms": result.latency_ms,
            **extra,
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return record

    def tail(self, n: int = 20) -> list[dict]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()[-n:]
        return [json.loads(x) for x in lines if x.strip()]
