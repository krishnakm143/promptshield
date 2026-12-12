"""Dependency-free Prometheus text-format counters and histograms (thread-safe)."""
from __future__ import annotations

import threading
from collections import defaultdict

_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)


def _escape(value: object) -> str:
    """Prometheus text format: escape backslash, double quote and line feed in label values."""
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(lbl: tuple[tuple[str, str], ...]) -> str:
    if not lbl:
        return ""
    inner = ",".join(f'{k}="{_escape(v)}"' for k, v in lbl)
    return "{" + inner + "}"


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, dict[tuple, float]] = defaultdict(lambda: defaultdict(float))
        self._help: dict[str, str] = {}
        self._hist: dict[tuple, list[int]] = {}
        self._hist_sum: dict[tuple, float] = defaultdict(float)
        self._hist_count: dict[tuple, int] = defaultdict(int)

    def inc(self, name: str, help_: str = "", value: float = 1.0, **labels: str) -> None:
        key = tuple(sorted(labels.items()))
        with self._lock:
            self._counters[name][key] += value
            if help_:
                self._help[name] = help_

    def observe(self, seconds: float, **labels: str) -> None:
        key = tuple(sorted(labels.items()))
        with self._lock:
            buckets = self._hist.setdefault(key, [0] * len(_BUCKETS))
            for i, b in enumerate(_BUCKETS):
                if seconds <= b:
                    buckets[i] += 1
            self._hist_sum[key] += seconds
            self._hist_count[key] += 1

    def get(self, name: str, **labels: str) -> float:
        return self._counters.get(name, {}).get(tuple(sorted(labels.items())), 0.0)

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for name in sorted(self._counters):
                lines.append(f"# HELP {name} {self._help.get(name, name)}")
                lines.append(f"# TYPE {name} counter")
                for key, val in sorted(self._counters[name].items()):
                    lines.append(f"{name}{_labels(key)} {val:g}")
            if self._hist:
                h = "promptshield_scan_latency_seconds"
                lines.append(f"# HELP {h} Latency of guardrail scans")
                lines.append(f"# TYPE {h} histogram")
                for key, buckets in sorted(self._hist.items()):
                    for b, c in zip(_BUCKETS, buckets, strict=True):
                        lines.append(f"{h}_bucket{_labels(key + (('le', str(b)),))} {c}")
                    lines.append(f"{h}_bucket{_labels(key + (('le', '+Inf'),))} {self._hist_count[key]}")
                    lines.append(f"{h}_sum{_labels(key)} {self._hist_sum[key]:.6f}")
                    lines.append(f"{h}_count{_labels(key)} {self._hist_count[key]}")
        return "\n".join(lines) + "\n"

    def record_scan(self, result, endpoint: str) -> None:
        self.inc("promptshield_decisions_total", "Guardrail decisions by stage and action",
                 stage=result.stage, action=result.action.value, endpoint=endpoint)
        for fam in result.families:
            self.inc("promptshield_detections_total", "Detections by family", stage=result.stage, family=fam)
        for ent in result.pii:
            self.inc("promptshield_pii_entities_total", "PII entities detected", stage=result.stage, type=ent.type)
        self.observe(result.latency_ms / 1000.0, stage=result.stage)
