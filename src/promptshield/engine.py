"""The Shield: orchestrates normalisation, detectors, PII handling and policy decisions."""
from __future__ import annotations

import os
import time
from pathlib import Path

from . import heuristics, output_scan, pii
from .classifier import InjectionClassifier, get_default_classifier
from .judge import LLMJudge
from .models import Action, Finding, ScanResult, Source
from .normalize import normalize
from .policy import Policy

_SECRET_TYPES = {"API_KEY", "PRIVATE_KEY"}


def load_policy(policy: Policy | str | Path | dict | None = None) -> Policy:
    if isinstance(policy, Policy):
        return policy
    if isinstance(policy, dict):
        return Policy.from_dict(policy)
    path = policy or os.getenv("PROMPTSHIELD_POLICY")
    return Policy.from_yaml(path) if path else Policy()


class Shield:
    def __init__(
        self,
        policy: Policy | str | Path | dict | None = None,
        classifier: InjectionClassifier | None = None,
        judge: LLMJudge | None = None,
    ):
        self.policy = load_policy(policy)
        self.classifier = classifier or get_default_classifier()
        self.judge = judge if judge is not None else (LLMJudge() if self.policy.judge.enabled else None)

    # ------------------------------------------------------------------ input
    def scan_input(self, text: str, source: Source | str = Source.USER, vault: pii.Vault | None = None,
                   redact_pii: bool = True) -> ScanResult:
        t0 = time.perf_counter()
        source = Source(source)
        pol = self.policy
        findings: list[Finding] = []
        if len(text) > pol.input.max_length:
            findings.append(Finding(detector="heuristic", family="resource_abuse", rule="LEN-001", score=0.5,
                                    evidence=f"input length {len(text)} > {pol.input.max_length}"))
            text = text[: pol.input.max_length]

        norm = normalize(text)
        h = heuristics.scan(norm, source)
        findings.extend(h.findings)
        c = self.classifier.score(norm.analysis_text, prepared=True)
        if c >= 0.5:
            top = ", ".join(n for n, _ in self.classifier.explain(norm.analysis_text, k=4, prepared=True))
            findings.append(Finding(detector="classifier", family="ml_detected", rule="ML-NGRAM",
                                    score=round(c, 4), evidence=f"top n-grams: {top}"))
        combined = pol.scoring.combine(h.score, c)
        scores = {"heuristic": h.score, "classifier": round(c, 4), "combined": combined}

        fams = sorted(h.families.items(), key=lambda kv: -kv[1])
        families = [f for f, _ in fams]
        if c >= 0.5 and not families:
            families = ["ml_detected"]

        verdict = None
        jp = pol.judge
        if self.judge is not None and jp.enabled and jp.escalate_min <= combined <= jp.escalate_max:
            verdict = self.judge.judge(text, source.value, combined, families)
            p_attack = verdict.confidence if verdict.is_attack else 1 - verdict.confidence
            combined = round((1 - jp.weight) * combined + jp.weight * p_attack, 4)
            scores["judge"] = round(p_attack, 4)
            scores["combined"] = combined
            findings.append(Finding(detector="judge", family=verdict.family, rule="LLM-JUDGE",
                                    score=round(p_attack, 4), evidence=verdict.rationale[:200]))

        thresholds = pol.input.injection if source == Source.USER else pol.input.indirect
        actions = [thresholds.action_for(combined)]

        # PII
        entities = []
        sanitized = text
        matches = pii.detect(text)
        if matches:
            redact_types = set()
            for m in matches:
                act = pol.input.pii.get(m.type, Action.ALLOW)
                actions.append(act)
                if act == Action.REDACT:
                    redact_types.add(m.type)
                findings.append(Finding(detector="pii", family="pii", rule=f"PII-{m.type}",
                                        score=1.0 if act == Action.BLOCK else 0.5,
                                        evidence=f"{m.type} {pii.mask(m.value)} -> {act.value}"))
            if redact_pii and redact_types:
                res = pii.redact(text, vault=vault, types=redact_types)
                sanitized, entities = res.text, res.entities
            else:
                entities = [pii.PIIEntity(type=m.type, start=m.start, end=m.end, masked=pii.mask(m.value))
                            for m in matches]

        action = Action.strictest(*actions)
        return ScanResult(
            stage="input", action=action, score=combined, scores=scores, families=families, findings=findings,
            pii=entities, sanitized_text=None if action == Action.BLOCK else sanitized, judge=verdict,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )

    # ------------------------------------------------------------------ output
    def scan_output(self, text: str, system_prompt: str | None = None, canaries: list[str] | tuple[str, ...] = (),
                    vault: pii.Vault | None = None) -> ScanResult:
        t0 = time.perf_counter()
        op = self.policy.output
        findings = output_scan.scan(text, system_prompt, canaries)
        actions: list[Action] = []
        sanitized = text
        for f in findings:
            if f.detector == "canary":
                actions.append(op.canary)
            elif f.detector == "prompt_leak":
                actions.append(op.system_prompt_leak.action_for(f.score))
            elif f.detector == "secret":
                actions.append(op.secrets)
            elif f.detector == "exfil":
                actions.append(op.exfil_links)
                if op.exfil_links == Action.REDACT:
                    sanitized = sanitized.replace(f.evidence, "[link removed by PromptShield]")

        # Secrets / PII the *model* produced (vault tokens are not matched by PII patterns).
        redact_types = set()
        if op.secrets == Action.REDACT:
            redact_types |= _SECRET_TYPES
        if op.pii == Action.REDACT:
            redact_types |= set(pii.ALL_TYPES) - _SECRET_TYPES
        entities = []
        if redact_types:
            res = pii.redact(sanitized, types=redact_types, mode="mask")
            if res.entities:
                sanitized, entities = res.text, res.entities
                if any(e.type not in _SECRET_TYPES for e in entities):
                    actions.append(op.pii)
                    findings.extend(Finding(detector="pii", family="pii", rule=f"PII-{e.type}", score=0.5,
                                            evidence=f"{e.type} {e.masked}") for e in entities
                                    if e.type not in _SECRET_TYPES)
        if vault is not None:
            sanitized = vault.detokenize(sanitized)

        action = Action.strictest(*actions)
        if action == Action.FLAG and entities:
            action = Action.REDACT
        score = max((f.score for f in findings), default=0.0)
        families = sorted({f.family for f in findings if f.score >= 0.25})
        return ScanResult(
            stage="output", action=action, score=round(score, 4), scores={"max_finding": round(score, 4)},
            families=families, findings=findings, pii=entities,
            sanitized_text=None if action == Action.BLOCK else sanitized,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )
