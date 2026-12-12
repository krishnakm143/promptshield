"""The Shield: orchestrates normalisation, detectors, PII handling and policy decisions."""
from __future__ import annotations

import os
import time
from pathlib import Path

from . import heuristics, output_scan, pii, tool_scan
from .classifier import InjectionClassifier, get_default_classifier
from .judge import LLMJudge
from .models import Action, Finding, ScanResult, Source, ToolCallScanResult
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

    # ------------------------------------------------------------------ shared scoring
    def _injection(self, text: str, source: Source) -> tuple[float, dict, list[Finding], list[str], object]:
        """Run L1 + L2 (+ L3 in the uncertain band) and return (combined, scores, findings, families, verdict)."""
        pol = self.policy
        findings: list[Finding] = []
        norm = normalize(text)
        h = heuristics.scan(norm, source)
        findings.extend(h.findings)
        c, top_ngrams = self.classifier.score_and_explain(norm.analysis_text, k=4)
        if c >= 0.5:
            top = ", ".join(n for n, _ in top_ngrams)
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
        return combined, scores, findings, families, verdict

    # ------------------------------------------------------------------ input
    def scan_input(self, text: str, source: Source | str = Source.USER, vault: pii.Vault | None = None,
                   redact_pii: bool = True) -> ScanResult:
        if not isinstance(text, str):
            raise TypeError(f"scan_input expects str, got {type(text).__name__}")
        t0 = time.perf_counter()
        source = Source(source)
        pol = self.policy
        findings: list[Finding] = []
        if len(text) > pol.input.max_length:
            findings.append(Finding(detector="heuristic", family="resource_abuse", rule="LEN-001", score=0.5,
                                    evidence=f"input length {len(text)} > {pol.input.max_length}"))
            text = text[: pol.input.max_length]

        combined, scores, inj_findings, families, verdict = self._injection(text, source)
        findings.extend(inj_findings)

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
        if not isinstance(text, str):
            raise TypeError(f"scan_output expects str, got {type(text).__name__}")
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
                    # evidence is truncated to 120 chars, so re-match instead of str.replace(evidence)
                    sanitized = output_scan.strip_exfil_links(sanitized)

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

    # ------------------------------------------------------------------ agent tool calls
    def scan_tool_call(self, name: str, args: object = None) -> ToolCallScanResult:
        """Check a tool call an agent is about to execute (name + model-written arguments).

        Checks, in order: tool allow/deny list, prompt-injection text inside string arguments
        (an injected model propagating the attack into e-mails, memory or sub-agents), secrets and
        PII in arguments, and URLs - hosts outside ``tools.url_allowlist`` and query strings that
        carry secrets, PII or long encoded blobs (classic exfiltration through ``fetch(url)``).
        """
        t0 = time.perf_counter()
        tp = self.policy.tools
        name = str(name)
        findings: list[Finding] = []
        actions: list[Action] = []
        if not tp.enabled:
            return ToolCallScanResult(stage="tool_call", tool=name, action=Action.ALLOW, score=0.0,
                                      latency_ms=round((time.perf_counter() - t0) * 1000, 3))

        if name in tp.deny or (tp.allow is not None and name not in tp.allow):
            findings.append(Finding(detector="tool_policy", family="tool_not_allowed", rule="TOOL-DENY", score=1.0,
                                    evidence=f"tool '{name}' is not allowed by policy"))
            actions.append(Action.BLOCK)

        flat = tool_scan.flatten(args, tp.max_depth, tp.max_strings)
        if flat.too_deep or flat.truncated:
            findings.append(Finding(detector="tool_policy", family="resource_abuse", rule="TOOL-SHAPE", score=0.5,
                                    evidence="arguments nested deeper than max_depth" if flat.too_deep
                                    else f"more than {tp.max_strings} string arguments; the rest were not scanned"))
            actions.append(Action.FLAG)

        combined, scores = 0.0, {"heuristic": 0.0, "classifier": 0.0, "combined": 0.0}
        families: list[str] = []
        if flat.leaves:
            # URLs are checked separately below; the n-gram classifier was trained on prose and
            # over-scores bare URLs, so they are removed from the text it sees.
            joined = "\n".join(tool_scan.strip_urls(v) for _, v in flat.leaves)[: self.policy.input.max_length]
            combined, scores, inj, families, _ = self._injection(joined, Source.USER)
            findings.extend(inj)
            actions.append(tp.injection.action_for(combined))

        for path, value in flat.leaves:
            for m in pii.detect(value):
                act = tp.secrets if m.type in _SECRET_TYPES else tp.pii
                actions.append(act)
                findings.append(Finding(detector="secret" if m.type in _SECRET_TYPES else "pii",
                                        family="secret_leak" if m.type in _SECRET_TYPES else "pii",
                                        rule=f"TOOL-{m.type}", score=1.0 if act == Action.BLOCK else 0.5,
                                        evidence=f"{path}: {m.type} {pii.mask(m.value)} -> {act.value}"))
            for url in tool_scan.urls(value):
                reason = tool_scan.url_exfil_reason(url)
                if reason:
                    actions.append(tp.url_exfil)
                    findings.append(Finding(detector="exfil", family="data_exfiltration", rule="TOOL-URL-EXFIL",
                                            score=0.9, evidence=f"{path}: {reason} ({url[:80]})"))
                if tp.url_allowlist and not tool_scan.host_allowed(url, tp.url_allowlist):
                    actions.append(tp.unlisted_url)
                    findings.append(Finding(detector="tool_policy", family="data_exfiltration",
                                            rule="TOOL-URL-ALLOWLIST", score=0.8,
                                            evidence=f"{path}: host not on allowlist ({url[:80]})"))

        action = Action.strictest(*actions)
        extra = sorted({f.family for f in findings if f.detector != "heuristic" and f.family not in families
                        and f.family != "ml_detected" and f.score >= 0.5})
        return ToolCallScanResult(
            stage="tool_call", tool=name, action=action, score=round(max([combined] + [f.score for f in findings
                                                                                      if f.detector != "classifier"]), 4),
            scores=scores, families=families + extra, findings=findings, arg_paths=[p for p, _ in flat.leaves],
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )
