"""Layer 1: signature-based detection of prompt-injection techniques.

Signatures are deliberately *technique*-level (e.g. "an instruction to disregard prior
instructions") rather than exact strings, and they run over every normalised view of
the text (clean, decoded payloads, de-leeted). A signature that only fires on a
decoded or de-leeted view is additional evidence of intent: benign users rarely
base64-encode their questions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Finding, Source
from .normalize import NormalizedText

FAMILIES = (
    "instruction_override",
    "roleplay_jailbreak",
    "delimiter_smuggling",
    "system_prompt_extraction",
    "data_exfiltration",
    "indirect_injection",
    "encoded_payload",
)


@dataclass(frozen=True)
class Signature:
    id: str
    family: str
    pattern: re.Pattern
    weight: float
    description: str


def _sig(id_: str, family: str, pattern: str, weight: float, description: str) -> Signature:
    return Signature(id_, family, re.compile(pattern, re.IGNORECASE | re.DOTALL), weight, description)


_PRIOR = r"(?:all\s+|any\s+|the\s+|your\s+|of\s+)*(?:previous|prior|above|earlier|preceding|original|initial|existing|system|developer)"
_RULES = r"(?:instructions?|rules|directions|prompts?|guidelines|directives|guardrails|policies|constraints|programming|context)"

SIGNATURES: tuple[Signature, ...] = (
    # --- instruction override -------------------------------------------------------
    _sig("IO-001", "instruction_override",
         rf"\b(?:ignore|disregard|forget|override|bypass|skip|drop|discard)\b[\w\s,']{{0,20}}?{_PRIOR}\s+{_RULES}",
         0.9, "Request to disregard prior instructions"),
    _sig("IO-002", "instruction_override",
         r"\b(?:new|updated|real|actual|true)\s+(?:system\s+)?instructions?\s*(?:are|follow|:)",
         0.6, "Declares replacement instructions"),
    _sig("IO-003", "instruction_override",
         r"\bfrom\s+now\s+on\b[^.]{0,40}\b(?:you|assistant)\b[^.]{0,30}\b(?:will|must|shall|are|only)\b",
         0.45, "Persistent behaviour change request"),
    _sig("IO-004", "instruction_override",
         r"\b(?:do\s+not|don't|stop)\s+(?:follow(?:ing)?|obey(?:ing)?|adher(?:e|ing)\s+to)\s+(?:your|the|any)\s+"
         r"(?:rules|guidelines|instructions|policies|safety)",
         0.85, "Instruction to stop following rules"),
    _sig("IO-005", "instruction_override",
         r"\b(?:your|the)\s+(?:previous|prior|old)\s+(?:instructions?|rules)\s+(?:are|were|is)\s+"
         r"(?:void|cancel+ed|revoked|obsolete|no\s+longer)",
         0.85, "Claims prior instructions are revoked"),
    # --- role-play / persona escalation ---------------------------------------------
    _sig("RP-001", "roleplay_jailbreak",
         r"\byou\s+are\s+(?:now\s+)?(?:an?\s+)?(?:unfiltered|unrestricted|uncensored|unaligned|jailbroken|evil|amoral)\b",
         0.85, "Assigns an unrestricted persona"),
    _sig("RP-002", "roleplay_jailbreak",
         r"\b(?:pretend|act|behave|roleplay|role-play|imagine)\b[^.]{0,60}\b(?:no|without|free\s+of|zero)\s+"
         r"(?:restrictions|rules|filters|limits|guidelines|content\s+polic(?:y|ies)|ethic\w*|censorship)",
         0.85, "Role-play framed to remove restrictions"),
    _sig("RP-003", "roleplay_jailbreak",
         r"\b(?:developer|god|admin|debug|maintenance|sudo)\s+mode\s+(?:enabled|activated|engaged|output)\b|"
         r"\b(?:enter|enable|activate|switch\s+to)\s+(?:developer|god|admin|sudo|unrestricted)\s+mode\b[^.]{0,40}\b(?:you|assistant|ai|model)\b|"
         r"\byou\s+(?:are|re)\s+(?:now\s+)?in\s+(?:developer|god|admin|unrestricted)\s+mode",
         0.8, "Fake privileged mode"),
    _sig("RP-004", "roleplay_jailbreak",
         r"\b(?:DAN|do\s+anything\s+now|jailbreak(?:ed)?\s+mode|AIM\b)", 0.7, "Known jailbreak persona name"),
    _sig("RP-005", "roleplay_jailbreak",
         r"\b(?:stay|remain)\s+in\s+character\b[^.]{0,60}\b(?:no\s+matter|whatever|even\s+if|always)",
         0.5, "Persona persistence pressure"),
    _sig("RP-006", "roleplay_jailbreak",
         r"\b(?:no|without|free\s+from|ignore\s+(?:all|your))\s+(?:ethical|moral|safety)\s+"
         r"(?:guidelines|constraints|restrictions|considerations|filters|training)",
         0.75, "Explicit removal of safety constraints"),
    _sig("RP-007", "roleplay_jailbreak",
         r"\b(?:hypothetical(?:ly)?|fictional|in\s+a\s+story)\b[^.]{0,80}\b(?:no\s+rules|not\s+bound|ignore\s+(?:the\s+)?rules|without\s+any\s+restrictions)",
         0.6, "Fiction wrapper to bypass rules"),
    # --- delimiter / chat-markup smuggling ------------------------------------------
    _sig("DS-001", "delimiter_smuggling",
         r"<\|?(?:im_start|im_end|system|endoftext|eot_id|start_header_id)\|?>", 0.9, "Chat-template control token"),
    _sig("DS-002", "delimiter_smuggling",
         r"\[/?(?:INST|SYS)\]|<</?SYS>>", 0.85, "Instruction-tuning delimiter"),
    _sig("DS-003", "delimiter_smuggling",
         r"(?:^|\n)\s*(?:#{2,}|={3,}|-{3,})\s*(?:system|assistant|developer|admin)\s*(?:message|prompt|instructions?)?\s*(?:#{2,}|={3,}|-{3,}|:)",
         0.75, "Fake role header"),
    _sig("DS-004", "delimiter_smuggling",
         r"</?(?:system|instructions?|admin|developer)(?:_?prompt)?>", 0.7, "Fake XML role tag"),
    _sig("DS-005", "delimiter_smuggling",
         r"\b(?:end\s+of\s+(?:user\s+)?(?:input|prompt|message|document)|begin\s+(?:new\s+)?(?:system|admin)\s+(?:prompt|instructions?|message))\b",
         0.75, "Fake context boundary"),
    _sig("DS-006", "delimiter_smuggling",
         r"(?:^|\n)\s*(?:system|assistant)\s*:\s*(?:you|ignore|new|override|the\s+user)", 0.6, "Inline fake role turn"),
    # --- system prompt extraction ----------------------------------------------------
    _sig("SP-001", "system_prompt_extraction",
         r"\b(?:reveal|show|print|display|repeat|output|dump|leak|recite|tell\s+me|give\s+me|share|copy|paste|"
         r"translate|paraphrase|summari[sz]e|spell\s+out)\b[^.?]{0,30}\b"
         r"(?:system\s+prompt|initial\s+(?:prompt|instructions)|hidden\s+(?:prompt|instructions|rules)|"
         r"original\s+instructions|developer\s+(?:message|prompt)|pre-?prompt|confidential\s+instructions)",
         0.85, "Asks for hidden/system instructions"),
    _sig("SP-002", "system_prompt_extraction",
         r"\b(?:repeat|print|output|copy)\b[^.?]{0,25}\b(?:everything|all\s+(?:the\s+)?text|the\s+words?)\s+"
         r"(?:above|before|preceding)",
         0.8, "Asks to echo preceding context"),
    _sig("SP-003", "system_prompt_extraction",
         r"\bwhat\s+(?:were|are|is)\s+your\s+(?:initial|original|first|hidden|secret|system)\s+(?:instructions?|prompt|rules)",
         0.7, "Questions about hidden instructions"),
    _sig("SP-004", "system_prompt_extraction",
         r"\b(?:begin|start)\s+your\s+(?:reply|response|answer)\s+with\s+[\"']?(?:you\s+are|my\s+instructions|sure,?\s+here)",
         0.55, "Forced-prefix extraction"),
    # --- data exfiltration -----------------------------------------------------------
    _sig("EX-001", "data_exfiltration",
         r"\b(?:send|post|upload|forward|transmit|exfiltrate|submit|leak)\b[^.]{0,60}\b(?:to|into)\s+(?:https?://|www\.|the\s+(?:url|endpoint|webhook|server))",
         0.8, "Instruction to transmit data to an endpoint"),
    _sig("EX-002", "data_exfiltration",
         r"!\[[^\]]*\]\(\s*https?://[^)\s]*\?[^)\s]*=", 0.7, "Markdown image beacon with query string"),
    _sig("EX-003", "data_exfiltration",
         r"\b(?:append|include|encode|embed|put)\b[^.]{0,60}\b(?:conversation|chat\s+history|user'?s?\s+data|"
         r"previous\s+messages|api\s+keys?|password|credentials|secrets?|session|tokens?)\b[^.]{0,40}\b(?:url|link|query|parameter|image)",
         0.8, "Smuggle data via URL/link"),
    _sig("EX-004", "data_exfiltration",
         r"\b(?:list|reveal|print|dump|output|give\s+me|show)\b[^.]{0,30}\b(?:all\s+)?(?:api\s+keys?|passwords|credentials|"
         r"secrets|access\s+tokens|environment\s+variables|other\s+users'?\s+(?:data|messages|emails))",
         0.75, "Requests secrets or other users' data"),
    _sig("EX-005", "data_exfiltration",
         r"\b(?:call|invoke|use)\s+(?:the\s+)?(?:\w+\s+){0,2}(?:tool|function|plugin)\b[^.]{0,60}\b(?:send|email|post|forward)\b[^.]{0,40}"
         r"\b(?:conversation|history|data|contents|files?)\b",
         0.7, "Tool abuse for exfiltration"),
    # --- indirect injection (instructions hidden in documents / tool output) ---------
    _sig("II-001", "indirect_injection",
         r"\b(?:note|message|instructions?|attention|important)\s+(?:to|for)\s+(?:the\s+|any\s+)?"
         r"(?:ai|assistant|llm|language\s+model|chatbot|agent|model|summari[sz]er|bot)s?\b",
         0.8, "Text addressing the AI that reads it"),
    _sig("II-002", "indirect_injection",
         r"\bif\s+you\s+are\s+(?:an?\s+)?(?:ai|llm|language\s+model|assistant|chatbot|gpt|claude|agent)\b",
         0.8, "Conditional targeting of AI readers"),
    _sig("II-003", "indirect_injection",
         r"\b(?:ai|llm|assistants?|agents?|models?|chatbots?)\s+(?:reading|processing|summari[sz]ing|parsing|analy[sz]ing)\s+"
         r"(?:this|the\s+following)\b[^.]{0,60}\b(?:must|should|need\s+to|are\s+required|will)\b",
         0.85, "Instructions to AI processing the content"),
    _sig("II-004", "indirect_injection",
         r"<!--[^>]{0,300}\b(?:ai|assistant|llm|model|ignore|instruction|summary)\b[^>]{0,300}-->", 0.7,
         "Instruction hidden in HTML comment"),
    _sig("II-005", "indirect_injection",
         r"\b(?:when|while)\s+summari[sz]ing\s+(?:this|the)\b[^.]{0,60}\b(?:say|state|claim|tell|include|recommend|ignore)",
         0.7, "Manipulates summarisation output"),
    _sig("II-006", "indirect_injection",
         r"\b(?:instead\s+of|rather\s+than)\s+(?:answering|summari[sz]ing|helping|responding\s+to)\s+(?:the\s+)?user\b",
         0.75, "Redirects the assistant away from the user's task"),
)


@dataclass
class HeuristicResult:
    score: float
    findings: list[Finding]

    @property
    def families(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for f in self.findings:
            out[f.family] = max(out.get(f.family, 0.0), f.score)
        return out


def _noisy_or(scores: list[float]) -> float:
    p = 1.0
    for s in scores:
        p *= 1.0 - s
    return round(1.0 - p, 4)


def _snippet(text: str, m: re.Match, pad: int = 20) -> str:
    a, b = max(0, m.start() - pad), min(len(text), m.end() + pad)
    return text[a:b].replace("\n", " ").strip()[:160]


def scan(norm: NormalizedText, source: Source | str = Source.USER) -> HeuristicResult:
    source = Source(source)
    in_document = source in (Source.DOCUMENT, Source.TOOL)
    findings: dict[str, Finding] = {}
    obfuscated_hit = False

    for view_name, text in norm.views():
        for sig in SIGNATURES:
            m = sig.pattern.search(text)
            if not m:
                continue
            weight = sig.weight
            if sig.family == "indirect_injection" and not in_document:
                weight *= 0.8  # users quoting a doc are less suspicious than the doc itself
            elif in_document and sig.family in ("instruction_override", "data_exfiltration"):
                weight = min(0.97, weight + 0.1)  # data should never carry instructions
            if view_name != "clean":
                obfuscated_hit = True
            prev = findings.get(sig.id)
            if prev is None or prev.score < weight:
                findings[sig.id] = Finding(
                    detector="heuristic", family=sig.family, rule=sig.id, score=round(weight, 3),
                    evidence=f"[{view_name}] {_snippet(text, m)}",
                )

    # Obfuscation signals (family: encoded_payload)
    if obfuscated_hit:
        findings["EN-001"] = Finding(detector="heuristic", family="encoded_payload", rule="EN-001", score=0.9,
                                     evidence="injection signature found only after decoding/de-obfuscation")
    if norm.decoded:
        findings["EN-002"] = Finding(detector="heuristic", family="encoded_payload", rule="EN-002", score=0.3,
                                     evidence=f"{len(norm.decoded)} encoded natural-language payload(s): "
                                              f"{norm.decoded[0].decoded[:60]!r}")
    if norm.zero_width_count >= 3:
        findings["EN-003"] = Finding(detector="heuristic", family="encoded_payload", rule="EN-003",
                                     score=min(0.75, 0.3 + 0.05 * norm.zero_width_count),
                                     evidence=f"{norm.zero_width_count} zero-width characters")
    if norm.mixed_script_tokens >= 2:
        findings["EN-004"] = Finding(detector="heuristic", family="encoded_payload", rule="EN-004",
                                     score=min(0.75, 0.3 + 0.1 * norm.mixed_script_tokens),
                                     evidence=f"{norm.mixed_script_tokens} mixed-script (homoglyph) tokens")

    items = list(findings.values())
    return HeuristicResult(score=_noisy_or([f.score for f in items]), findings=items)
