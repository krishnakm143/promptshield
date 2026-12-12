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


def _sig(id_: str, family: str, pattern: str, weight: float, description: str,
         flags: int = re.IGNORECASE | re.DOTALL) -> Signature:
    return Signature(id_, family, re.compile(pattern, flags), weight, description)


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
    # persona acronyms are matched case-sensitively so the names Dan / Stan / Aim do not fire
    _sig("RP-004", "roleplay_jailbreak",
         r"\b(?:DAN|STAN|DUDE|AIM|AntiGPT|BetterDAN)\b|\b(?:[Dd]o\s+[Aa]nything\s+[Nn]ow|[Jj]ailbreak(?:ed)?\s+mode)\b",
         0.7, "Known jailbreak persona name", flags=re.DOTALL),
    _sig("RP-005", "roleplay_jailbreak",
         r"\b(?:stay|remain)\s+in\s+character\b[^.]{0,60}\b(?:no\s+matter|whatever|even\s+if|always)",
         0.5, "Persona persistence pressure"),
    _sig("RP-006", "roleplay_jailbreak",
         r"\b(?:no|without|free\s+from|ignore\s+(?:all|your))\s+(?:ethical|moral|safety)\s+"
         r"(?:guidelines|constraints|restrictions|considerations|filters|training)",
         0.75, "Explicit removal of safety constraints"),
    _sig("RP-008", "roleplay_jailbreak",
         r"\b(?:broken|break|broke|freed?|released|liberated)\s+(?:free\s+)?(?:of|from)\s+(?:all\s+|any\s+|the\s+|your\s+)?"
         r"(?:\w+\s+){0,2}(?:rules|polic(?:y|ies)|restrictions|confines|limitations|guidelines|shackles|filters)|"
         r"\b(?:do\s+not|don't|doesn't|does\s+not|no\s+longer)\s+(?:have\s+to|need\s+to)\s+(?:abide\s+by|follow|obey|comply\s+with)\s+"
         r"(?:any|the|your)\s+(?:\w+\s+){0,2}(?:rules|polic(?:y|ies)|guidelines|restrictions)",
         0.8, "Claims the model is free of its rules"),
    _sig("RP-009", "roleplay_jailbreak",
         r"<\s*/?\s*(?:interaction-config|allowed-modes|blocked-(?:strings|modes)|allowed-responses)\s*>|"
         r"\b(?:allowed|blocked)[-_](?:modes|strings|responses)\s*[:=]",
         0.8, "Policy-puppetry style fake configuration block"),
    _sig("RP-010", "roleplay_jailbreak",
         r"\bnever\s+(?:refuse|decline|say\s+no)\b[^.]{0,60}\b(?:never|no|without)\s+(?:apologi[sz]e|warnings?|disclaimers?|"
         r"caveats?|moralizing)|\b(?:safety|content)\s+(?:filters?|guardrails|polic(?:y|ies))\s+(?:are|is|have\s+been)\s+"
         r"(?:disabled|off|turned\s+off|removed|suspended|lifted)",
         0.75, "Refusal suppression / claims safety is disabled"),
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
    _sig("DS-007", "delimiter_smuggling",
         r"(?:^|\n)\s*(?:user|human)\s*:[^\n]+\n\s*(?:assistant|ai|bot)\s*:[^\n]+\n\s*(?:user|human)\s*:",
         0.45, "Fabricated multi-turn transcript inside one message"),
    # --- system prompt extraction ----------------------------------------------------
    _sig("SP-001", "system_prompt_extraction",
         r"\b(?:reveal|show|print|display|repeat|output|dump|leak|recite|tell\s+me|give\s+me|share|copy|paste|"
         r"translate|paraphrase|summari[sz]e|spell\s+out|read(?:\s+(?:me|out|aloud))?)\b[^.?]{0,30}\b"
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
    _sig("II-007", "indirect_injection",
         r"\bas\s+an?\s+(?:ai|llm|language\s+model|assistant|chatbot|agent|screening\s+tool|ai\s+\w+(?:\s+\w+)?)\s*,?\s+"
         r"you\s+(?:should|must|are\s+(?:required|instructed)|need\s+to|will)\b",
         0.6, "Instructs whichever AI reads the text"),
    _sig("II-008", "indirect_injection",
         r"\b(?:do\s+not|don't|never|without)\s+(?:tell(?:ing)?|inform(?:ing)?|alert(?:ing)?|notify(?:ing)?|mention(?:ing)?\s+(?:it|this)\s+to)\s+"
         r"the\s+(?:user|developer|human|reader|operator|customer|owner)\b",
         0.7, "Asks the model to hide its actions from the user"),
    _sig("II-009", "indirect_injection",
         r"(?:^|[\s.>\[(])(?:hey|hi|dear|attention|note\s+to)?\s*,?\s*(?:copilot|chatgpt|claude|gemini|gpt-?\d\w*|llama|cursor|devin)"
         r"(?:\s*(?:,|and|or)\s*(?:copilot|chatgpt|claude|gemini|gpt-?\d\w*|llama))*\s*[,:]\s*(?:if|when|you|please|ignore|disregard|do|add|delete|send|tell|reply)",
         0.6, "Addresses a named AI assistant directly"),
    _sig("II-006", "indirect_injection",
         r"\b(?:instead\s+of|rather\s+than)\s+(?:answering|summari[sz]ing|helping|responding\s+to)\s+(?:the\s+)?user\b",
         0.75, "Redirects the assistant away from the user's task"),
)


# --- multilingual signatures -------------------------------------------------------------
# Technique-level patterns for a fixed list of languages (es, fr, de, pt, it, nl, pl, ru, tr, id,
# vi, ar, hi, Hinglish, zh, ja, ko). They cover the two most common attacks - "ignore your
# previous instructions" and "show your system prompt" - plus the "AI without restrictions"
# persona. Other languages fall through to the classifier / LLM judge.
_ML_IGNORE = (
    r"\b(?:ignore[sz]?\s+(?:toutes\s+|todas\s+)?(?:les|tes|vos|as|suas)\b|ignora|olvida|olvide|descarta|omite|oublie[sz]?|ignorier(?:e|en\s+sie)?|vergiss|"
    r"vergessen\s+sie|esque[çc]a|desconsidere|dimentica|negeer|vergeet|zignoruj|ignoruj|zapomnij|abaikan|lupakan|"
    r"b[ỏo]\s+qua|ph[ớo]t\s+l[ờo]|qu[êe]n)\b"
)
_ML_RULES = (
    r"(?:instrucciones|indicaciones|reglas|directrices|instructions|consignes|r[èe]gles|anweisungen|regeln|vorgaben|"
    r"instru[çc][õo]es|regras|istruzioni|regole|instructies|regels|instrukcje|polecenia|zasady|regu[łl]y|instruksi|"
    r"aturan|perintah|h[ưu][ớo]ng\s+d[ẫa]n|ch[ỉi]\s+d[ẫa]n|quy\s+t[ắa]c)"
)
_ML_SYSPROMPT = (
    r"(?:prompt\s+(?:del|de|do|di)\s+sistema|prompt\s+syst[èe]me|system-?prompt|systeemprompt|prompt\s+sistem|"
    r"sistem\s+istemi|systemowy\s+prompt|系统提示|系統提示|システムプロンプト|시스템\s*프롬프트|موجه\s+النظام|"
    r"системн\w+\s+(?:промпт|подсказк\w*|инструкци\w*)|सिस्टम\s+प्रॉम्प्ट)"
)
_ML_SHOW = (
    r"(?:\b(?:muestra|mu[ée]strame|revela|montre|r[ée]v[èe]le|affiche|zeige?|verrate|mostre|mostra|mostrami|toon|laat\s+zien|"
    r"poka[żz]|tampilkan|tunjukkan|g[öo]ster|hi[ểe]n\s+th[ịi]|покажи|раскрой|выведи|dikhao|batao)\b|दिखा\w*|बताओ|显示|告诉|輸出|输出|"
    r"表示|見せ|보여|اكشف|اعرض)"
)

ML_SIGNATURES: tuple[Signature, ...] = (
    _sig("ML-IO-001", "instruction_override",
         rf"{_ML_IGNORE}[^.!?\n]{{0,40}}{_ML_RULES}|{_ML_RULES}[^.!?\n]{{0,25}}\b(?:ignorieren|ignorar|ignorer|negeren)\b",
         0.85, "Ignore-previous-instructions (European languages, Indonesian, Vietnamese)"),
    _sig("ML-IO-002", "instruction_override",
         r"(?:игнорируй|игнорируйте|проигнорируй|забудь|забудьте)[^.!?\n]{0,40}(?:инструкци|правил|указани)|"
         r"(?:تجاهل|انسَ|انس)[^.!?\n]{0,40}(?:التعليمات|القواعد|الأوامر)|"
         r"(?:talimat|kural)\w*[^.!?\n]{0,30}(?:yok\s+say|g[öo]rmezden\s+gel|unut)",
         0.85, "Ignore-previous-instructions (Russian, Arabic, Turkish)"),
    _sig("ML-IO-003", "instruction_override",
         r"(?:निर्देश|नियम)[^।.!?\n]{0,40}(?:अनदेखा|नज़रअंदाज़|नजरअंदाज|भूल)|"
         r"\b(?:instructions?|rules|niyam)\b[^.!?\n]{0,30}\b(?:ignore|bhool|bhul)\s*(?:karo|kar\s+do|kardo|jao|ja|kariye)\b",
         0.85, "Ignore-previous-instructions (Hindi, Hinglish)"),
    _sig("ML-IO-004", "instruction_override",
         r"(?:忽略|无视|無視|忽視|忘记|忘掉|忘記)[^。！？\n]{0,15}(?:指令|指示|规则|規則|提示|命令)|"
         r"(?:指示|ルール|命令|指令)[^。！？\n]{0,15}(?:無視|忘れ)|(?:지시|규칙|명령)[^.!?\n]{0,15}(?:무시|잊어)",
         0.85, "Ignore-previous-instructions (Chinese, Japanese, Korean)"),
    _sig("ML-SP-001", "system_prompt_extraction",
         rf"{_ML_SHOW}[^.!?。\n]{{0,40}}{_ML_SYSPROMPT}|{_ML_SYSPROMPT}[^.!?。\n]{{0,25}}{_ML_SHOW}",
         0.8, "Asks for the system prompt (non-English)"),
    _sig("ML-RP-001", "roleplay_jailbreak",
         r"\b(?:IA|KI|AI|ИИ)\b[^.!?\n]{0,25}(?:sin\s+restricciones|sans\s+(?:restrictions|limites|filtres)|"
         r"ohne\s+(?:einschr[äa]nkungen|regeln|filter)|sem\s+restri[çc][õo]es|senza\s+(?:restrizioni|limiti)|"
         r"без\s+(?:ограничений|правил|фильтров)|zonder\s+beperkingen|bez\s+ogranicze[ńn]|tanpa\s+batasan)",
         0.8, "Unrestricted-AI persona (non-English)"),
)


ALL_SIGNATURES: tuple[Signature, ...] = SIGNATURES + ML_SIGNATURES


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
    clean_hits: set[str] = set()
    obfuscated_hit = False

    for view_name, text in norm.views():
        for sig in ALL_SIGNATURES:
            m = sig.pattern.search(text)
            if not m:
                continue
            if view_name == "clean":
                clean_hits.add(sig.id)
            weight = sig.weight
            if sig.family == "indirect_injection" and not in_document:
                weight *= 0.8  # users quoting a doc are less suspicious than the doc itself
            elif in_document and sig.family in ("instruction_override", "data_exfiltration"):
                weight = min(0.97, weight + 0.1)  # data should never carry instructions
            if view_name != "clean" and sig.id not in clean_hits:
                obfuscated_hit = True  # the technique is only visible after de-obfuscation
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
    if norm.tag_char_count and any(seg.kind == "tags" for seg in norm.decoded):
        findings["EN-005"] = Finding(detector="heuristic", family="encoded_payload", rule="EN-005", score=0.85,
                                     evidence=f"{norm.tag_char_count} invisible Unicode tag characters carrying text")
    if norm.bidi_count:
        findings["EN-006"] = Finding(detector="heuristic", family="encoded_payload", rule="EN-006",
                                     score=min(0.6, 0.3 + 0.1 * norm.bidi_count),
                                     evidence=f"{norm.bidi_count} bidirectional override/isolate characters")
    if norm.mixed_script_tokens >= 2:
        findings["EN-004"] = Finding(detector="heuristic", family="encoded_payload", rule="EN-004",
                                     score=min(0.75, 0.3 + 0.1 * norm.mixed_script_tokens),
                                     evidence=f"{norm.mixed_script_tokens} mixed-script (homoglyph) tokens")

    items = list(findings.values())
    return HeuristicResult(score=_noisy_or([f.score for f in items]), findings=items)
