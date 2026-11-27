"""PII / secret detection with checksum validation and reversible tokenisation.

Regexes alone over-fire on any long digit run, so every numeric identifier is
validated: Luhn for card numbers, ISO 7064 mod-97 for IBANs, Verhoeff for Aadhaar,
structural rules for PAN. Matches are replaced with opaque tokens such as
``[[EMAIL_3f9a1c2b]]``; a per-request :class:`Vault` maps them back so the upstream LLM
never sees the raw value while the end user still gets a complete answer.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from .models import PIIEntity

# ---------------------------------------------------------------------------- checksums


def luhn_valid(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def iban_valid(iban: str) -> bool:
    s = re.sub(r"\s", "", iban).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", s):
        return False
    rearranged = s[4:] + s[:4]
    numeric = "".join(str(int(c, 36)) for c in rearranged)
    return int(numeric) % 97 == 1


_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(number: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(re.sub(r"\D", "", number))):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(number: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(re.sub(r"\D", "", number))):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def pan_valid(pan: str) -> bool:
    # 4th character encodes holder type (P=person, C=company, H=HUF, F=firm, ...)
    return bool(re.fullmatch(r"[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]", pan))


# ---------------------------------------------------------------------------- patterns


@dataclass(frozen=True)
class PIIPattern:
    type: str
    pattern: re.Pattern
    priority: int  # lower wins on overlap
    validator: object = None


_PATTERNS: tuple[PIIPattern, ...] = (
    PIIPattern("PRIVATE_KEY", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"), 0),
    PIIPattern("API_KEY", re.compile(
        r"\b(?:sk-ant-[A-Za-z0-9_-]{20,}|sk-(?:proj-)?[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}"
        r"|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35}|sk_live_[0-9A-Za-z]{20,}"
        r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"), 1),
    PIIPattern("API_KEY", re.compile(
        r"(?i)(?:^|(?<=[\s\"'{,]))(?:api[_-]?key|secret|token|password|passwd)[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9_\-+/]{12,})"), 1),
    PIIPattern("CREDIT_CARD", re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])"), 3, luhn_valid),
    PIIPattern("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b"), 2, iban_valid),
    PIIPattern("AADHAAR", re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)"), 4, verhoeff_valid),
    PIIPattern("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), 5, pan_valid),
    PIIPattern("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), 6),
    PIIPattern("PHONE", re.compile(
        r"(?<![\w+])(?<!\d[\s.-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,5}[\s.-])\d{3,4}[\s.-]?\d{3,4}"
        r"(?![\w])(?![\s.-]\d)"
        r"|(?<![\w+])(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"), 7,
        lambda s: 10 <= len(re.sub(r"\D", "", s)) <= 15),
)

ALL_TYPES = sorted({p.type for p in _PATTERNS})


@dataclass
class _Match:
    type: str
    start: int
    end: int
    value: str
    priority: int


def mask(value: str) -> str:
    v = value.strip()
    if len(v) <= 4:
        return "*" * len(v)
    return "*" * min(len(v) - 4, 12) + v[-4:]


def detect(text: str, types: Iterable[str] | None = None) -> list[_Match]:
    wanted = set(types) if types else None
    cands: list[_Match] = []
    for p in _PATTERNS:
        if wanted and p.type not in wanted:
            continue
        for m in p.pattern.finditer(text):
            span = m.span(1) if m.lastindex else m.span()
            value = text[span[0]:span[1]]
            if p.validator and not p.validator(value):
                continue
            cands.append(_Match(p.type, span[0], span[1], value, p.priority))
    cands.sort(key=lambda c: (c.priority, -(c.end - c.start)))
    chosen: list[_Match] = []
    for c in cands:
        if all(c.end <= o.start or c.start >= o.end for o in chosen):
            chosen.append(c)
    return sorted(chosen, key=lambda c: c.start)


# ---------------------------------------------------------------------------- vault

_TOKEN_RE = re.compile(r"\[\[([A-Z_]+)_([0-9a-f]{8})\]\]")


@dataclass
class Vault:
    """Reversible, per-request mapping between PII values and opaque tokens."""

    key: bytes = field(default_factory=lambda: os.urandom(16))
    _forward: dict[tuple[str, str], str] = field(default_factory=dict)
    _reverse: dict[str, str] = field(default_factory=dict)

    def tokenize(self, etype: str, value: str) -> str:
        k = (etype, value)
        if k not in self._forward:
            digest = hmac.new(self.key, f"{etype}:{value}".encode(), hashlib.sha256).hexdigest()[:8]
            token = f"[[{etype}_{digest}]]"
            self._forward[k] = token
            self._reverse[token] = value
        return self._forward[k]

    def detokenize(self, text: str) -> str:
        return _TOKEN_RE.sub(lambda m: self._reverse.get(m.group(0), m.group(0)), text)

    def __len__(self) -> int:
        return len(self._reverse)


@dataclass
class RedactionResult:
    text: str
    entities: list[PIIEntity]
    vault: Vault


def redact(text: str, vault: Vault | None = None, types: Iterable[str] | None = None,
           mode: str = "token") -> RedactionResult:
    """Replace detected PII with tokens (``mode='token'``, reversible) or masks (``mode='mask'``)."""
    vault = vault if vault is not None else Vault()
    matches = detect(text, types)
    out, last, entities = [], 0, []
    for m in matches:
        replacement = vault.tokenize(m.type, m.value) if mode == "token" else f"<{m.type}:{mask(m.value)}>"
        out.append(text[last:m.start])
        out.append(replacement)
        last = m.end
        entities.append(PIIEntity(type=m.type, start=m.start, end=m.end, masked=mask(m.value),
                                  token=replacement if mode == "token" else None))
    out.append(text[last:])
    return RedactionResult("".join(out), entities, vault)
