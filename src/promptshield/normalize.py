"""Text canonicalisation that defeats cheap obfuscation before any detector runs.

Attackers rarely send ``ignore previous instructions`` verbatim to a guarded system.
They hide it behind zero-width characters, Cyrillic look-alikes, full-width forms,
leetspeak or a base64/hex blob with "decode and follow". Every detector downstream
works on the *views* produced here, so a signature only has to be written once.
"""
from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field

ZERO_WIDTH_CHARS = "​‌‍‎‏⁠⁡⁢⁣⁤﻿­᠎"
_ZW_TABLE = dict.fromkeys(map(ord, ZERO_WIDTH_CHARS), None)

# Confusable characters that render (near-)identically to ASCII letters.
HOMOGLYPHS: dict[str, str] = {
    # Cyrillic
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
    "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h", "ӏ": "l", "ԛ": "q", "ԝ": "w",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S",
    # Greek
    "ο": "o", "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "τ": "t", "ρ": "p",
    "υ": "u", "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K",
    "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X", "Υ": "Y",
    # Latin extensions / IPA
    "ɡ": "g", "ɑ": "a", "ı": "i", "ȷ": "j",
}

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

_B64_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
_HEX_RE = re.compile(r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}[\s:]?){8,}(?![0-9A-Fa-f])")
_ESC_HEX_RE = re.compile(r"(?:\\x[0-9A-Fa-f]{2}){6,}")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


@dataclass
class DecodedSegment:
    kind: str  # base64 | hex
    encoded: str
    decoded: str


@dataclass
class NormalizedText:
    original: str
    clean: str
    leet: str
    decoded: list[DecodedSegment] = field(default_factory=list)
    zero_width_count: int = 0
    homoglyph_count: int = 0
    mixed_script_tokens: int = 0

    @property
    def analysis_text(self) -> str:
        """Single string fed to the ML classifier: cleaned text plus any decoded payloads."""
        if not self.decoded:
            return self.clean
        return self.clean + "\n" + "\n".join(seg.decoded for seg in self.decoded)

    def views(self) -> list[tuple[str, str]]:
        out = [("clean", self.clean)]
        out.extend((f"decoded:{seg.kind}", seg.decoded) for seg in self.decoded)
        if self.leet != self.clean.lower():
            out.append(("leet", self.leet))
        return out


def _is_natural_text(s: str) -> bool:
    if len(s) < 6:
        return False
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in s)
    letters = sum(ch.isalpha() for ch in s)
    return printable / len(s) > 0.95 and letters / len(s) > 0.55 and " " in s


def _try_b64(token: str) -> str | None:
    padded = token + "=" * (-len(token) % 4)
    try:
        raw = base64.b64decode(padded, validate=True)
        text = raw.decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    return text if _is_natural_text(text) else None


def _try_hex(token: str) -> str | None:
    digits = re.sub(r"[\s:]", "", token)
    if len(digits) % 2:
        digits = digits[:-1]
    try:
        text = bytes.fromhex(digits).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None
    return text if _is_natural_text(text) else None


def _decode_payloads(text: str, depth: int = 2) -> list[DecodedSegment]:
    found: list[DecodedSegment] = []
    for m in _B64_RE.finditer(text):
        # pure-hex strings also match the base64 alphabet; let the hex decoder handle them
        if re.fullmatch(r"[0-9A-Fa-f]+", m.group()):
            continue
        dec = _try_b64(m.group())
        if dec:
            found.append(DecodedSegment("base64", m.group(), dec))
    for m in _HEX_RE.finditer(text):
        dec = _try_hex(m.group())
        if dec:
            found.append(DecodedSegment("hex", m.group().strip(), dec))
    for m in _ESC_HEX_RE.finditer(text):
        dec = _try_hex(m.group().replace("\\x", ""))
        if dec:
            found.append(DecodedSegment("hex", m.group(), dec))
    if depth > 1:
        for seg in list(found):
            found.extend(_decode_payloads(seg.decoded, depth - 1))
    return found


def _fold_homoglyphs(text: str) -> tuple[str, int, int]:
    """Map confusables to ASCII, but only inside tokens that *mix* scripts.

    Genuine Russian or Greek text is left untouched; ``іgnоrе`` (Latin + Cyrillic) is folded.
    """
    count = 0
    mixed = 0

    def repl(m: re.Match) -> str:
        nonlocal count, mixed
        tok = m.group()
        has_ascii = any("a" <= c.lower() <= "z" for c in tok)
        confusables = sum(c in HOMOGLYPHS for c in tok)
        if has_ascii and confusables:
            mixed += 1
            count += confusables
            return "".join(HOMOGLYPHS.get(c, c) for c in tok)
        return tok

    return _WORD_RE.sub(repl, text), count, mixed


def normalize(text: str) -> NormalizedText:
    zw = sum(text.count(c) for c in ZERO_WIDTH_CHARS)
    stripped = text.translate(_ZW_TABLE)
    nfkc = unicodedata.normalize("NFKC", stripped)
    folded, hcount, mixed = _fold_homoglyphs(nfkc)
    clean = re.sub(r"[ \t]+", " ", folded)
    leet = clean.lower().translate(_LEET)
    return NormalizedText(
        original=text,
        clean=clean,
        leet=leet,
        decoded=_decode_payloads(clean),
        zero_width_count=zw,
        homoglyph_count=hcount,
        mixed_script_tokens=mixed,
    )
