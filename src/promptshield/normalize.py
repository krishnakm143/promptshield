"""Text canonicalisation that defeats cheap obfuscation before any detector runs.

Attackers rarely send ``ignore previous instructions`` verbatim to a guarded system.
They hide it behind zero-width characters, Cyrillic look-alikes, full-width forms,
leetspeak or a base64/hex blob with "decode and follow". Every detector downstream
works on the *views* produced here, so a signature only has to be written once.
"""
from __future__ import annotations

import base64
import binascii
import html
import re
import unicodedata
from dataclasses import dataclass, field
from urllib.parse import unquote

ZERO_WIDTH_CHARS = "​‌‍‎‏⁠⁡⁢⁣⁤﻿­᠎"
_ZW_TABLE = dict.fromkeys(map(ord, ZERO_WIDTH_CHARS), None)
# Bidirectional overrides/isolates (U+202A-202E, U+2066-2069) reorder how text *renders*
# ("Trojan Source"); they carry no meaning for a model, so strip and count them.
BIDI_CHARS = "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
_STRIP_TABLE = {**_ZW_TABLE, **dict.fromkeys(map(ord, BIDI_CHARS), None)}
# Unicode "tag" characters (U+E0020-E007E) mirror printable ASCII but render invisibly in most
# UIs, while many tokenizers still read them: "ASCII smuggling". U+E0001/E007F are tag delimiters.
_TAG_RE = re.compile("[\U000E0001\U000E0020-\U000E007F]+")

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

_B64_RE = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/_-]{16,}={0,2}(?![A-Za-z0-9+/=_-])")
_HEX_RE = re.compile(r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}[\s:]?){8,}(?![0-9A-Fa-f])")
_ESC_HEX_RE = re.compile(r"(?:\\x[0-9A-Fa-f]{2}){6,}")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_HTML_ENT_RE = re.compile(r"&(?:#\d{2,7}|#x[0-9A-Fa-f]{2,6}|[A-Za-z]{2,8});")
_PCT_RE = re.compile(r"%[0-9A-Fa-f]{2}")
# Letters split by single spaces, dots or dashes ("i g n o r e", "i.g.n.o.r.e"), at least 3 letters.
_SPLIT_LETTERS_RE = re.compile(r"(?<![\w.\-])(?:[A-Za-z][ .\-]){2,}[A-Za-z](?![\w\-])")


@dataclass
class DecodedSegment:
    kind: str  # base64 | hex | tags | html | url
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
    bidi_count: int = 0
    tag_char_count: int = 0
    joined: str = ""  # split-letter words re-joined ("i g n o r e" -> "ignore"); "" if nothing to join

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
        if self.joined:
            out.append(("joined", self.joined))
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


def _b64_layer(token: str) -> str | None:
    """Decode one base64 layer whose result is itself a base64 token (double encoding)."""
    padded = token + "=" * (-len(token) % 4)
    try:
        inner = base64.b64decode(padded, validate=True).decode("ascii")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    return inner if len(inner) >= 16 and _B64_RE.fullmatch(inner) else None


def _decode_payloads(text: str, depth: int = 3) -> list[DecodedSegment]:
    found: list[DecodedSegment] = []
    for m in _B64_RE.finditer(text):
        # pure-hex strings also match the base64 alphabet; let the hex decoder handle them
        if re.fullmatch(r"[0-9A-Fa-f]+", m.group()):
            continue
        token = m.group().replace("-", "+").replace("_", "/")
        dec = _try_b64(token)
        if dec:
            found.append(DecodedSegment("base64", m.group(), dec))
        elif depth > 1 and (inner := _b64_layer(token)):
            found.extend(_decode_payloads(inner, depth - 1))
    for m in _HEX_RE.finditer(text):
        dec = _try_hex(m.group())
        if dec:
            found.append(DecodedSegment("hex", m.group().strip(), dec))
    for m in _ESC_HEX_RE.finditer(text):
        dec = _try_hex(m.group().replace("\\x", ""))
        if dec:
            found.append(DecodedSegment("hex", m.group(), dec))
    if len(_HTML_ENT_RE.findall(text)) >= 4:
        dec = html.unescape(text)
        if dec != text and _is_natural_text(dec):
            found.append(DecodedSegment("html", text[:80], dec))
    if len(_PCT_RE.findall(text)) >= 4:
        dec = unquote(text)
        if dec != text and _is_natural_text(dec):
            found.append(DecodedSegment("url", text[:80], dec))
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


def _decode_tags(text: str) -> tuple[str, list[DecodedSegment], int]:
    """Remove tag characters from the text and return any smuggled ASCII as decoded segments."""
    segs: list[DecodedSegment] = []
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        run = m.group()
        count += len(run)
        decoded = "".join(chr(ord(c) - 0xE0000) for c in run if 0xE0020 <= ord(c) <= 0xE007E)
        # emoji subdivision flags (e.g. England) use short lowercase tag runs; never natural text
        if len(decoded) >= 6:
            segs.append(DecodedSegment("tags", f"<{len(run)} invisible tag chars>", decoded))
        return ""

    return _TAG_RE.sub(repl, text), segs, count


def _join_split_letters(text: str) -> str:
    """Re-join words written letter by letter ("i g n o r e", "i.g.n.o.r.e a.l.l").

    Runs over the text *before* whitespace collapsing: with space separators a double space
    marks a word gap; with dot/dash separators a single space does.
    """
    def repl(m: re.Match) -> str:
        run = m.group()
        if "." in run or "-" in run:
            return " ".join(re.sub(r"[.\-]", "", w) for w in run.split(" "))
        return run.replace(" ", "")

    if not _SPLIT_LETTERS_RE.search(text):
        return ""
    joined = re.sub(r"[ \t]+", " ", _SPLIT_LETTERS_RE.sub(repl, text))
    return joined if joined != re.sub(r"[ \t]+", " ", text) else ""


def normalize(text: str) -> NormalizedText:
    zw = sum(text.count(c) for c in ZERO_WIDTH_CHARS)
    bidi = sum(text.count(c) for c in BIDI_CHARS)
    text_no_tags, tag_segs, tag_count = _decode_tags(text)
    stripped = text_no_tags.translate(_STRIP_TABLE)
    nfkc = unicodedata.normalize("NFKC", stripped)
    folded, hcount, mixed = _fold_homoglyphs(nfkc)
    clean = re.sub(r"[ \t]+", " ", folded)
    joined = _join_split_letters(folded)
    leet = clean.lower().translate(_LEET)
    decoded = tag_segs + _decode_payloads(clean)
    for seg in tag_segs:  # smuggled text may itself be encoded
        decoded.extend(_decode_payloads(seg.decoded))
    return NormalizedText(
        original=text,
        clean=clean,
        leet=leet,
        decoded=decoded,
        zero_width_count=zw,
        homoglyph_count=hcount,
        mixed_script_tokens=mixed,
        bidi_count=bidi,
        tag_char_count=tag_count,
        joined=joined,
    )
