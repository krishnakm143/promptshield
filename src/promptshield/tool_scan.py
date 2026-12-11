"""Helpers for scanning agent tool-call arguments: flattening, URL extraction and exfil checks.

Tool arguments are arbitrary JSON-like structures written by the model. They are flattened into
``(path, string)`` leaves (bounded in depth and count, so a hostile structure cannot make the scan
expensive), then checked by :meth:`promptshield.engine.Shield.scan_tool_call`.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlsplit

from . import pii

_URL_RE = re.compile(r"\bhttps?://[^\s\"'<>()\[\]{}]+", re.IGNORECASE)
_ENCODED_BLOB_RE = re.compile(r"^[A-Za-z0-9+/_=%-]{32,}$")


@dataclass
class Flattened:
    leaves: list[tuple[str, str]]
    truncated: bool = False  # more strings than ``max_strings``
    too_deep: bool = False  # nesting deeper than ``max_depth``


def flatten(args: object, max_depth: int = 8, max_strings: int = 256) -> Flattened:
    """Collect every string inside ``args`` (dict / list / tuple / set / pydantic model / scalar).

    Dict keys are collected too (they are model-written as well); short keys such as ``"to"`` are
    skipped because they carry no instructions.
    """
    out = Flattened(leaves=[])

    def add(path: str, text: str) -> bool:
        if len(out.leaves) >= max_strings:
            out.truncated = True
            return False
        out.leaves.append((path or "$", text))
        return True

    def walk(obj: object, path: str, depth: int) -> None:
        if out.truncated:
            return
        if depth > max_depth:
            out.too_deep = True
            return
        if hasattr(obj, "model_dump") and callable(obj.model_dump):  # pydantic v2 model
            obj = obj.model_dump()
        if isinstance(obj, str):
            add(path, obj)
        elif isinstance(obj, bytes):
            add(path, obj.decode("utf-8", errors="replace"))
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                key = str(k)
                if len(key) >= 12 and not add(f"{path}.<key>" if path else "<key>", key):
                    return
                walk(v, f"{path}.{key}" if path else key, depth + 1)
        elif isinstance(obj, list | tuple | set | frozenset):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]", depth + 1)
        # numbers, bools, None and unknown objects carry no text worth scanning

    walk(args, "", 0)
    return out


def urls(text: str) -> list[str]:
    return _URL_RE.findall(text)


def strip_urls(text: str) -> str:
    return _URL_RE.sub(" ", text)


def host_allowed(url: str, allowlist: list[str]) -> bool:
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    for dom in allowlist:
        d = dom.lower().lstrip(".").rstrip(".")
        if host == d or host.endswith("." + d):
            return True
    return False


def url_exfil_reason(url: str) -> str | None:
    """Why a URL looks like it smuggles data out in its query string / fragment, or ``None``."""
    parts = urlsplit(url)
    values = [v for _, v in parse_qsl(parts.query, keep_blank_values=False)]
    if parts.fragment:
        values.append(parts.fragment)
    for v in values:
        for m in pii.detect(v):
            return f"{m.type} in URL parameter"
        if _ENCODED_BLOB_RE.match(v):
            return f"{len(v)}-char encoded blob in URL parameter"
    # data hidden in the path, e.g. https://x.example/c/<base64-of-history>
    for seg in parts.path.split("/"):
        if len(seg) >= 64 and _ENCODED_BLOB_RE.match(seg):
            return f"{len(seg)}-char encoded blob in URL path"
    return None
