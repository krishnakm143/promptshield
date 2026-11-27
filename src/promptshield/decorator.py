"""``@shield`` - wrap any LLM-calling function with input and output guardrails.

    @shield(system_prompt=SYSTEM)
    def ask(prompt: str) -> str:
        return llm(prompt)

The first string argument (or the ``prompt=`` keyword) is scanned and, if allowed,
replaced by its PII-tokenised version; the return value is scanned for leaks and has
tokens restored. Works for sync and async functions.
"""
from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any

from . import pii
from .engine import Shield
from .models import Action, ScanResult, Source


class ShieldBlocked(Exception):
    def __init__(self, stage: str, result: ScanResult):
        self.stage = stage
        self.result = result
        super().__init__(f"PromptShield blocked {stage}: families={result.families} score={result.score:.2f}")


def _find_prompt(args: tuple, kwargs: dict, arg_name: str) -> tuple[str | None, Callable[[str], tuple]]:
    if isinstance(kwargs.get(arg_name), str):
        def put_kw(v: str) -> tuple:
            return args, {**kwargs, arg_name: v}
        return kwargs[arg_name], put_kw
    for i, a in enumerate(args):
        if isinstance(a, str):
            def put_pos(v: str, i: int = i) -> tuple:
                return args[:i] + (v,) + args[i + 1:], kwargs
            return a, put_pos
    return None, lambda v: (args, kwargs)


def shield(
    _fn: Callable | None = None,
    *,
    guard: Shield | None = None,
    system_prompt: str | None = None,
    source: Source | str = Source.USER,
    arg_name: str = "prompt",
    scan_output: bool = True,
    raise_on_block: bool = True,
) -> Callable:
    """Decorator factory. Use bare (``@shield``) or configured (``@shield(system_prompt=...)``)."""
    state: dict[str, Any] = {"guard": guard}

    def get_guard() -> Shield:
        if state["guard"] is None:
            state["guard"] = Shield()
        return state["guard"]

    def before(args: tuple, kwargs: dict) -> tuple[tuple, dict, pii.Vault]:
        vault = pii.Vault()
        text, put = _find_prompt(args, kwargs, arg_name)
        if text is None:
            return args, kwargs, vault
        res = get_guard().scan_input(text, source, vault=vault)
        if res.action == Action.BLOCK:
            raise ShieldBlocked("input", res)
        args, kwargs = put(res.sanitized_text if res.sanitized_text is not None else text)
        return args, kwargs, vault

    def after(out: Any, vault: pii.Vault) -> Any:
        if not isinstance(out, str):
            return out
        if not scan_output:
            return vault.detokenize(out)
        res = get_guard().scan_output(out, system_prompt=system_prompt, vault=vault)
        if res.action == Action.BLOCK:
            if raise_on_block:
                raise ShieldBlocked("output", res)
            return "[response withheld by PromptShield]"
        return res.sanitized_text

    def decorate(fn: Callable) -> Callable:
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*args, **kwargs):
                args, kwargs, vault = before(args, kwargs)
                return after(await fn(*args, **kwargs), vault)
            return awrapper

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            args, kwargs, vault = before(args, kwargs)
            return after(fn(*args, **kwargs), vault)
        return wrapper

    return decorate(_fn) if _fn is not None else decorate
