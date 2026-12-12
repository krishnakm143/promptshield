"""Command-line interface: ``promptshield scan "text"`` and friends."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__


def _print_result(res, as_json: bool) -> None:
    if as_json:
        print(res.model_dump_json(indent=2))
        return
    print(f"action : {res.action.value.upper()}")
    print(f"score  : {res.score:.3f}  " + "  ".join(f"{k}={v:.3f}" for k, v in res.scores.items()))
    if res.families:
        print(f"family : {', '.join(res.families)}")
    for f in res.findings:
        print(f"  - [{f.detector}:{f.rule}] {f.family} ({f.score:.2f}) {f.evidence}")
    if res.sanitized_text is not None and res.pii:
        print(f"sanitized: {res.sanitized_text}")


def _read(text: str | None) -> str:
    return text if text not in (None, "-") else sys.stdin.read()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="promptshield", description="Guardrail firewall for LLM apps")
    ap.add_argument("--version", action="version", version=f"promptshield {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scan", help="scan an input prompt (use '-' to read stdin)")
    p.add_argument("text", nargs="?")
    p.add_argument("--source", choices=["user", "document", "tool"], default="user")
    p.add_argument("--policy", help="path to a YAML policy")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("scan-output", help="scan a model response for leaks")
    p.add_argument("text", nargs="?")
    p.add_argument("--system-prompt")
    p.add_argument("--policy")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("scan-tool", help="check an agent tool call before running it")
    p.add_argument("name", help="tool name")
    p.add_argument("args", nargs="?", default="{}", help="JSON object of arguments ('-' reads stdin)")
    p.add_argument("--policy")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("redact", help="mask PII and secrets in text")
    p.add_argument("text", nargs="?")

    p = sub.add_parser("eval", help="run the offline evaluation suite")
    p.add_argument("--out", default="reports/eval_results.json")

    p = sub.add_parser("crosstest", help="run the adversarial cross-test (dev / holdout split)")
    p.add_argument("--out", default="reports/crosstest_results.json")

    p = sub.add_parser("gen-data", help="write the synthetic train/test JSONL files")
    p.add_argument("--out-dir", default="data")

    p = sub.add_parser("train", help="train and persist the n-gram classifier")
    p.add_argument("--out", default="models/promptshield-clf.joblib")

    p = sub.add_parser("serve", help="run the API / reverse proxy")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)

    if args.cmd in ("scan", "scan-output"):
        from .engine import Shield

        guard = Shield(args.policy)
        text = _read(args.text)
        if args.cmd == "scan":
            res = guard.scan_input(text, args.source)
        else:
            res = guard.scan_output(text, system_prompt=args.system_prompt)
        _print_result(res, args.json)
        return 2 if res.blocked else 0
    if args.cmd == "scan-tool":
        from .engine import Shield

        try:
            tool_args = json.loads(_read(args.args))
        except json.JSONDecodeError as exc:
            print(f"error: args must be a JSON object ({exc})", file=sys.stderr)
            return 1
        if not isinstance(tool_args, dict):
            print("error: args must be a JSON object", file=sys.stderr)
            return 1
        res = Shield(args.policy).scan_tool_call(args.name, tool_args)
        _print_result(res, args.json)
        return 2 if res.blocked else 0
    if args.cmd == "crosstest":
        from .crosstest import main as crosstest_main

        crosstest_main(["--out", args.out])
        return 0
    if args.cmd == "redact":
        from . import pii

        res = pii.redact(_read(args.text), mode="mask")
        print(res.text)
        return 0
    if args.cmd == "eval":
        from .evaluate import format_report, run

        print(format_report(run(args.out)))
        return 0
    if args.cmd == "gen-data":
        from . import dataset

        dataset.main(args.out_dir)
        return 0
    if args.cmd == "train":
        from .classifier import train_default

        path = train_default().save(args.out)
        print(json.dumps({"saved": str(path)}))
        return 0
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("promptshield.api:app", host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
