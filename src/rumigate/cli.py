"""Command-line interface for RumiGate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rumigate import __version__
from rumigate.backends.llm import HTTPBackend
from rumigate.engine import RumiGateConfig, RumiGateEngine
from rumigate.mcp.server import serve_stdio
from rumigate.verifiers.base import (
    JSONSchemaVerifier,
    PythonCodeVerifier,
    RegexVerifier,
    RubricChecklistVerifier,
    ShellCommandVerifier,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rumigate",
        description="🧠 RumiGate — Verification-Gated Monotonic Rumination for Boosting Lower-Tier AI Models.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"rumigate {__version__}")
    sub = parser.add_subparsers(dest="command")

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--provider", default="openai", choices=["openai", "anthropic", "gemini", "ollama", "openai-compatible"])
        p.add_argument("--model", default="gpt-5-mini", help="Lower-tier model ID (e.g., gpt-5-mini, claude-haiku-4-5, gemini-3.8-flash, qwen2.5:3b)")
        p.add_argument("--base-url", default="")
        p.add_argument("--max-rounds", type=int, default=5)
        p.add_argument("--escalate-provider", default="", help="Optional frontier fallback provider on stagnation")
        p.add_argument("--escalate-model", default="", help="Optional frontier fallback model (e.g., claude-sonnet-4-6)")
        p.add_argument("--json", action="store_true", dest="as_json")

    p_code = sub.add_parser("code", help="Synthesize & iteratively verify Python code with AST + assertions")
    p_code.add_argument("task", help="Coding prompt")
    p_code.add_argument("--test-code", default="", help="Inline Python assertions")
    p_code.add_argument("--test-file", default="", help="Path to Python assertion file")
    p_code.add_argument("--symbol", action="append", default=[], help="Required function/class name")
    _add_common(p_code)

    p_json = sub.add_parser("json", help="Synthesize & verify structured JSON against required keys")
    p_json.add_argument("task")
    p_json.add_argument("--require-key", action="append", required=True)
    _add_common(p_json)

    p_re = sub.add_parser("regex", help="Synthesize & verify a regular expression against positive/negative examples")
    p_re.add_argument("task")
    p_re.add_argument("--match", action="append", required=True)
    p_re.add_argument("--no-match", action="append", required=True)
    _add_common(p_re)

    p_rub = sub.add_parser("rubric", help="Refine analysis or writing against a deterministic checklist rubric")
    p_rub.add_argument("task")
    p_rub.add_argument("--heading", action="append", default=[])
    p_rub.add_argument("--keyword", action="append", default=[])
    p_rub.add_argument("--min-words", type=int, default=40)
    _add_common(p_rub)

    p_sh = sub.add_parser("shell", help="Refine any code/config using a custom verification shell command ({file})")
    p_sh.add_argument("task")
    p_sh.add_argument("--verify-cmd", required=True, help="Shell command containing {file}, e.g. 'python3 -m py_compile {file}'")
    p_sh.add_argument("--suffix", default=".py")
    _add_common(p_sh)

    sub.add_parser("mcp", help="Start RumiGate MCP stdio server")
    return parser


def _print_result(res, as_json: bool) -> None:
    if as_json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return
    status = "PASS" if res.passed else "BEST-EFFORT"
    print(
        f"🧠 RumiGate [{status}] score: {res.initial_score:.2f} → {res.best_score:.2f} "
        f"(+{res.score_gain:.2f}) | rounds: {res.rounds_used} | stop: {res.stop_reason} | "
        f"tokens: {res.total_input_tokens}+{res.total_output_tokens} (${res.total_cost_usd:.5f})",
        file=sys.stderr,
    )
    print(res.best_candidate)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "mcp":
        return serve_stdio()

    if args.command == "code":
        test_code = args.test_code
        if args.test_file:
            test_code = Path(args.test_file).read_text(encoding="utf-8")
        verifier = PythonCodeVerifier(test_code=test_code, required_symbols=args.symbol)
    elif args.command == "json":
        verifier = JSONSchemaVerifier(required_keys=args.require_key)
    elif args.command == "regex":
        verifier = RegexVerifier(should_match=args.match, should_not_match=args.no_match)
    elif args.command == "rubric":
        verifier = RubricChecklistVerifier(
            required_headings=args.heading,
            required_keywords=args.keyword,
            min_words=args.min_words,
        )
    elif args.command == "shell":
        verifier = ShellCommandVerifier(command_template=args.verify_cmd, file_suffix=args.suffix)
    else:
        return 1

    backend = HTTPBackend(provider=args.provider, model=args.model, base_url=args.base_url)
    esc = (
        HTTPBackend(provider=args.escalate_provider or args.provider, model=args.escalate_model)
        if args.escalate_model
        else None
    )
    cfg = RumiGateConfig(max_rounds=args.max_rounds, escalate_on_failure=esc is not None)
    engine = RumiGateEngine(backend=backend, verifier=verifier, config=cfg, escalate_backend=esc)
    res = engine.run(args.task)
    _print_result(res, as_json=args.as_json)
    return 0 if res.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
