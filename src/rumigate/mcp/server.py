"""Zero-dependency MCP stdio server allowing AI agents to delegate verified rumination to lower-tier models."""

from __future__ import annotations

import json
import sys
from typing import Any

from rumigate import __version__
from rumigate.backends.llm import HTTPBackend
from rumigate.engine import RumiGateConfig, RumiGateEngine
from rumigate.verifiers.base import (
    JSONSchemaVerifier,
    PythonCodeVerifier,
    RegexVerifier,
    RubricChecklistVerifier,
)

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "ruminate_python_code",
        "description": "Iteratively refine Python code on a small/cheap LLM using AST + isolated test execution verification.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "test_code": {"type": "string", "description": "Python assertion test code"},
                "required_symbols": {"type": "array", "items": {"type": "string"}},
                "provider": {"type": "string", "default": "openai"},
                "model": {"type": "string", "default": "gpt-5-mini"},
                "base_url": {"type": "string", "default": ""},
                "max_rounds": {"type": "integer", "default": 5},
            },
            "required": ["task"],
        },
    },
    {
        "name": "ruminate_json",
        "description": "Iteratively refine structured JSON on a small/cheap LLM until schema and key constraints pass.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "required_keys": {"type": "array", "items": {"type": "string"}},
                "provider": {"type": "string", "default": "openai"},
                "model": {"type": "string", "default": "gpt-5-mini"},
                "base_url": {"type": "string", "default": ""},
                "max_rounds": {"type": "integer", "default": 5},
            },
            "required": ["task", "required_keys"],
        },
    },
    {
        "name": "ruminate_regex",
        "description": "Iteratively synthesize and verify a regex on a small/cheap LLM against positive/negative examples.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "should_match": {"type": "array", "items": {"type": "string"}},
                "should_not_match": {"type": "array", "items": {"type": "string"}},
                "provider": {"type": "string", "default": "openai"},
                "model": {"type": "string", "default": "gpt-5-mini"},
                "max_rounds": {"type": "integer", "default": 5},
            },
            "required": ["task", "should_match", "should_not_match"],
        },
    },
    {
        "name": "ruminate_rubric",
        "description": "Iteratively refine analysis/writing on a small/cheap LLM against a deterministic checklist rubric.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "required_headings": {"type": "array", "items": {"type": "string"}},
                "required_keywords": {"type": "array", "items": {"type": "string"}},
                "min_words": {"type": "integer", "default": 50},
                "provider": {"type": "string", "default": "openai"},
                "model": {"type": "string", "default": "gpt-5-mini"},
                "max_rounds": {"type": "integer", "default": 4},
            },
            "required": ["task"],
        },
    },
]


def _make_engine(args: dict[str, Any], verifier) -> RumiGateEngine:
    backend = HTTPBackend(
        provider=str(args.get("provider", "openai")),
        model=str(args.get("model", "gpt-5-mini")),
        base_url=str(args.get("base_url", "")),
    )
    cfg = RumiGateConfig(max_rounds=int(args.get("max_rounds", 5)))
    return RumiGateEngine(backend=backend, verifier=verifier, config=cfg)


def handle_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "ruminate_python_code":
        ver = PythonCodeVerifier(
            test_code=str(arguments.get("test_code", "")),
            required_symbols=list(arguments.get("required_symbols") or []),
        )
        return _make_engine(arguments, ver).run(str(arguments["task"])).to_dict()

    if name == "ruminate_json":
        ver = JSONSchemaVerifier(required_keys=list(arguments.get("required_keys") or []))
        return _make_engine(arguments, ver).run(str(arguments["task"])).to_dict()

    if name == "ruminate_regex":
        ver = RegexVerifier(
            should_match=list(arguments.get("should_match") or []),
            should_not_match=list(arguments.get("should_not_match") or []),
        )
        return _make_engine(arguments, ver).run(str(arguments["task"])).to_dict()

    if name == "ruminate_rubric":
        ver = RubricChecklistVerifier(
            required_headings=list(arguments.get("required_headings") or []),
            required_keywords=list(arguments.get("required_keywords") or []),
            min_words=int(arguments.get("min_words", 50)),
        )
        return _make_engine(arguments, ver).run(str(arguments["task"])).to_dict()

    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}
    if req_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "rumigate", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        args = params.get("arguments") or {}
        try:
            res = handle_tool_call(tname, args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, separators=(",", ":"))}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True},
            }
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def serve_stdio() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        resp = handle_jsonrpc_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n")
            sys.stdout.flush()
    return 0
