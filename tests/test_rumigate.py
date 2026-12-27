"""Unit and integration tests for RumiGate verifiers, monotonic gate, oscillation detection, escalation, and MCP."""

from __future__ import annotations

import json

from rumigate.backends.llm import LLMResponse
from rumigate.engine import RumiGateConfig, RumiGateEngine
from rumigate.mcp.server import handle_jsonrpc_request
from rumigate.verifiers.base import (
    CompositeVerifier,
    JSONSchemaVerifier,
    PythonCodeVerifier,
    RegexVerifier,
    RubricChecklistVerifier,
)


class ScriptedBackend:
    def __init__(self, responses: list[str], model: str = "mock-mini") -> None:
        self.responses = list(responses)
        self.model = model
        self.prompts_seen: list[tuple[str, str]] = []
        self._idx = 0

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> LLMResponse:
        self.prompts_seen.append((system_prompt, user_prompt))
        txt = self.responses[min(self._idx, len(self.responses) - 1)]
        self._idx += 1
        return LLMResponse(text=txt, input_tokens=len(user_prompt) // 4, output_tokens=len(txt) // 4, model=self.model, cost_usd=0.0001)


def test_python_code_verifier_and_monotonic_gate_prevents_corruption() -> None:
    ver = PythonCodeVerifier(
        required_symbols=["add"],
        test_code="assert add(2, 3) == 5\nassert add(-1, 1) == 0",
    )
    # Round 1: valid syntax & symbol (score=2/3), Round 2: corrupted syntax (score=0 -> REJECTED by gate!), Round 3: fixed (score=1.0 -> PASS!)
    backend = ScriptedBackend(
        [
            "def add(a, b): return a - b",      # score = 2/3
            "def add(a, b) BROKEN SYNTAX",      # score = 0.0 (must be rejected!)
            "def add(a, b): return a + b",      # score = 1.0 (accepted + early exit!)
        ]
    )
    eng = RumiGateEngine(backend, ver, RumiGateConfig(max_rounds=5, monotonic_gate=True))
    res = eng.run("Write add(a, b)")
    assert res.passed is True
    assert res.rounds_used == 3
    assert res.rounds[1].accepted is False  # Monotonic gate rejected corruption!
    assert res.rounds[1].best_score_after == res.rounds[0].score
    assert res.best_score == 1.0


def test_oscillation_detection_and_hybrid_escalation() -> None:
    ver = JSONSchemaVerifier(required_keys=["id", "name"])
    weak = ScriptedBackend(
        [
            '{"id": 1}',   # round 1: missing name
            '{"id": 1}',   # round 2: 1st repeat (engine still tries next orthogonal lens)
            '{"id": 1}',   # round 3: 2nd repeat -> oscillation_detected -> escalates!
        ],
        model="gpt-5-mini",
    )
    frontier = ScriptedBackend(['{"id": 1, "name": "ok"}'], model="claude-sonnet-4-6")

    eng = RumiGateEngine(
        backend=weak,
        verifier=ver,
        config=RumiGateConfig(max_rounds=5, max_stagnant_rounds=4, escalate_on_failure=True),
        escalate_backend=frontier,
    )
    res = eng.run("Emit JSON with id and name")
    assert res.escalated is True
    assert res.passed is True
    assert res.rounds_used == 4
    assert "oscillation_detected" in res.rounds[2].stop_reason


def test_regex_rubric_and_composite_verifiers() -> None:
    rv = RegexVerifier(should_match=["2026-12-27"], should_not_match=["26-12-27"])
    assert rv.verify("", r"`\d{4}-\d{2}-\d{2}`").passed is True
    assert rv.verify("", r"`\d+-\d+-\d+`").passed is False

    rub = RubricChecklistVerifier(required_headings=["Summary"], required_keywords=["cache"], min_words=5)
    assert rub.verify("", "## Summary\nThis cache design works cleanly in production.").passed is True
    assert rub.verify("", "## Summary\nTODO cache").passed is False

    comp = CompositeVerifier([(rub, 1.0)])
    assert comp.verify("", "## Summary\nThis cache design works cleanly in production.").passed is True


def test_delta_memory_stays_linear_vs_quadratic_transcript() -> None:
    ver = JSONSchemaVerifier(required_keys=["a", "b", "c"])
    bad_outputs = [f'{{"a": {i}}}' for i in range(5)]

    b_delta = ScriptedBackend(bad_outputs)
    b_quad = ScriptedBackend(bad_outputs)

    RumiGateEngine(b_delta, ver, RumiGateConfig(max_rounds=5, max_stagnant_rounds=5, delta_memory=True)).run("Emit JSON")
    RumiGateEngine(b_quad, ver, RumiGateConfig(max_rounds=5, max_stagnant_rounds=5, delta_memory=False)).run("Emit JSON")

    assert len(b_delta.prompts_seen[-1][1]) < len(b_quad.prompts_seen[-1][1])


def test_mcp_protocol_initialize_and_tools_list() -> None:
    init = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None and init["result"]["serverInfo"]["name"] == "rumigate"
    lst = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert lst is not None
    names = {t["name"] for t in lst["result"]["tools"]}
    assert {"ruminate_python_code", "ruminate_json", "ruminate_regex", "ruminate_rubric"} == names
