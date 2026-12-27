"""Core RumiGate engine: Verification-Gated Monotonic Rumination with Orthogonal Lenses & Delta-Memory."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

from rumigate.backends.llm import LLMBackend
from rumigate.verifiers.base import VerificationResult, Verifier

# Four orthogonal critique lenses rotated across rumination rounds to prevent mode collapse
ORTHOGONAL_LENSES: list[tuple[str, str]] = [
    (
        "correctness",
        "Inspect every logical step, arithmetic calculation, and specification rule. "
        "Fix every concrete defect surfaced by the verifier without altering already-passing parts.",
    ),
    (
        "adversarial",
        "Act as an adversarial tester. Probe boundary conditions, empty/null inputs, off-by-one errors, "
        "sign/encoding edge cases, and counter-examples that could break the current best candidate.",
    ),
    (
        "constraint",
        "Audit strict contract compliance: required symbols, exact JSON keys/types, regex anchors, "
        "forbidden placeholders, and every constraint listed in the task and diagnostics.",
    ),
    (
        "synthesis",
        "Discard overcomplicated patches. Produce the cleanest, minimal, fully verified solution "
        "that resolves all remaining failure diagnostics directly.",
    ),
]


@dataclass
class RumiGateConfig:
    max_rounds: int = 5
    max_stagnant_rounds: int = 2
    delta_memory: bool = True         # Linear O(K) context: pass only (task, best, diagnostics)
    monotonic_gate: bool = True       # Never overwrite verified best candidate with lower-scoring revision
    orthogonal_lenses: bool = True    # Rotate 4 critique lenses across rounds
    early_exit: bool = True           # Stop immediately once verifier passes
    base_temperature: float = 0.2
    temp_step: float = 0.12           # Slight exploration increase when stuck
    escalate_on_failure: bool = False # Hybrid cascade: escalate ONLY if weak model fails after stagnation


@dataclass
class RuminationRound:
    round_num: int
    lens: str
    model: str
    accepted: bool
    passed: bool
    score: float
    best_score_after: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    diagnostics: list[str] = field(default_factory=list)
    stop_reason: str = ""
    candidate_preview: str = ""


@dataclass
class RuminationResult:
    task: str
    best_candidate: str
    best_score: float
    passed: bool
    rounds_used: int
    escalated: bool
    stop_reason: str
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    initial_score: float
    score_gain: float
    rounds: list[RuminationRound] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task[:200],
            "best_candidate": self.best_candidate,
            "best_score": round(self.best_score, 4),
            "initial_score": round(self.initial_score, 4),
            "score_gain": round(self.score_gain, 4),
            "passed": self.passed,
            "rounds_used": self.rounds_used,
            "escalated": self.escalated,
            "stop_reason": self.stop_reason,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "rounds": [asdict(r) for r in self.rounds],
        }


def _candidate_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()[:16]


class RumiGateEngine:
    """Executes Verification-Gated Monotonic Rumination on a lower-tier backend with optional escalation."""

    def __init__(
        self,
        backend: LLMBackend,
        verifier: Verifier,
        config: RumiGateConfig | None = None,
        escalate_backend: LLMBackend | None = None,
    ) -> None:
        self.backend = backend
        self.verifier = verifier
        self.config = config or RumiGateConfig()
        self.escalate_backend = escalate_backend

    def _build_system_prompt(self, lens_name: str, lens_instruction: str) -> str:
        return (
            "You are operating inside RumiGate, a verification-gated iterative refinement loop.\n"
            f"Active Rumination Lens: [{lens_name.upper()}] — {lens_instruction}\n"
            "Return ONLY the complete improved solution (no meta-commentary unless requested by the task)."
        )

    def _build_round_prompt(
        self,
        task: str,
        best_candidate: str,
        best_ver: VerificationResult,
        transcript: list[tuple[str, VerificationResult]],
        lens_name: str,
    ) -> str:
        if self.config.delta_memory:
            # Linear O(K) Delta-Memory: never replay old failed transcripts quadratically
            return (
                f"Task: {task}\n"
                f"Best (score={best_ver.score:.2f}):\n{best_candidate}\n"
                f"Failures:\n{best_ver.compact_feedback()}\n"
                f"Fix all failures using the {lens_name} lens."
            )
        # Full-transcript baseline (O(K^2) growth — used in ablations)
        hist = []
        for idx, (cand, ver) in enumerate(transcript, start=1):
            hist.append(f"[Attempt {idx} | score={ver.score:.2f}]\n{cand}\nFeedback:\n{ver.compact_feedback()}")
        return f"Task: {task}\n\nPrior Attempts:\n" + "\n\n".join(hist) + "\n\nProvide an improved complete solution."

    def run(self, task: str) -> RuminationResult:
        cfg = self.config
        rounds: list[RuminationRound] = []
        transcript: list[tuple[str, VerificationResult]] = []
        seen_hashes: set[str] = set()

        total_in = 0
        total_out = 0
        total_cost = 0.0

        # Round 1: Initial single-pass generation
        sys_init = "Solve the following task cleanly, accurately, and strictly obeying all output constraints."
        r1 = self.backend.generate(sys_init, task, temperature=cfg.base_temperature)
        total_in += r1.input_tokens
        total_out += r1.output_tokens
        total_cost += r1.cost_usd

        v1 = self.verifier.verify(task, r1.text)
        best_cand = r1.text
        best_ver = v1
        initial_score = v1.score
        seen_hashes.add(_candidate_hash(r1.text))
        transcript.append((r1.text, v1))

        stop_reason = ""
        if v1.passed and cfg.early_exit:
            stop_reason = "early_exit_round_1"

        rounds.append(
            RuminationRound(
                round_num=1,
                lens="initial",
                model=r1.model,
                accepted=True,
                passed=v1.passed,
                score=v1.score,
                best_score_after=best_ver.score,
                input_tokens=r1.input_tokens,
                output_tokens=r1.output_tokens,
                cost_usd=r1.cost_usd,
                diagnostics=v1.diagnostics,
                stop_reason=stop_reason,
                candidate_preview=r1.text[:160],
            )
        )

        stagnant = 0
        repeat_hits = 0
        escalated = False

        # Iterative Rumination Rounds 2..K
        if not stop_reason:
            for rnd in range(2, max(1, cfg.max_rounds) + 1):
                if cfg.orthogonal_lenses:
                    lens_name, lens_instr = ORTHOGONAL_LENSES[(rnd - 2) % len(ORTHOGONAL_LENSES)]
                else:
                    lens_name, lens_instr = ("blind_reflect", "Review your previous answer carefully and try to improve it.")

                sys_prompt = self._build_system_prompt(lens_name, lens_instr)
                user_prompt = self._build_round_prompt(task, best_cand, best_ver, transcript, lens_name)
                temp = min(0.85, cfg.base_temperature + stagnant * cfg.temp_step)

                resp = self.backend.generate(sys_prompt, user_prompt, temperature=temp)
                total_in += resp.input_tokens
                total_out += resp.output_tokens
                total_cost += resp.cost_usd

                ver = self.verifier.verify(task, resp.text)
                transcript.append((resp.text, ver))
                h = _candidate_hash(resp.text)
                is_oscillation = h in seen_hashes
                seen_hashes.add(h)

                # Monotonic Verification Gate: accept ONLY if strictly better (or if gate disabled for ablation!)
                strictly_better = (ver.score > best_ver.score) or (ver.passed and not best_ver.passed)
                if cfg.monotonic_gate:
                    accepted = strictly_better
                else:
                    accepted = True

                if accepted:
                    best_cand = resp.text
                    best_ver = ver
                    if strictly_better:
                        stagnant = 0
                        repeat_hits = 0
                    else:
                        stagnant += 1
                else:
                    stagnant += 1

                if is_oscillation and not strictly_better:
                    repeat_hits += 1

                if best_ver.passed and cfg.early_exit:
                    stop_reason = f"verified_pass_round_{rnd}"
                elif repeat_hits >= 2:
                    stop_reason = f"oscillation_detected_round_{rnd}"
                elif stagnant >= cfg.max_stagnant_rounds:
                    stop_reason = f"stagnation_cap_round_{rnd}"

                rounds.append(
                    RuminationRound(
                        round_num=rnd,
                        lens=lens_name,
                        model=resp.model,
                        accepted=accepted,
                        passed=ver.passed,
                        score=ver.score,
                        best_score_after=best_ver.score,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        cost_usd=resp.cost_usd,
                        diagnostics=ver.diagnostics,
                        stop_reason=stop_reason,
                        candidate_preview=resp.text[:160],
                    )
                )

                if stop_reason:
                    break

        # Optional Hybrid Escalation on residual unsolved hard tail
        if not best_ver.passed and cfg.escalate_on_failure and self.escalate_backend is not None:
            escalated = True
            esc_sys = self._build_system_prompt("escalation", "Resolve the remaining failures cleanly and accurately.")
            esc_prompt = self._build_round_prompt(task, best_cand, best_ver, transcript, "escalation")
            esc_resp = self.escalate_backend.generate(esc_sys, esc_prompt, temperature=0.1)
            total_in += esc_resp.input_tokens
            total_out += esc_resp.output_tokens
            total_cost += esc_resp.cost_usd
            esc_ver = self.verifier.verify(task, esc_resp.text)
            esc_accepted = (esc_ver.score >= best_ver.score) or (esc_ver.passed and not best_ver.passed)
            if esc_accepted:
                best_cand = esc_resp.text
                best_ver = esc_ver
            stop_reason = "escalated_pass" if best_ver.passed else "escalated_finished"
            rounds.append(
                RuminationRound(
                    round_num=len(rounds) + 1,
                    lens="frontier_escalation",
                    model=esc_resp.model,
                    accepted=esc_accepted,
                    passed=esc_ver.passed,
                    score=esc_ver.score,
                    best_score_after=best_ver.score,
                    input_tokens=esc_resp.input_tokens,
                    output_tokens=esc_resp.output_tokens,
                    cost_usd=esc_resp.cost_usd,
                    diagnostics=esc_ver.diagnostics,
                    stop_reason=stop_reason,
                    candidate_preview=esc_resp.text[:160],
                )
            )

        if not stop_reason:
            stop_reason = "max_rounds_reached"

        return RuminationResult(
            task=task,
            best_candidate=best_cand,
            best_score=best_ver.score,
            passed=best_ver.passed,
            rounds_used=len(rounds),
            escalated=escalated,
            stop_reason=stop_reason,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_cost_usd=total_cost,
            initial_score=initial_score,
            score_gain=round(best_ver.score - initial_score, 4),
            rounds=rounds,
        )
