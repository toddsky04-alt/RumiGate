"""Pluggable deterministic and rubric verifiers forming RumiGate's monotonic acceptance gate."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class VerificationResult:
    """Structured score and actionable failure diagnostics returned by a Verifier."""

    passed: bool
    score: float  # Normalized [0.0, 1.0]
    diagnostics: list[str] = field(default_factory=list)
    checks_passed: int = 0
    checks_total: int = 0
    verifier_name: str = "generic"

    def compact_feedback(self, max_items: int = 5) -> str:
        if self.passed and not self.diagnostics:
            return f"[{self.verifier_name}] PASS ({self.score:.2f})"
        lines = [f"[{self.verifier_name}] score={self.score:.2f} ({self.checks_passed}/{self.checks_total} passed)"]
        for d in self.diagnostics[:max_items]:
            lines.append(f"- {d[:220]}")
        return "\n".join(lines)


class Verifier(ABC):
    """Abstract base verifier returning normalized score in [0, 1] and structured diagnostics."""

    name: str = "verifier"

    @abstractmethod
    def verify(self, task: str, candidate: str) -> VerificationResult:
        raise NotImplementedError


class CompositeVerifier(Verifier):
    """Weighted combination of multiple verifiers; passes only if all component verifiers pass."""

    name = "composite"

    def __init__(self, verifiers: list[tuple[Verifier, float]] | list[Verifier]) -> None:
        self.weighted: list[tuple[Verifier, float]] = []
        for v in verifiers:
            if isinstance(v, tuple):
                self.weighted.append(v)
            else:
                self.weighted.append((v, 1.0))

    def verify(self, task: str, candidate: str) -> VerificationResult:
        if not self.weighted:
            return VerificationResult(passed=True, score=1.0, verifier_name=self.name)
        total_w = sum(w for _, w in self.weighted) or 1.0
        agg_score = 0.0
        all_passed = True
        diags: list[str] = []
        c_pass = 0
        c_tot = 0
        for v, w in self.weighted:
            res = v.verify(task, candidate)
            agg_score += res.score * (w / total_w)
            all_passed = all_passed and res.passed
            c_pass += res.checks_passed
            c_tot += res.checks_total
            diags.extend(res.diagnostics)
        return VerificationResult(
            passed=all_passed,
            score=round(agg_score, 4),
            diagnostics=diags[:10],
            checks_passed=c_pass,
            checks_total=c_tot,
            verifier_name=self.name,
        )


def extract_fenced_block(text: str, preferred_langs: tuple[str, ...] = ()) -> str:
    """Extract the best matching fenced code block, or return raw stripped text."""
    blocks = re.findall(r"```([a-zA-Z0-9_-]*)\n(.*?)```", text, flags=re.DOTALL)
    if not blocks:
        return text.strip()
    if preferred_langs:
        for lang, code in blocks:
            if lang.lower() in preferred_langs:
                return code.strip()
    return blocks[0][1].strip()


class PythonCodeVerifier(Verifier):
    """Verifies Python code via AST syntax checking and isolated subprocess test execution."""

    name = "python_code"

    def __init__(
        self,
        test_code: str = "",
        required_symbols: list[str] | None = None,
        timeout_seconds: int = 5,
    ) -> None:
        self.test_code = test_code
        self.required_symbols = required_symbols or []
        self.timeout_seconds = timeout_seconds

    def verify(self, task: str, candidate: str) -> VerificationResult:
        code = extract_fenced_block(candidate, ("python", "py"))
        diags: list[str] = []
        total_checks = 1 + len(self.required_symbols) + (1 if self.test_code else 0)
        passed_checks = 0

        # 1. Syntax check via AST
        try:
            tree = ast.parse(code)
            passed_checks += 1
        except SyntaxError as exc:
            diags.append(f"SyntaxError at line {exc.lineno}: {exc.msg}")
            return VerificationResult(
                passed=False,
                score=0.0,
                diagnostics=diags,
                checks_passed=0,
                checks_total=total_checks,
                verifier_name=self.name,
            )

        # 2. Required top-level function/class symbols
        defined = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        for sym in self.required_symbols:
            if sym in defined:
                passed_checks += 1
            else:
                diags.append(f"Missing required symbol `{sym}`.")

        # 3. Isolated subprocess test execution
        if self.test_code:
            with tempfile.TemporaryDirectory() as td:
                script = Path(td) / "verify_candidate.py"
                script.write_text(f"{code}\n\n# --- RumiGate Verification Tests ---\n{self.test_code}\n", encoding="utf-8")
                try:
                    proc = subprocess.run(
                        [sys.executable, str(script)],
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_seconds,
                        check=False,
                    )
                    if proc.returncode == 0:
                        passed_checks += 1
                    else:
                        err = (proc.stderr or proc.stdout).strip().splitlines()
                        tail = " | ".join(err[-3:]) if err else f"Exit code {proc.returncode}"
                        diags.append(f"Test execution failed: {tail[:240]}")
                except subprocess.TimeoutExpired:
                    diags.append(f"Test execution timed out after {self.timeout_seconds}s (possible infinite loop).")

        score = passed_checks / max(1, total_checks)
        return VerificationResult(
            passed=(passed_checks == total_checks),
            score=round(score, 4),
            diagnostics=diags,
            checks_passed=passed_checks,
            checks_total=total_checks,
            verifier_name=self.name,
        )


class JSONSchemaVerifier(Verifier):
    """Deterministic JSON syntax, required keys, type contract, and custom predicate verifier."""

    name = "json_schema"

    def __init__(
        self,
        required_keys: list[str] | None = None,
        field_types: dict[str, type | tuple[type, ...]] | None = None,
        custom_predicates: list[tuple[str, Any]] | None = None,
    ) -> None:
        self.required_keys = required_keys or []
        self.field_types = field_types or {}
        self.custom_predicates = custom_predicates or []

    def verify(self, task: str, candidate: str) -> VerificationResult:
        raw = extract_fenced_block(candidate, ("json",))
        # Also attempt slice from first '{' to last '}' if prose wrapped the JSON
        if not raw.startswith(("{", "[")):
            s = raw.find("{")
            e = raw.rfind("}")
            if s != -1 and e > s:
                raw = raw[s : e + 1]

        total = 1 + len(self.required_keys) + len(self.field_types) + len(self.custom_predicates)
        passed = 0
        diags: list[str] = []

        try:
            obj = json.loads(raw)
            passed += 1
        except json.JSONDecodeError as exc:
            return VerificationResult(
                passed=False,
                score=0.0,
                diagnostics=[f"Invalid JSON: {exc.msg} at pos {exc.pos}"],
                checks_passed=0,
                checks_total=total,
                verifier_name=self.name,
            )

        if not isinstance(obj, dict):
            return VerificationResult(
                passed=False,
                score=round(1 / max(1, total), 4),
                diagnostics=[f"Expected JSON object, got {type(obj).__name__}"],
                checks_passed=1,
                checks_total=total,
                verifier_name=self.name,
            )

        for key in self.required_keys:
            if key in obj and obj[key] is not None:
                passed += 1
            else:
                diags.append(f"Missing or null required key `{key}`.")

        for key, expected_t in self.field_types.items():
            if key in obj and isinstance(obj[key], expected_t):
                passed += 1
            else:
                actual = type(obj.get(key)).__name__ if key in obj else "missing"
                diags.append(f"Key `{key}` type mismatch: expected {expected_t}, got {actual}.")

        for desc, pred in self.custom_predicates:
            try:
                if pred(obj):
                    passed += 1
                else:
                    diags.append(f"Constraint failed: {desc}")
            except Exception as exc:
                diags.append(f"Constraint error ({desc}): {exc}")

        return VerificationResult(
            passed=(passed == total),
            score=round(passed / max(1, total), 4),
            diagnostics=diags,
            checks_passed=passed,
            checks_total=total,
            verifier_name=self.name,
        )


class RegexVerifier(Verifier):
    """Deterministic regular-expression compiler and positive/negative case tester."""

    name = "regex"

    def __init__(self, should_match: list[str], should_not_match: list[str], fullmatch: bool = True) -> None:
        self.should_match = should_match
        self.should_not_match = should_not_match
        self.fullmatch = fullmatch

    def verify(self, task: str, candidate: str) -> VerificationResult:
        pat_raw = extract_fenced_block(candidate, ("regex", "re", "text")).splitlines()[0].strip()
        pat_raw = pat_raw.strip("`\"'")
        total = 1 + len(self.should_match) + len(self.should_not_match)
        passed = 0
        diags: list[str] = []

        try:
            compiled = re.compile(pat_raw)
            passed += 1
        except re.error as exc:
            return VerificationResult(
                passed=False,
                score=0.0,
                diagnostics=[f"Invalid regex `{pat_raw}`: {exc}"],
                checks_passed=0,
                checks_total=total,
                verifier_name=self.name,
            )

        fn = compiled.fullmatch if self.fullmatch else compiled.search
        for pos in self.should_match:
            if fn(pos) is not None:
                passed += 1
            else:
                diags.append(f"Failed to match required positive sample: `{pos}`")
        for neg in self.should_not_match:
            if fn(neg) is None:
                passed += 1
            else:
                diags.append(f"Incorrectly matched forbidden negative sample: `{neg}`")

        return VerificationResult(
            passed=(passed == total),
            score=round(passed / max(1, total), 4),
            diagnostics=diags,
            checks_passed=passed,
            checks_total=total,
            verifier_name=self.name,
        )


class RubricChecklistVerifier(Verifier):
    """Deterministic structural & rubric verifier for analysis, writing, and planning outputs."""

    name = "rubric_checklist"

    def __init__(
        self,
        required_headings: list[str] | None = None,
        required_keywords: list[str] | None = None,
        forbidden_patterns: list[str] | None = None,
        min_words: int = 30,
        max_words: int | None = None,
    ) -> None:
        self.required_headings = required_headings or []
        self.required_keywords = required_keywords or []
        self.forbidden_patterns = forbidden_patterns or ["TODO", "TBD", "[insert", "placeholder"]
        self.min_words = min_words
        self.max_words = max_words

    def verify(self, task: str, candidate: str) -> VerificationResult:
        text = candidate.strip()
        words = len(text.split())
        low = text.lower()
        total = (
            1
            + (1 if self.max_words else 0)
            + len(self.required_headings)
            + len(self.required_keywords)
            + 1
        )
        passed = 0
        diags: list[str] = []

        if words >= self.min_words:
            passed += 1
        else:
            diags.append(f"Too short ({words} words < minimum {self.min_words}).")

        if self.max_words:
            if words <= self.max_words:
                passed += 1
            else:
                diags.append(f"Too long ({words} words > maximum {self.max_words}).")

        for h in self.required_headings:
            if h.lower() in low:
                passed += 1
            else:
                diags.append(f"Missing required section/heading `{h}`.")

        for kw in self.required_keywords:
            if kw.lower() in low:
                passed += 1
            else:
                diags.append(f"Missing required concept/keyword `{kw}`.")

        found_forbidden = [p for p in self.forbidden_patterns if p.lower() in low]
        if not found_forbidden:
            passed += 1
        else:
            diags.append(f"Contains unfinished placeholder(s): {', '.join(found_forbidden)}.")

        return VerificationResult(
            passed=(passed == total),
            score=round(passed / max(1, total), 4),
            diagnostics=diags,
            checks_passed=passed,
            checks_total=total,
            verifier_name=self.name,
        )


class ShellCommandVerifier(Verifier):
    """Run any external test/linter command (pytest, go test, tsc, etc.) with {file} placeholder."""

    name = "shell_cmd"

    def __init__(self, command_template: str, file_suffix: str = ".py", timeout_seconds: int = 10) -> None:
        self.command_template = command_template
        self.file_suffix = file_suffix
        self.timeout_seconds = timeout_seconds

    def verify(self, task: str, candidate: str) -> VerificationResult:
        code = extract_fenced_block(candidate)
        with tempfile.TemporaryDirectory() as td:
            fpath = Path(td) / f"candidate{self.file_suffix}"
            fpath.write_text(code, encoding="utf-8")
            cmd = self.command_template.replace("{file}", str(fpath))
            try:
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
                if proc.returncode == 0:
                    return VerificationResult(
                        passed=True,
                        score=1.0,
                        checks_passed=1,
                        checks_total=1,
                        verifier_name=self.name,
                    )
                err_lines = (proc.stderr or proc.stdout).strip().splitlines()
                tail = " | ".join(err_lines[-4:]) if err_lines else f"Exit {proc.returncode}"
                return VerificationResult(
                    passed=False,
                    score=0.0,
                    diagnostics=[f"Command failed (rc={proc.returncode}): {tail[:260]}"],
                    checks_passed=0,
                    checks_total=1,
                    verifier_name=self.name,
                )
            except subprocess.TimeoutExpired:
                return VerificationResult(
                    passed=False,
                    score=0.0,
                    diagnostics=[f"Verification command timed out after {self.timeout_seconds}s"],
                    checks_passed=0,
                    checks_total=1,
                    verifier_name=self.name,
                )
