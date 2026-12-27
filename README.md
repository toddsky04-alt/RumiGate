<div align="center">

# 🧠 RumiGate

**[Research Paper + Tool] When Does Iterative Rumination Help Lower-Tier AI Models?**

Formal Convergence Bounds, Verification-Gated Monotonic Reflection, and Cost-Quality Pareto Scaling — packaged as a **zero-dependency Python CLI, SDK & MCP server**.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/runtime%20deps-0-34d399)](pyproject.toml)
[![Paper PDF](https://img.shields.io/badge/paper-PDF%20%2B%20LaTeX-e11d48)](paper/rumigate_paper.pdf)
[![Korean Paper](https://img.shields.io/badge/논문-한국어%20전문-0284c7)](paper/PAPER.ko.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

---

## The Core Question & Answer

> **Can a cheaper, lower-tier AI model (`gemini-3.8-flash`, `gpt-5-mini`, `claude-haiku-4-5`, or local 3B–8B Ollama) produce better results by repeatedly ruminating on the same task?**

**Our paper proves a sharp two-part answer:**

1. **Blind Rumination FAILS (Theorem 1 — Confirmation Drift Collapse):** Simply telling a weak model *"think again and improve your answer"* without an external anchor causes sycophantic self-doubt ($\beta > \alpha\frac{1-p_0}{p_0}$). In Study 1 ($N{=}10{,}000$), accuracy **collapses from 47.6% → 21.5% (-26.1 pp)** by round 8.
2. **Verification-Gated Monotonic Rumination SUCCEEDS (Theorems 2 & 3):** Coupling **4 Orthogonal Critique Lenses** + a **Monotonic Verification Gate** (never overwriting a verified better candidate) + **Linear $O(K)$ Delta-Memory** + **Early-Exit** eliminates answer corruption ($\beta_{\text{eff}} = 0$ for sound verifiers), lifts accuracy monotonically (**47.5% → 82.9% at $K{=}5$, 90.8% at $K{=}8$**), **doubles** pass rate on 40 real sandboxed multi-domain tasks (**35.0% → 70.0%**), and under **Hybrid Cascade** (escalating only the unsolved 30% tail to a frontier model) achieves **96.4% verified pass rate at 9.0× lower cost than `claude-opus-4-6`**.

---

## Key Empirical Figures (100% Reproducible)

<p align="center">
  <img src="paper/figures/fig1_dynamics.png" alt="Study 1: Lower-Tier Rumination Dynamics" width="94%" />
  <br />
  <em><b>Figure 1 (Study 1):</b> Blind rumination collapses from 47.6% to 21.5%, whereas RumiGate rises monotonically to 82.9% (K=5) and 90.8% (K=8), matching Theorem 2's closed-form bound.</em>
</p>

<p align="center">
  <img src="paper/figures/fig2_phase_boundary.png" alt="Study 2: Verifier Precision Phase Boundary" width="90%" />
  <br />
  <em><b>Figure 2 (Study 2):</b> Exact verifier precision phase transition separating beneficial rumination (green) from harmful drift (red) across false-positive rate ε_fp and recall τ_tp.</em>
</p>

<p align="center">
  <img src="paper/figures/fig3_benchmark_ablation.png" alt="Study 3: 40-Task Sandboxed Benchmark & Ablation" width="96%" />
  <br />
  <em><b>Figure 3 (Study 3):</b> 40 executable tasks across Python AST/tests, JSON schema, Regex, and Technical Rubrics. RumiGate doubles single-pass reliability (35.0% → 70.0%, 0 corruptions) while saving 19.1% input tokens vs O(K²) transcript replay.</em>
</p>

<p align="center">
  <img src="paper/figures/fig4_pareto_cost.png" alt="Study 4: Cost-Quality Pareto Frontier" width="92%" />
  <br />
  <em><b>Figure 4 (Study 4):</b> Cost-quality Pareto frontier across 2026 model tiers. Hybrid Cascade (gpt-5-mini RumiGate + claude-sonnet-4-6 on unsolved tail) reaches 96.4% at $0.587/1k tasks (9.0× cheaper than claude-opus-4-6).</em>
</p>

---

## Read the Paper & Reproduce Everything

- **English Paper (PDF)**: [`paper/rumigate_paper.pdf`](paper/rumigate_paper.pdf)
- **English LaTeX Source & arXiv Bundle**: [`paper/main.tex`](paper/main.tex) · [`paper/references.bib`](paper/references.bib) · [`paper/arxiv_bundle.tar.gz`](paper/arxiv_bundle.tar.gz)
- **Korean Full Paper (한국어 전문)**: [`paper/PAPER.ko.md`](paper/PAPER.ko.md)

Reproduce all 4 studies, numbers, and vector figures in one command:

```bash
git clone https://github.com/toddsky04-alt/RumiGate.git
cd RumiGate
uv run --with pytest pytest -v
make reproduce    # runs Studies 1-4 -> generates PDF/PNG figures
```

---

## Use RumiGate Today (CLI, Python SDK & MCP Server)

### 1. CLI (Works with OpenAI, Anthropic, Gemini & Local Ollama)

```bash
# Synthesize & verify Python code on a cheap model (AST + isolated test execution)
uv run rumigate code "Write def merge_intervals(iv)..." \
  --symbol merge_intervals \
  --test-code "assert merge_intervals([[1,3],[2,6]]) == [[1,6]]" \
  --provider openai --model gpt-5-mini

# Run locally with Ollama (zero API cost!)
uv run rumigate json "Emit a service config JSON with timeout_ms and retries" \
  --require-key service --require-key timeout_ms --require-key retries \
  --provider ollama --model qwen2.5:3b

# Hybrid Cascade: cheap rumination + frontier escalation ONLY if stagnant
uv run rumigate code "Implement an LRU cache" \
  --symbol LRUCache --test-file lru_tests.py \
  --model gpt-5-mini --escalate-model claude-sonnet-4-6
```

### 2. Python SDK

```python
from rumigate import RumiGateEngine, RumiGateConfig
from rumigate.backends import HTTPBackend
from rumigate.verifiers import PythonCodeVerifier

engine = RumiGateEngine(
    backend=HTTPBackend(provider="ollama", model="qwen2.5:3b"),
    verifier=PythonCodeVerifier(
        required_symbols=["fib"],
        test_code="assert fib(0)==0 and fib(10)==55",
    ),
    config=RumiGateConfig(max_rounds=5, delta_memory=True, monotonic_gate=True),
)
result = engine.run("Write def fib(n: int) -> int with ValueError for n < 0.")
print(result.passed, result.best_score, result.rounds_used)
```

### 3. MCP Server (Claude Code, Cursor, Codex, OpenCode)

Offload verifiable generation tasks to cheap/local models directly from your coding agent:

```json
{
  "mcpServers": {
    "rumigate": {
      "command": "rumigate",
      "args": ["mcp"]
    }
  }
}
```

## License

MIT © RumiGate Contributors
