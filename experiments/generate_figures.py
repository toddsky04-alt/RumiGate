"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures from experiments/results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = REPO_ROOT / "experiments" / "results.json"
FIG_DIR = REPO_ROOT / "paper" / "figures"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def _save(fig, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def plot_fig1_dynamics(s1: dict) -> None:
    rounds = s1["rounds"]
    curves = s1["curves"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))

    ax.plot(rounds, curves["rumigate_sound_verifier"], "-o", color="#059669", lw=2.5, label="RumiGate (Sound Verifier, $\\varepsilon_{fp}=0$)")
    ax.plot(rounds, s1["analytical_sound_pct"], ":", color="#064e3b", lw=1.6, label="Theorem 2 Analytical Bound")
    ax.plot(rounds, curves["rumigate_noisy_verifier"], "-s", color="#0284c7", lw=2.2, label="RumiGate (Noisy Verifier, $\\varepsilon_{fp}=0.06, \\tau_{tp}=0.88$)")
    ax.plot(rounds, curves["orthogonal_no_gate"], "--^", color="#d97706", lw=1.9, label="Orthogonal Prompt Only (No Gate)")
    ax.plot(rounds, curves["single_pass"], ":", color="#64748b", lw=1.8, label="Single-Pass Baseline ($p_0=48.0\\%$)")
    ax.plot(rounds, curves["blind_rumination"], "-x", color="#e11d48", lw=2.4, label="Blind Rumination (No Verifier, Theorem 1 Drift)")

    ax.annotate(
        f"Blind collapse: {curves['blind_rumination'][-1]:.1f}%\n(Theorem 1 stationary: {s1['blind_stationary_pct']:.1f}%)",
        xy=(8, curves["blind_rumination"][-1]),
        xytext=(5.2, 34.5),
        fontsize=8.3,
        color="#be123c",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.9, "edgecolor": "#fda4af"},
        arrowprops={"arrowstyle": "->", "color": "#be123c", "lw": 1.1},
    )
    ax.annotate(
        f"RumiGate K=5: {curves['rumigate_sound_verifier'][4]:.1f}%\n(+{curves['rumigate_sound_verifier'][4] - curves['single_pass'][0]:.1f} pp)",
        xy=(5, curves["rumigate_sound_verifier"][4]),
        xytext=(2.3, 88.5),
        fontsize=8.3,
        color="#047857",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.9, "edgecolor": "#6ee7b7"},
        arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.1},
    )

    ax.set_title("Study 1: Lower-Tier Accuracy Dynamics Across Rumination Rounds ($N=10,000$)")
    ax.set_xlabel("Rumination Round $K$")
    ax.set_ylabel("Task Accuracy (%)")
    ax.set_xticks(rounds)
    ax.set_ylim(15, 102)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.95)
    _save(fig, "fig1_dynamics")


def plot_fig2_phase_boundary(s2: dict) -> None:
    eps = np.array(s2["eps_values"])
    tau = np.array(s2["tau_values"])
    grid = np.array(s2["delta_pp_grid"])

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    im = ax.imshow(
        grid,
        origin="lower",
        aspect="auto",
        extent=[eps[0], eps[-1], tau[0], tau[-1]],
        cmap="RdYlGn",
        vmin=-30,
        vmax=38,
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Accuracy Gain over Single-Pass $\\Delta p = p_5 - p_0$ (pp)")

    # Overlay zero-gain contour
    E, T = np.meshgrid(eps, tau)
    cs = ax.contour(E, T, grid, levels=[0.0], colors=["#0f172a"], linewidths=2.4)
    ax.clabel(cs, fmt={0.0: "0 pp Phase Boundary"}, fontsize=8.8, inline=True)

    ax.text(0.05, 0.84, "Beneficial Rumination\nRegime ($\\Delta p > 0$)", fontsize=9.2, weight="bold", color="#064e3b",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#059669"})
    ax.text(0.45, 0.19, "Harmful Drift Regime\n($\\Delta p < 0$, Do Not Ruminate)", fontsize=8.8, weight="bold", color="#9f1239",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#e11d48"})

    ax.set_title("Study 2: Verifier Precision Phase Transition ($\\varepsilon_{fp} \\times \\tau_{tp}$, $K=5$)")
    ax.set_xlabel("Verifier False-Positive Acceptance Rate $\\varepsilon_{fp}$")
    ax.set_ylabel("Verifier True-Positive Recall $\\tau_{tp}$")
    _save(fig, "fig2_phase_boundary")


def plot_fig3_ablation(s3: dict) -> None:
    rows = s3["summary"]
    labels = [r["strategy"] for r in rows]
    pass_rates = [r["pass_rate_pct"] for r in rows]
    avg_in = [r["avg_input_tokens"] for r in rows]
    colors = ["#64748b", "#e11d48", "#8b5cf6", "#f59e0b", "#0284c7", "#059669"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2))
    y = np.arange(len(labels))

    bars1 = ax1.barh(y, pass_rates, color=colors, height=0.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Verified Pass Rate (%)")
    ax1.set_title("A. 40-Task Sandboxed Pass Rate")
    for bar, val, row in zip(bars1, pass_rates, rows):
        extra = f" ({row['answer_corruptions']} corrupt)" if row["answer_corruptions"] > 0 else ""
        ax1.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%{extra}", va="center", fontsize=8.3, weight="bold")

    bars2 = ax2.barh(y, avg_in, color=colors, height=0.6, alpha=0.85)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(labels))
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(avg_in) * 1.25)
    ax2.set_xlabel("Mean Input Tokens per Task")
    ax2.set_title("B. Input Token Efficiency ($O(K)$ vs $O(K^2)$)")
    for bar, val in zip(bars2, avg_in):
        ax2.text(val + max(avg_in) * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.0f} tok", va="center", fontsize=8.3)

    fig.suptitle("Study 3: Multi-Domain Verification Benchmark & Component Ablation (40 Executable Tasks)", fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "fig3_benchmark_ablation")


def plot_fig4_pareto(s4: dict) -> None:
    pts = s4["pareto_points"]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))

    tier_styles = {
        "small_1pass": ("#64748b", "o", "Lower-Tier Single-Pass"),
        "rumigate": ("#059669", "D", "Lower-Tier + RumiGate"),
        "hybrid_cascade": ("#7c3aed", "*", "Hybrid Cascade (RumiGate + Frontier Tail)"),
        "frontier_1pass": ("#dc2626", "s", "Frontier Single-Pass"),
    }

    seen_legend: set[str] = set()
    for p in pts:
        col, mk, leg = tier_styles[p["tier"]]
        sz = 180 if mk == "*" else 80
        lbl = leg if leg not in seen_legend else None
        seen_legend.add(leg)
        ax.scatter(p["usd_per_1k"], p["pass_rate_pct"], c=col, marker=mk, s=sz, label=lbl, zorder=4, edgecolors="white", linewidths=0.7)

    offsets = {
        "gemini-3.8-flash (1-pass)": (6, 8),
        "gpt-5-mini (1-pass)": (6, -13),
        "claude-haiku-4-5 (1-pass)": (-12, 10),
        "gemini-3.8-flash + RumiGate": (-12, 10),
        "gpt-5-mini + RumiGate": (-25, -16),
        "claude-haiku-4-5 + RumiGate": (8, -4),
        "Hybrid Cascade (gpt-5-mini + Sonnet tail)": (8, 4),
        "gpt-5.1 (Frontier 1-pass)": (8, -4),
        "claude-sonnet-4-6 (Frontier 1-pass)": (8, 0),
        "claude-opus-4-6 (Frontier 1-pass)": (-95, 10),
    }
    for p in pts:
        dx, dy = offsets.get(p["label"], (6, 4))
        ax.annotate(p["label"], (p["usd_per_1k"], p["pass_rate_pct"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.8)

    ax.set_xscale("log")
    ax.set_xlim(0.035, 8.5)
    ax.set_ylim(26, 104)
    ax.set_title("Study 4: Cost-Quality Pareto Frontier (USD per 1,000 Tasks, Log Scale)")
    ax.set_xlabel("Estimated API Cost per 1,000 Tasks (USD, log scale — lower is cheaper)")
    ax.set_ylabel("Verified Task Pass Rate (%)")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95)
    _save(fig, "fig4_pareto_cost")


def main() -> int:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    _setup_style()
    plot_fig1_dynamics(data["study1_dynamics"])
    plot_fig2_phase_boundary(data["study2_phase"])
    plot_fig3_ablation(data["study3_benchmark"])
    plot_fig4_pareto(data["study4_pareto"])
    print(f"✓ Generated 4 vector PDF + PNG figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
