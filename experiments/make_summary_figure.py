"""Build figures/fig00_summary.png -- the one image that carries the project.

This is the figure at the top of the README, and it is written on the assumption
that a reader sees only this and nothing else. It must therefore state the
finding, not merely illustrate it: the peeking inflation curve as the dominant
panel, the recanting rate annotated directly on it, and the fix shown alongside.

Every number here is a constant copied from the experiment outputs rather than
recomputed, because this script is a presentation layer, not an analysis. The
values and their sources are listed in RESULTS below; regenerate them by running
exp02 and exp03 if anything changes.

Run with:
    python experiments/make_summary_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FIG_SUMMARY = REPO_ROOT / "figures" / "fig00_summary.png"
FIGURE_DPI = 150

# --- Measured results, all from exp02 unless noted --------------------------
LOOKS = np.array([1, 2, 3, 5, 7, 14])
FPR = np.array([0.0480, 0.0825, 0.1060, 0.1346, 0.1652, 0.2153])
MC_HALFWIDTH = np.array([0.0042, 0.0054, 0.0060, 0.0067, 0.0073, 0.0081])

NOMINAL_ALPHA = 0.05
RECANTING_RATE = 0.7970
ALPHA_STAR = 0.008807
POCOCK_FPR = 0.0489  # out-of-sample, seed 42
BONFERRONI_FPR = 0.0219
N_SIMS = 10_000

# Armitage, McPherson & Rowe (1969), for reference.
ARMITAGE = {2: 0.083, 5: 0.142, 10: 0.193, 20: 0.246}


def main() -> int:
    fig = plt.figure(figsize=(14, 6.6))
    grid = fig.add_gridspec(1, 3, width_ratios=[2.05, 1.0, 0.95], wspace=0.30)

    ax_main = fig.add_subplot(grid[0, 0])
    ax_recant = fig.add_subplot(grid[0, 1])
    ax_fix = fig.add_subplot(grid[0, 2])

    # ---------------------------------------------------------------------
    # Dominant panel: the inflation curve
    # ---------------------------------------------------------------------
    ax_main.errorbar(
        LOOKS,
        FPR,
        yerr=MC_HALFWIDTH,
        fmt="o-",
        color="#c0392b",
        markersize=8,
        capsize=4,
        linewidth=2.6,
        label="measured, 10,000 A/A simulations",
        zorder=3,
    )
    ax_main.plot(
        list(ARMITAGE),
        list(ARMITAGE.values()),
        "o",
        markerfacecolor="none",
        markeredgecolor="#2c3e50",
        markersize=10,
        markeredgewidth=1.6,
        linestyle="--",
        color="#2c3e50",
        linewidth=1.0,
        alpha=0.75,
        label="Armitage et al. (1969), theory",
        zorder=2,
    )
    ax_main.axhline(
        NOMINAL_ALPHA,
        linestyle="--",
        color="#27ae60",
        linewidth=2.0,
        label="nominal $\\alpha$ = 5%, what you were promised",
        zorder=1,
    )

    ax_main.fill_between(
        LOOKS, NOMINAL_ALPHA, FPR, color="#c0392b", alpha=0.10, zorder=0
    )

    ax_main.annotate(
        "Check daily for two weeks:\n21.5% false positives\n"
        "4.3x what a p-value promised",
        xy=(14, FPR[-1]),
        xytext=(17.2, 0.157),
        fontsize=10.5,
        fontweight="bold",
        color="#c0392b",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#c0392b", linewidth=1.6),
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="white",
            edgecolor="#c0392b",
            alpha=0.96,
        ),
        zorder=6,
    )
    ax_main.annotate(
        "Test once at\nthe planned end:\n4.80% -- correct",
        xy=(1, FPR[0]),
        xytext=(2.4, 0.017),
        fontsize=9.5,
        color="#27ae60",
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#27ae60", linewidth=1.4),
        zorder=6,
    )

    ax_main.text(
        13.2,
        0.035,
        f"and {RECANTING_RATE:.0%} of those early 'wins'\n"
        "were no longer significant\nby the planned endpoint",
        fontsize=10,
        style="italic",
        color="#7b241c",
        ha="center",
        bbox=dict(
            boxstyle="round,pad=0.5", facecolor="#fdedec", edgecolor="#e6b0aa"
        ),
        zorder=6,
    )

    ax_main.set_xlabel("Number of times the experiment was checked", fontsize=11.5)
    ax_main.set_ylabel("False positive rate", fontsize=11.5)
    ax_main.set_title(
        "Peeking at an A/B test inflates the false positive rate",
        fontsize=13,
        fontweight="bold",
    )
    ax_main.set_xlim(0, 21.5)
    ax_main.set_ylim(0, 0.275)
    ax_main.set_xticks([1, 2, 3, 5, 7, 10, 14, 20])
    ax_main.set_xticklabels([str(t) for t in [1, 2, 3, 5, 7, 10, 14, 20]])
    ax_main.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax_main.legend(loc="upper left", fontsize=9.5, framealpha=0.96)
    ax_main.grid(alpha=0.3, linestyle=":")

    # ---------------------------------------------------------------------
    # Middle panel: the recanting rate
    # ---------------------------------------------------------------------
    wedges, _, autotexts = ax_recant.pie(
        [RECANTING_RATE, 1 - RECANTING_RATE],
        colors=["#c0392b", "#95a5a6"],
        startangle=90,
        autopct="%1.0f%%",
        textprops=dict(fontsize=12, fontweight="bold", color="white"),
        wedgeprops=dict(edgecolor="white", linewidth=2),
    )
    ax_recant.set_title(
        "Of the wins found by peeking,\nhow many were real?",
        fontsize=12,
        fontweight="bold",
    )
    ax_recant.legend(
        wedges,
        [
            "evaporated by day 14\n(never real)",
            "still significant\nat day 14",
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.22),
        fontsize=9,
        frameon=False,
    )

    # ---------------------------------------------------------------------
    # Right panel: the fix
    # ---------------------------------------------------------------------
    labels = ["Naive\ndaily", "Bonf.\n$\\alpha/14$", "Pocock\n$\\alpha^*$"]
    values = [FPR[-1], BONFERRONI_FPR, POCOCK_FPR]
    colours = ["#c0392b", "#f39c12", "#27ae60"]

    bars = ax_fix.bar(
        labels, values, color=colours, edgecolor="white", linewidth=1.4
    )
    for bar, value in zip(bars, values):
        ax_fix.annotate(
            f"{value:.1%}",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )

    ax_fix.axhline(
        NOMINAL_ALPHA,
        linestyle="--",
        color="#2c3e50",
        linewidth=1.6,
        label="nominal 5%",
    )
    ax_fix.set_ylabel("False positive rate", fontsize=11)
    ax_fix.set_title(
        "The fix: a boundary\npriced for 14 looks",
        fontsize=12,
        fontweight="bold",
    )
    ax_fix.set_ylim(0, 0.265)
    ax_fix.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax_fix.legend(loc="upper right", fontsize=9)
    ax_fix.grid(alpha=0.3, linestyle=":", axis="y")
    ax_fix.text(
        0.5,
        -0.235,
        f"$\\alpha^* = {ALPHA_STAR:.4f}$, calibrated by\n"
        "simulation and validated\nout-of-sample",
        transform=ax_fix.transAxes,
        fontsize=9,
        ha="center",
        style="italic",
        color="#2c3e50",
    )

    fig.suptitle(
        "How often is an A/B test wrong? Measured on 10,000 simulated experiments "
        "with no real effect",
        fontsize=14.5,
        fontweight="bold",
        y=1.02,
    )

    fig.savefig(FIG_SUMMARY, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {FIG_SUMMARY.relative_to(REPO_ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
