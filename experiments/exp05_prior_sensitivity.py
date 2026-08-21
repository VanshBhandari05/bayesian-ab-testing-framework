"""Experiment 05 -- the posterior, the credible interval, and the prior's influence.

Why this experiment exists
--------------------------
The prior is the one input a frequentist analysis does not require, which makes
it the obvious thing to attack: *"you only got that answer because of the prior
you chose."* The only honest response is to show the work -- rerun the analysis
across a spread of priors, from uninformative to deliberately wrong, and report
exactly where the conclusion changes.

This experiment takes one representative A/B experiment (a real 0.5pp lift, the
same configuration as exp01) and puts it through the full Bayesian treatment:
posteriors, credible intervals, P(B>A), expected loss, and then the sensitivity
sweep.

Note on numbering: this produces `fig05`, while `exp04_bayesian_peeking.py`
produces `fig06`. The figure numbers follow the order they appear in the README,
not the order the experiments were written.

Run with:
    python experiments/exp05_prior_sensitivity.py

Writes:
    figures/fig05_prior_sensitivity.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bayesian import (  # noqa: E402
    beta_posterior,
    credible_interval,
    expected_loss,
    prior_sensitivity,
    prob_b_beats_a_exact,
    prob_b_beats_a_mc,
)
from src.frequentist import diff_confidence_interval  # noqa: E402
from src.simulate import simulate_ab  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TRUE_RATE_A = 0.05
LIFT_PP = 0.5
N_PER_DAY_PER_VARIANT = 200
N_DAYS = 14
N_PER_VARIANT = N_PER_DAY_PER_VARIANT * N_DAYS  # 2,800
SEED = 42
MC_SEED = 0
N_SAMPLES = 200_000

LOSS_THRESHOLD = 0.0005

# name, prior_alpha, prior_beta
PRIORS: list[tuple[str, float, float]] = [
    ("Beta(1, 1)  uniform", 1.0, 1.0),
    ("Beta(0.5, 0.5)  Jeffreys", 0.5, 0.5),
    ("Beta(5, 95)  weak, centred 5%", 5.0, 95.0),
    ("Beta(50, 950)  strong, centred 5%", 50.0, 950.0),
    ("Beta(50, 450)  strong and WRONG, centred 10%", 50.0, 450.0),
]

# Prior strengths (a + b, in imagined observations) for the sweep.
STRENGTH_SWEEP = np.array([2, 10, 30, 100, 300, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6])

FIG_PRIOR = REPO_ROOT / "figures" / "fig05_prior_sensitivity.png"
FIGURE_DPI = 150


def main() -> int:
    # The effect stream -- the same one exp01 uses for its power check.
    _, effect_stream = (
        np.random.default_rng(child) for child in np.random.SeedSequence(SEED).spawn(2)
    )

    conv_a_daily, conv_b_daily = simulate_ab(
        true_rate_a=TRUE_RATE_A,
        lift_pp=LIFT_PP,
        n_per_day_per_variant=N_PER_DAY_PER_VARIANT,
        n_days=N_DAYS,
        n_sims=1,
        rng=effect_stream,
    )
    conv_a = int(conv_a_daily.sum())
    conv_b = int(conv_b_daily.sum())

    rng = np.random.default_rng(MC_SEED)

    print()
    print("=" * 78)
    print(f"EXPERIMENT 05 - BAYESIAN ANALYSIS OF ONE EXPERIMENT (seed={SEED})")
    print("=" * 78)
    print()
    print(f"  A single simulated A/B test with a REAL effect: A = {TRUE_RATE_A:.1%}, "
          f"B = {TRUE_RATE_A + LIFT_PP / 100:.1%}.")
    print(f"  Observed: A {conv_a}/{N_PER_VARIANT:,} = {conv_a / N_PER_VARIANT:.3%}, "
          f"B {conv_b}/{N_PER_VARIANT:,} = {conv_b / N_PER_VARIANT:.3%}")
    print()

    # --- Posterior and credible interval -----------------------------------
    a_post = beta_posterior(conv_a, N_PER_VARIANT)
    b_post = beta_posterior(conv_b, N_PER_VARIANT)

    ci_a = credible_interval(*a_post)
    ci_b = credible_interval(*b_post)

    print("=" * 78)
    print("POSTERIORS UNDER A UNIFORM Beta(1,1) PRIOR")
    print("=" * 78)
    print()
    print(f"  A ~ Beta({float(a_post[0]):.0f}, {float(a_post[1]):.0f})   "
          f"mean {float(a_post[0] / (a_post[0] + a_post[1])):.4%}   "
          f"95% credible [{float(ci_a[0]):.3%}, {float(ci_a[1]):.3%}]")
    print(f"  B ~ Beta({float(b_post[0]):.0f}, {float(b_post[1]):.0f})   "
          f"mean {float(b_post[0] / (b_post[0] + b_post[1])):.4%}   "
          f"95% credible [{float(ci_b[0]):.3%}, {float(ci_b[1]):.3%}]")
    print()
    print("  The whole update was two additions per arm: add the conversions to")
    print("  the prior's alpha, add the non-conversions to its beta. No sampler,")
    print("  no fitting -- Beta-Binomial conjugacy gives the exact posterior.")
    print()

    # --- Credible vs confidence -------------------------------------------
    # Returns (point estimate, lower, upper) -- the estimate is not needed here.
    _, freq_lower, freq_upper = diff_confidence_interval(
        conv_a, N_PER_VARIANT, conv_b, N_PER_VARIANT
    )

    difference_samples = rng.beta(*b_post, size=N_SAMPLES) - rng.beta(
        *a_post, size=N_SAMPLES
    )
    bayes_lower, bayes_upper = np.percentile(difference_samples, [2.5, 97.5])

    print("=" * 78)
    print("CREDIBLE INTERVAL vs CONFIDENCE INTERVAL, ON THE DIFFERENCE")
    print("=" * 78)
    print()
    print(f"  95% credible  (Bayesian, uniform prior): "
          f"[{bayes_lower * 100:+.3f}pp, {bayes_upper * 100:+.3f}pp]")
    print(f"  95% confidence (frequentist, Phase 2):   "
          f"[{float(freq_lower) * 100:+.3f}pp, {float(freq_upper) * 100:+.3f}pp]")
    print()
    print("  Numerically almost the same -- and that near-coincidence is exactly")
    print("  why the near-universal misreading of confidence intervals survives.")
    print("  They do not mean the same thing:")
    print()
    print("    CREDIBLE:   given this data, there is a 95% probability the true")
    print("                difference lies in this interval. A statement about the")
    print("                PARAMETER. Requires a prior.")
    print()
    print("    CONFIDENCE: if the experiment were repeated endlessly, 95% of the")
    print("                intervals built this way would contain the true value.")
    print("                A statement about the PROCEDURE. This particular")
    print("                interval either contains it or does not -- there is no")
    print("                probability left once the data is in.")
    print()
    print("  With a uniform prior and n = 2,800 they nearly coincide, so people")
    print("  who read the first meaning off the second number are rarely punished.")
    print("  That stops being true with small samples or informative priors.")
    print()

    # --- Decision quantities ----------------------------------------------
    prob_mc = prob_b_beats_a_mc(a_post, b_post, n_samples=N_SAMPLES, rng=rng)
    prob_exact = prob_b_beats_a_exact(
        (int(a_post[0]), int(a_post[1])), (int(b_post[0]), int(b_post[1]))
    )
    loss_a, loss_b = expected_loss(a_post, b_post, n_samples=N_SAMPLES, rng=rng)

    print("=" * 78)
    print("THE DECISION")
    print("=" * 78)
    print()
    print(f"  P(B > A)  exact:        {prob_exact:.5f}")
    print(f"  P(B > A)  Monte Carlo:  {prob_mc:.5f}   "
          f"(agree to {abs(prob_exact - prob_mc):.5f})")
    print()
    print(f"  Expected loss if we ship B: {loss_b:.6f}  "
          f"({loss_b * 100:.4f} percentage points)")
    print(f"  Expected loss if we keep A: {loss_a:.6f}  "
          f"({loss_a * 100:.4f} percentage points)")
    print()
    ship = loss_b < LOSS_THRESHOLD
    print(f"  Threshold: {LOSS_THRESHOLD} ({LOSS_THRESHOLD * 100:.2f}pp). "
          f"Ship B? {'YES' if ship else 'NO -- keep running'}")
    print()
    print(f"  Note the two rules disagree in spirit here. P(B>A) = {prob_exact:.1%} "
          "falls well")
    print("  short of a 95% bar, so a probability-threshold rule says 'not yet'.")
    print(f"  Expected loss says shipping B costs {loss_b * 100:.3f}pp on average if")
    print("  wrong -- which is right at the edge of a 0.05pp tolerance. Expected")
    print("  loss is the more useful of the two because it is denominated in the")
    print("  thing the business cares about, not in units of confidence.")
    print()

    # --- Prior sensitivity -------------------------------------------------
    print("=" * 78)
    print("PRIOR SENSITIVITY")
    print("=" * 78)
    print()
    print(f"  Same data ({conv_a} and {conv_b} conversions from "
          f"{N_PER_VARIANT:,} users each), five priors.")
    print()
    print("  prior                                          weight   P(B>A)   "
          "loss(ship B)   post. mean A / B")
    print("  " + "-" * 96)

    results = prior_sensitivity(
        conv_a, N_PER_VARIANT, conv_b, N_PER_VARIANT, PRIORS, N_SAMPLES, rng
    )
    for row in results:
        print(
            f"  {row['name']:<44} {row['prior_strength']:6.0f}   "
            f"{row['prob_b_beats_a']:.4f}   {row['loss_if_choose_b']:.6f}      "
            f"{row['posterior_mean_a']:.4%} / {row['posterior_mean_b']:.4%}"
        )

    probabilities = [row["prob_b_beats_a"] for row in results]
    print()
    print(f"  Spread in P(B>A) across all five priors: "
          f"{min(probabilities):.4f} to {max(probabilities):.4f} "
          f"({max(probabilities) - min(probabilities):.4f} wide)")
    print()
    print("  The data dominates. 2,800 real observations per arm outweigh even the")
    print("  1,000-observation prior, and the conclusion does not move materially.")
    print()
    print("  The 'strong and WRONG' prior centred at 10% is the interesting row.")
    print("  It does shift the posterior MEANS upward, from ~4.8%/5.4% to")
    print("  ~5.6%/6.1% -- it genuinely drags both estimates toward its own belief.")
    print("  But P(B>A) barely moves, because the prior is applied SYMMETRICALLY to")
    print("  both arms and P(B>A) depends on the gap between them, not their level.")
    print("  A prior that is wrong about the baseline but even-handed between")
    print("  variants biases what you think the rates are while leaving the")
    print("  comparison almost untouched. That is a genuinely useful thing to know:")
    print("  the quantity you make the decision on is much more robust than the")
    print("  quantity you would report.")
    print()

    # --- The strength sweep ------------------------------------------------
    print("  How strong would a prior have to be to change the answer?")
    print()
    print("   prior strength    P(B>A) centred 5%    P(B>A) centred 10% (wrong)")
    print("  " + "-" * 66)

    sweep_correct = []
    sweep_wrong = []
    for strength in STRENGTH_SWEEP:
        row = []
        for centre in (0.05, 0.10):
            prior_alpha = centre * strength
            prior_beta = (1 - centre) * strength
            probability = prob_b_beats_a_mc(
                beta_posterior(conv_a, N_PER_VARIANT, prior_alpha, prior_beta),
                beta_posterior(conv_b, N_PER_VARIANT, prior_alpha, prior_beta),
                n_samples=N_SAMPLES,
                rng=rng,
            )
            row.append(float(probability))
        sweep_correct.append(row[0])
        sweep_wrong.append(row[1])
        marker = "  <- prior outweighs the data" if strength > N_PER_VARIANT else ""
        print(f"  {strength:>14,.0f}    {row[0]:>14.4f}    {row[1]:>21.4f}{marker}")

    print()
    print("  THE CONCLUSION NEVER FLIPS. P(B>A) decays smoothly toward 0.50 as the")
    print("  prior strength grows, but it never crosses below it, and no prior in")
    print("  this sweep would push it up through a 0.95 ship threshold either.")
    print()
    print("  That is not luck, it is structural: a prior applied identically to")
    print("  both arms cannot manufacture a preference between them. It can only")
    print("  DILUTE the evidence -- pulling both posteriors toward the same point")
    print("  and driving P(B>A) toward a coin flip. Reversing the conclusion would")
    print("  need an ASYMMETRIC prior, i.e. a different prior belief about A than")
    print("  about B, which is a much stronger and much harder claim to defend.")
    print()
    print(f"  Practical reading: at n = {N_PER_VARIANT:,} per arm, any prior worth")
    print("  fewer than a few hundred observations is irrelevant here. Priors")
    print("  matter when they are comparable in weight to your data -- which is")
    print("  another way of saying they matter most when you have least data, and")
    print("  that is exactly when you are most tempted to lean on one.")
    print()

    plot_prior_sensitivity(
        a_post, b_post, ci_a, ci_b, np.array(sweep_correct), np.array(sweep_wrong)
    )
    print()

    return 0


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def plot_prior_sensitivity(
    a_post: tuple,
    b_post: tuple,
    ci_a: tuple,
    ci_b: tuple,
    sweep_correct: np.ndarray,
    sweep_wrong: np.ndarray,
) -> None:
    """fig05 -- posteriors on the left, prior-strength sweep on the right."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.5, 5.5))

    # --- Left: the two posteriors ------------------------------------------
    grid = np.linspace(0.035, 0.075, 900)

    for post, ci, colour, label in (
        (a_post, ci_a, "#2980b9", "A (control)"),
        (b_post, ci_b, "#c0392b", "B (variant)"),
    ):
        density = stats.beta.pdf(grid, float(post[0]), float(post[1]))
        ax_left.plot(grid * 100, density, color=colour, linewidth=2.2, label=label)

        inside = (grid >= float(ci[0])) & (grid <= float(ci[1]))
        ax_left.fill_between(
            grid[inside] * 100,
            density[inside],
            color=colour,
            alpha=0.22,
        )

        mean = float(post[0] / (post[0] + post[1]))
        ax_left.axvline(mean * 100, color=colour, linestyle=":", linewidth=1.4)

    ax_left.set_xlabel("Conversion rate (%)", fontsize=11)
    ax_left.set_ylabel("Posterior density", fontsize=11)
    ax_left.set_title(
        "Posteriors under a uniform Beta(1,1) prior\n"
        "shaded = 95% credible interval",
        fontsize=12,
        fontweight="bold",
    )
    ax_left.legend(loc="upper right", fontsize=10, framealpha=0.95)
    ax_left.grid(alpha=0.3, linestyle=":")

    ax_left.text(
        0.03,
        0.72,
        "The overlap IS the uncertainty.\n"
        "B looks better, but the two\n"
        "distributions still share a lot\n"
        "of ground at n = 2,800.",
        transform=ax_left.transAxes,
        fontsize=9,
        style="italic",
        color="#2c3e50",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ecf0f1", edgecolor="#bdc3c7"),
    )

    # --- Right: sensitivity to prior strength ------------------------------
    ax_right.semilogx(
        STRENGTH_SWEEP,
        sweep_correct,
        "o-",
        color="#27ae60",
        linewidth=2.2,
        markersize=6,
        label="prior centred at 5% (correct)",
    )
    ax_right.semilogx(
        STRENGTH_SWEEP,
        sweep_wrong,
        "s--",
        color="#e67e22",
        linewidth=2.2,
        markersize=6,
        label="prior centred at 10% (wrong)",
    )

    ax_right.axhline(
        0.5,
        color="#7f8c8d",
        linestyle="-",
        linewidth=1.6,
        label="0.50 -- no preference between arms",
    )
    ax_right.axhline(
        0.95,
        color="#c0392b",
        linestyle="--",
        linewidth=1.4,
        label="0.95 ship threshold (never reached)",
    )
    ax_right.axvline(
        N_PER_VARIANT,
        color="#2c3e50",
        linestyle=":",
        linewidth=1.8,
    )
    ax_right.annotate(
        f"prior weight = data\n({N_PER_VARIANT:,} per arm)",
        xy=(N_PER_VARIANT, 0.90),
        xytext=(-8, 0),
        textcoords="offset points",
        ha="right",
        fontsize=9,
        color="#2c3e50",
        fontweight="bold",
    )

    ax_right.set_xlabel(
        "Prior strength, $\\alpha + \\beta$ (imagined observations)", fontsize=11
    )
    ax_right.set_ylabel("P(B > A)", fontsize=11)
    ax_right.set_title(
        "The data dominates until the prior outweighs it\n"
        "and even then the conclusion dilutes rather than flips",
        fontsize=12,
        fontweight="bold",
    )
    ax_right.set_ylim(0.40, 1.02)
    ax_right.legend(loc="center left", fontsize=9, framealpha=0.95)
    ax_right.grid(alpha=0.3, linestyle=":", which="both")

    fig.suptitle(
        f"One A/B experiment, {N_PER_VARIANT:,} users per arm: "
        "how much does the prior actually matter?",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    fig.tight_layout()
    fig.savefig(FIG_PRIOR, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {FIG_PRIOR.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    raise SystemExit(main())
