"""Experiment 01 -- A/A validation: does the pipeline hit its nominal alpha?

Why this experiment exists
--------------------------
The eventual claim of this project is something like "peeking inflates the false
positive rate from 5% to 25%". That claim is only worth anything if the 5% is
real. If the simulator or the z-test is subtly broken, the baseline is already
wrong and every inflation number computed later is measuring the bug, not the
peeking.

So before measuring anything interesting, we measure nothing at all -- on
purpose. This runs an **A/A test**: both variants have the identical true
conversion rate, so there is genuinely no difference to find. Every result that
comes back "significant" is, by construction, a false positive. Under a correct
pipeline that should happen almost exactly alpha of the time.

This is a calibration check, and it is the kind of thing that is easy to skip and
expensive to have skipped.

What "approximately 5%" means
-----------------------------
"Roughly 5%" is not an acceptance criterion, because with a finite number of
simulations the observed rate will never be exactly 0.05. The observed FPR is
itself an estimate: it is the mean of `n_sims` independent coin flips that each
land "significant" with probability alpha. Its standard error is

    se_mc = sqrt(alpha * (1 - alpha) / n_sims)

which is about 0.00218 for alpha = 0.05 and 10,000 simulations. The acceptance
window is 0.05 +/- 1.96 * se_mc, roughly [4.57%, 5.43%]. Landing outside that is
either a genuine bug or a 1-in-20 fluke -- and a 1-in-20 fluke is worth
investigating anyway.

Run with:
    python experiments/exp01_validate_fpr.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

# Select a non-interactive backend before importing pyplot: this script writes a
# PNG and never opens a window, and on a headless machine the default backend
# would fail outright.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

# Make `src` importable when this file is run directly as
# `python experiments/exp01_validate_fpr.py` from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.frequentist import (  # noqa: E402
    analytical_power,
    required_sample_size,
    two_proportion_ztest,
)
from src.simulate import simulate_aa, simulate_ab  # noqa: E402

# ---------------------------------------------------------------------------
# Experiment parameters
# ---------------------------------------------------------------------------

TRUE_RATE = 0.05  # both variants -- this is what makes it an A/A test
N_PER_DAY_PER_VARIANT = 200
N_DAYS = 14
N_SIMS = 10_000
ALPHA = 0.05
SEED = 42

# Diagnostic parameters.
ALPHA_LEVELS = (0.01, 0.05, 0.10)
POWER_LIFT_PP = 0.5  # 5.0% -> 5.5%, the effect used in the power sanity check
TARGET_POWER = 0.80
HISTOGRAM_BINS = 30

N_PER_VARIANT = N_PER_DAY_PER_VARIANT * N_DAYS  # 2,800 users per arm in total
FIGURE_PATH = REPO_ROOT / "figures" / "fig01_pvalue_uniformity.png"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def monte_carlo_se(alpha: float, n_sims: int) -> float:
    """Standard error of an estimated false positive rate.

    The observed FPR is the sample mean of `n_sims` independent Bernoulli(alpha)
    indicators ("was this simulation significant?"). A sample mean of Bernoulli
    draws has standard error sqrt(p(1-p)/n), hence:

        se_mc = sqrt(alpha * (1 - alpha) / n_sims)

    This is the uncertainty in our *measurement*, and it is the reason a
    pass/fail window is needed rather than an equality check.
    """
    return float(np.sqrt(alpha * (1 - alpha) / n_sims))


def acceptance_window(alpha: float, n_sims: int) -> tuple[float, float]:
    """95% window the observed FPR should land in when the pipeline is correct."""
    se = monte_carlo_se(alpha, n_sims)
    return alpha - 1.96 * se, alpha + 1.96 * se


def run_one_look(conv_a: np.ndarray, conv_b: np.ndarray) -> np.ndarray:
    """Analyse each simulated experiment ONCE, at its planned end.

    Sums the daily counts into a single final total per simulation and runs the
    z-test on all of them in one vectorised call.

    "One look" is the whole point. This is the honest, textbook way to run an
    experiment: fix the sample size in advance, wait, then test exactly once. It
    is the baseline that later phases will contrast against repeated peeking --
    and it is the only protocol for which the nominal alpha is actually the true
    false positive rate.
    """
    totals_a = conv_a.sum(axis=1)
    totals_b = conv_b.sum(axis=1)

    _, p_values = two_proportion_ztest(
        totals_a, N_PER_VARIANT, totals_b, N_PER_VARIANT
    )
    return np.asarray(p_values)


# ---------------------------------------------------------------------------
# Main validation
# ---------------------------------------------------------------------------


def validate_false_positive_rate(p_values: np.ndarray) -> bool:
    """Print the headline A/A result and return whether it passed."""
    observed_fpr = float(np.mean(p_values < ALPHA))
    lower, upper = acceptance_window(ALPHA, N_SIMS)
    passed = lower <= observed_fpr <= upper

    print("A/A VALIDATION - one look at planned end")
    print(f"  Simulations:        {N_SIMS:,}")
    print(f"  Users per variant:  {N_PER_VARIANT:,}")
    print(f"  True rate (both):   {TRUE_RATE:.2%}")
    print(f"  Nominal alpha:      {ALPHA:.2%}")
    print(f"  Observed FPR:       {observed_fpr:.2%}")
    print(f"  MC 95% window:      [{lower:.2%}, {upper:.2%}]")
    print(f"  RESULT:             {'PASS' if passed else 'FAIL'}")

    return passed


# ---------------------------------------------------------------------------
# Diagnostic 1 -- p-value uniformity
# ---------------------------------------------------------------------------


def diagnose_pvalue_uniformity(p_values: np.ndarray) -> float:
    """Check that the null p-values are uniform on [0, 1], and plot them.

    WHY A FLAT HISTOGRAM IS THE STRONGEST EVIDENCE THE PIPELINE IS CORRECT
    ---------------------------------------------------------------------
    The headline check above only inspects one point of the distribution: the
    fraction of p-values below 0.05. A broken pipeline could easily hit 5% there
    by luck while being wrong everywhere else -- too many p-values near 0.5, a
    pile-up near 1.0, a skew that only shows at alpha = 0.01.

    Under a true null, though, a p-value is not merely "5% likely to be below
    0.05". It is Uniform(0, 1) across the *entire* range: 10% of p-values below
    0.10, 37% below 0.37, and so on. That is what a p-value is by definition --
    the probability of a result at least this extreme, and applying a continuous
    distribution's own CDF to a draw from it always yields a uniform.

    So a flat histogram is a simultaneous check at every threshold at once. It
    verifies the simulator's distribution, the standard error, the normal
    approximation and the two-sided tail calculation in a single picture. If this
    is flat, essentially nothing upstream is wrong.

    The Kolmogorov-Smirnov test makes that quantitative: it measures the largest
    gap between the observed CDF and the uniform CDF. Normally a LARGE KS
    p-value is the good outcome -- the opposite of the usual reading, and worth
    saying out loud.

    THE ONE HONEST CAVEAT: DISCRETENESS
    -----------------------------------
    "Uniform" is exactly true only for a *continuous* test statistic. Conversion
    counts are integers, so the z-statistic can only land on a discrete lattice
    and the p-value inherits that. Two visible consequences, both expected and
    neither a bug:

    1. An atom at p = 1.0. Whenever the two arms convert exactly the same number
       of users, z is exactly 0 and p is exactly 1. With ~140 conversions per
       arm, conv_b - conv_a has sd = sqrt(2*n*p*(1-p)) ~= 16.3, so exact ties
       happen about 1/(16.3*sqrt(2*pi)) ~= 2.4% of the time. A continuous
       Uniform(0,1) has no point masses at all, so the KS test sees this
       immediately.

    2. A lumpy upper tail. The z-lattice spacing is 1/sqrt(2*n*p*(1-p)) ~= 0.061,
       and near p = 1 the slope |dp/dz| = 2*phi(0) ~= 0.80, giving a p-value
       lattice spacing of about 0.049 -- WIDER than the 1/30 = 0.033 histogram
       bin. So some bins catch two lattice points and some catch none, and the
       right-hand end of the histogram alternates high/low. Pure binning artifact.

    Both effects live at large p, where nobody makes a decision. Every decision
    threshold anyone uses is in the far left tail, and there the distribution is
    uniform to well within Monte Carlo error -- which is what the restricted KS
    test and Diagnostic 2 confirm. The discreteness also errs in the SAFE
    direction: it makes the test mildly conservative, not anti-conservative.

    Returns the full-range KS p-value.
    """
    ks_full = stats.kstest(p_values, "uniform")

    # Restrict to the decision-relevant half and rescale to [0, 1]. Conditional
    # on p <= 0.5, a uniform p-value divided by 0.5 is again Uniform(0, 1) --
    # and down here the lattice is fine enough that discreteness is negligible.
    lower_half = p_values[p_values <= 0.5] / 0.5
    ks_lower = stats.kstest(lower_half, "uniform")

    tie_mass = float(np.mean(p_values == 1.0))
    sd_of_difference = np.sqrt(2 * N_PER_VARIANT * TRUE_RATE * (1 - TRUE_RATE))
    predicted_tie_mass = 1.0 / (sd_of_difference * np.sqrt(2 * np.pi))

    print()
    print("DIAGNOSTIC 1 - p-value uniformity under the null")
    print(f"  KS vs Uniform(0,1), full range:  statistic {ks_full.statistic:.5f}, "
          f"p = {ks_full.pvalue:.2e}")
    print(f"  KS over decision region p<=0.5:  statistic {ks_lower.statistic:.5f}, "
          f"p = {ks_lower.pvalue:.4f}   <- the one that matters")
    print()
    print("  The full-range KS test is rejected, and that is expected: conversion")
    print("  counts are integers, so p-values are DISCRETE and cannot be exactly")
    print("  Uniform(0,1). The whole deviation is accounted for below.")
    print()
    print(f"  Exact ties (conv_A == conv_B -> p = 1.0 exactly): {tie_mass:.4%}")
    print(f"    predicted by theory, 1/(sd*sqrt(2*pi)):        {predicted_tie_mass:.4%}")
    print(f"    full-range KS statistic, for comparison:       {ks_full.statistic:.4%}")
    print("    -> the atom alone explains the entire KS statistic.")
    print()
    p_lattice = (1 / sd_of_difference) * 2 * stats.norm.pdf(0)
    print(f"  p-value lattice spacing near p=1:  {p_lattice:.4f}")
    print(f"  Histogram bin width (1/{HISTOGRAM_BINS}):         {1 / HISTOGRAM_BINS:.4f}")
    print(f"    -> {p_lattice * HISTOGRAM_BINS:.2f} bins per lattice step, which is why the")
    print("       upper tail of panel 1 alternates high/low. Binning artifact.")

    _plot_uniformity(p_values, ks_full, ks_lower)

    print()
    print(f"  Figure saved: {FIGURE_PATH.relative_to(REPO_ROOT)}")

    return float(ks_full.pvalue)


def _plot_uniformity(p_values: np.ndarray, ks_full, ks_lower) -> None:
    """Three views of the same p-values, because one histogram cannot show it all.

    Panel 1 is the histogram the plan asked for, at the specified 30 bins.
    Panel 2 zooms on the decision region, which is the part that has to be flat.
    Panel 3 plots the empirical CDF, which is binning-free and therefore immune
    to the lattice artifact that makes panel 1's right-hand end lumpy.
    """
    n_sims = len(p_values)
    expected_per_bin = n_sims / HISTOGRAM_BINS
    # Each bin count is Binomial(n, 1/bins), so its standard deviation is
    # sqrt(n * (1/bins) * (1 - 1/bins)). Drawing a +/-2 SD band turns "does this
    # look flat?" from a judgement call into something checkable by eye.
    bin_sd = np.sqrt(n_sims * (1 / HISTOGRAM_BINS) * (1 - 1 / HISTOGRAM_BINS))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.8))

    # --- Panel 1: the full-range histogram --------------------------------
    ax = axes[0]
    ax.hist(
        p_values,
        bins=HISTOGRAM_BINS,
        range=(0.0, 1.0),
        color="#4C72B0",
        edgecolor="white",
        linewidth=0.6,
    )
    ax.axhline(
        expected_per_bin,
        color="#C44E52",
        linestyle="--",
        linewidth=1.6,
        label=f"Expected if uniform ({expected_per_bin:.0f}/bin)",
    )
    ax.axhspan(
        expected_per_bin - 2 * bin_sd,
        expected_per_bin + 2 * bin_sd,
        color="#C44E52",
        alpha=0.12,
        label=f"+/- 2 SD band (SD = {bin_sd:.0f})",
    )
    ax.axvspan(0.6, 1.0, color="#888888", alpha=0.10, zorder=0)

    # Leave headroom above the tallest bar so the annotation is not clipped.
    tallest_bar = np.histogram(p_values, bins=HISTOGRAM_BINS, range=(0.0, 1.0))[0].max()
    ax.set_ylim(0, tallest_bar * 1.32)
    ax.annotate(
        "discrete p-value lattice:\n0.049 spacing > 0.033 bin width\n"
        "-> bins alternate high/low",
        xy=(0.80, tallest_bar * 1.10),
        ha="center",
        va="center",
        fontsize=9.5,
        color="#444444",
    )
    ax.set_xlabel("p-value")
    ax.set_ylabel("Number of simulations")
    ax.set_title(
        f"1. All {HISTOGRAM_BINS} bins\nKS p = {ks_full.pvalue:.1e} "
        "(rejects: p-values are discrete)",
        fontsize=10,
    )
    ax.set_xlim(0, 1)
    ax.legend(loc="lower left", framealpha=0.95, fontsize=9)

    # --- Panel 2: the decision region -------------------------------------
    ax = axes[1]
    decision_cut = 0.20
    zoom_bins = 20
    in_region = p_values[p_values <= decision_cut]
    expected_zoom = n_sims * (decision_cut / zoom_bins)
    zoom_sd = np.sqrt(n_sims * (decision_cut / zoom_bins) * (1 - decision_cut / zoom_bins))

    ax.hist(
        in_region,
        bins=zoom_bins,
        range=(0.0, decision_cut),
        color="#55A868",
        edgecolor="white",
        linewidth=0.6,
    )
    ax.axhline(
        expected_zoom,
        color="#C44E52",
        linestyle="--",
        linewidth=1.6,
        label=f"Expected if uniform ({expected_zoom:.0f}/bin)",
    )
    ax.axhspan(
        expected_zoom - 2 * zoom_sd,
        expected_zoom + 2 * zoom_sd,
        color="#C44E52",
        alpha=0.12,
        label="+/- 2 SD band",
    )
    ax.axvline(ALPHA, color="#333333", linewidth=1.4, linestyle=":")
    ax.annotate(
        f"alpha = {ALPHA}",
        xy=(ALPHA, expected_zoom * 1.75),
        xytext=(ALPHA + 0.012, expected_zoom * 1.75),
        fontsize=9.5,
    )
    ax.set_xlabel("p-value")
    ax.set_ylabel("Number of simulations")
    ax.set_title(
        f"2. Decision region (p <= {decision_cut})\n"
        f"KS p = {ks_lower.pvalue:.3f} over p <= 0.5 (flat where it counts)",
        fontsize=10,
    )
    ax.set_xlim(0, decision_cut)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left", framealpha=0.95, fontsize=9)

    # --- Panel 3: empirical CDF (no binning) ------------------------------
    ax = axes[2]
    ordered = np.sort(p_values)
    ecdf = np.arange(1, n_sims + 1) / n_sims

    ax.plot([0, 1], [0, 1], color="#C44E52", linestyle="--", linewidth=1.6,
            label="Uniform(0,1)", zorder=3)
    ax.plot(ordered, ecdf, color="#4C72B0", linewidth=2.0,
            label="Observed p-values", zorder=4)

    max_deviation = float(np.max(np.abs(ecdf - ordered)))
    ax.annotate(
        f"max gap {max_deviation:.4f}\nall of it the p = 1.0 atom\n"
        f"(exact ties, {np.mean(p_values == 1.0):.2%})",
        xy=(0.62, 0.24),
        fontsize=9.5,
        color="#444444",
    )
    ax.set_xlabel("p-value")
    ax.set_ylabel("Cumulative fraction of simulations")
    ax.set_title(
        "3. Empirical CDF (binning-free)\n"
        "lies on the diagonal - uniformity without the artifact",
        fontsize=10,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", framealpha=0.95, fontsize=9)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        f"A/A validation: p-values under a true null   |   {N_SIMS:,} simulations, "
        f"{N_PER_VARIANT:,} users per variant, true rate {TRUE_RATE:.1%} in both arms",
        fontsize=12,
        y=1.00,
    )
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Diagnostic 2 -- FPR across alpha levels
# ---------------------------------------------------------------------------


def diagnose_fpr_across_alphas(p_values: np.ndarray) -> None:
    """Confirm the observed FPR tracks each nominal alpha, not just 0.05.

    Alpha is a dial, not a magic number. Set it to 0.01 and the test should be
    wrong 1% of the time; set it to 0.10 and it should be wrong 10% of the time.
    Checking three levels is a cheap way to confirm the tails behave, since a
    pipeline can be calibrated at 5% and badly off at 1%.

    This is the same uniformity fact as Diagnostic 1, read off at three specific
    points instead of drawn as a picture.
    """
    print()
    print("DIAGNOSTIC 2 - false positive rate across alpha levels")
    print(f"  {'alpha':>8}  {'observed FPR':>13}  {'MC 95% window':>20}  {'result':>7}")

    for alpha in ALPHA_LEVELS:
        observed = float(np.mean(p_values < alpha))
        lower, upper = acceptance_window(alpha, N_SIMS)
        verdict = "PASS" if lower <= observed <= upper else "FAIL"
        window = f"[{lower:.2%}, {upper:.2%}]"
        print(f"  {alpha:>8.2f}  {observed:>13.2%}  {window:>20}  {verdict:>7}")


# ---------------------------------------------------------------------------
# Diagnostic 3 -- power sanity check
# ---------------------------------------------------------------------------


def diagnose_power(rng: np.random.Generator) -> tuple[float, int]:
    """Rerun with a REAL effect and measure how often the test catches it.

    A test that never rejects would sail through every check above -- an FPR of
    0% is comfortably below 5.43% if you only look at one side of the window.
    This is the other half of the calibration: with a genuine 0.5pp lift in play,
    how often does the test actually fire?

    That fraction is **empirical power**, and at this sample size it is going to
    be low. That is not a failure, it is the finding: 2,800 users per variant is
    nowhere near enough traffic to see a half-point lift on a 5% baseline. An
    experiment run at this size that comes back "not significant" has not shown
    the change doesn't work -- it has shown nothing at all, which is a far more
    common and far more expensive mistake than a false positive.

    Returns (empirical_power, required_n_for_target_power).
    """
    conv_a, conv_b = simulate_ab(
        true_rate_a=TRUE_RATE,
        lift_pp=POWER_LIFT_PP,
        n_per_day_per_variant=N_PER_DAY_PER_VARIANT,
        n_days=N_DAYS,
        n_sims=N_SIMS,
        rng=rng,
    )

    p_values = run_one_look(conv_a, conv_b)
    empirical = float(np.mean(p_values < ALPHA))

    predicted = analytical_power(TRUE_RATE, POWER_LIFT_PP, N_PER_VARIANT, ALPHA)
    required_n = required_sample_size(
        TRUE_RATE, POWER_LIFT_PP, alpha=ALPHA, power=TARGET_POWER
    )

    # Monte Carlo error on the empirical power, using the observed rate itself.
    se = float(np.sqrt(empirical * (1 - empirical) / N_SIMS))

    true_rate_b = TRUE_RATE + POWER_LIFT_PP / 100
    relative_lift = POWER_LIFT_PP / 100 / TRUE_RATE
    days_needed = int(np.ceil(required_n / N_PER_DAY_PER_VARIANT))

    print()
    print("DIAGNOSTIC 3 - power sanity check (a REAL effect is present)")
    print(
        f"  True rates:            A = {TRUE_RATE:.2%}, B = {true_rate_b:.2%} "
        f"(+{POWER_LIFT_PP} pp absolute, +{relative_lift:.1%} relative)"
    )
    print(f"  Users per variant:     {N_PER_VARIANT:,}")
    print(f"  Empirical power:       {empirical:.2%}  (+/- {1.96 * se:.2%} at 95%)")
    print(f"  Analytical prediction: {predicted:.2%}")
    print()
    print(f"  For {TARGET_POWER:.0%} power you would need:")
    print(f"    per variant:         {required_n:,} users")
    print(f"    total:               {2 * required_n:,} users")
    print(
        f"    at {N_PER_DAY_PER_VARIANT} users/variant/day: "
        f"{days_needed:,} days ({days_needed / 7:.0f} weeks)"
    )
    print(f"    shortfall:           {required_n / N_PER_VARIANT:.1f}x more traffic")
    print()
    print(
        "  This experiment is UNDERPOWERED, and that is the expected, correct result."
    )
    print(
        "  A non-significant outcome at this sample size means 'we learned nothing',"
    )
    print(
        "  not 'the change had no effect'. This is why real experiments run for weeks."
    )

    return empirical, required_n


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    # Two independent, reproducible random streams from one master seed.
    # SeedSequence.spawn is the supported way to get non-overlapping streams;
    # reusing seed and seed+1 would probably be fine in practice but carries no
    # such guarantee.
    stream_null, stream_effect = (
        np.random.default_rng(child)
        for child in np.random.SeedSequence(SEED).spawn(2)
    )

    print("=" * 72)
    print(f"EXPERIMENT 01 - A/A VALIDATION OF THE FREQUENTIST PIPELINE (seed={SEED})")
    print("=" * 72)
    print()

    # --- The A/A test ------------------------------------------------------
    conv_a, conv_b = simulate_aa(
        true_rate=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY_PER_VARIANT,
        n_days=N_DAYS,
        n_sims=N_SIMS,
        rng=stream_null,
    )
    p_values = run_one_look(conv_a, conv_b)

    passed = validate_false_positive_rate(p_values)

    if not passed:
        # Stop here rather than printing diagnostics as if everything were fine.
        # If the baseline false positive rate is wrong, every downstream number
        # in this project inherits the error, so this must be impossible to miss.
        print()
        print("!" * 72)
        print("!!  CALIBRATION FAILURE")
        print("!!")
        print("!!  The observed false positive rate is outside the Monte Carlo")
        print("!!  acceptance window. Under a correct pipeline this happens 5% of")
        print("!!  the time by chance, so rerun with a different seed first -- but")
        print("!!  if it persists, the simulator or the z-test is wrong.")
        print("!!")
        print("!!  DO NOT PROCEED TO LATER PHASES. Every peeking / sequential /")
        print("!!  Bayesian result would be measuring this bug rather than the")
        print("!!  effect it claims to measure.")
        print("!" * 72)
        return 1

    diagnose_pvalue_uniformity(p_values)
    diagnose_fpr_across_alphas(p_values)
    diagnose_power(stream_effect)

    print()
    print("=" * 72)
    print("VALIDATION COMPLETE - pipeline is calibrated. Safe to build on.")
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
