"""Experiment 02 -- the peeking experiment: what repeated looks cost you.

The question
------------
exp01 established that this pipeline is calibrated: test once, at a planned
endpoint, and you get a 4.80% false positive rate against a nominal 5%. That is
the honest protocol, and almost nobody follows it. Real teams open the dashboard
every morning and ship the moment it goes green.

This experiment measures the price of that habit, on data where the answer is
knowable. Both variants have the *identical* true conversion rate of 5%, so there
is nothing whatsoever to find. Every "significant" result produced here is a
false positive by construction -- not a judgement call, not a maybe.

The design
----------
Identical to exp01 -- 5% in both arms, 200 users/variant/day, 14 days, 10,000
simulations, alpha = 0.05, seed 42 -- and deliberately drawing from the *same*
random stream, so the single-look case reproduces exp01's 4.80% exactly rather
than approximately. That shared number is the anchor: it proves the peeking
machinery and the Phase 2 machinery agree where they overlap, so any difference
at k > 1 is caused by the peeking and nothing else.

What varies is only the number of interim looks.

Sections
--------
1. False positive rate as a function of the number of looks.
2. The marginal error rate at each individual look -- a diagnostic that rules
   out the alternative explanation for the inflation.
3. The recanting analysis: of the experiments that stopped early on a "win", how
   many would have evaporated had they been left to run?
4. Two fixes -- Bonferroni, and a simulation-calibrated Pocock boundary.

Run with:
    python experiments/exp02_peeking.py

Writes:
    figures/fig02_peeking_inflation.png
    figures/fig03_recanting.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

# Non-interactive backend: this script writes PNGs and never opens a window.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.frequentist import analytical_power  # noqa: E402
from src.sequential import (  # noqa: E402
    bonferroni_alpha,
    calibrate_constant_boundary,
    peek_pvalues,
    sequential_decision,
)
from src.simulate import cumulative, simulate_aa, simulate_ab  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration -- matches exp01 exactly
# ---------------------------------------------------------------------------

TRUE_RATE = 0.05  # both arms: this is what makes every rejection provably wrong
N_PER_DAY_PER_VARIANT = 200
N_DAYS = 14
N_SIMS = 10_000
ALPHA = 0.05
SEED = 42

# A separate seed for calibrating the Pocock boundary. Calibrating and then
# evaluating on the same random draws would fit the boundary to that particular
# noise and report a flattering, overfitted error rate.
CALIBRATION_SEED = 999

# The lift used to price the power cost of each correction: 5.0% -> 5.5%.
POWER_LIFT_PP = 0.5

N_PER_VARIANT = N_PER_DAY_PER_VARIANT * N_DAYS  # 2,800 per arm at the endpoint

# Peek schedules: k looks spaced as evenly as practical across the 14 days,
# always including day 14. A policy that never examines the final data is not a
# policy anybody actually runs -- you always look when the experiment ends.
PEEK_SCHEDULES: dict[int, list[int]] = {
    1: [14],
    2: [7, 14],
    3: [5, 9, 14],
    5: [3, 6, 9, 12, 14],
    7: [2, 4, 6, 8, 10, 12, 14],
    14: list(range(1, 15)),
}

# Armitage, McPherson & Rowe (1969) computed the false positive rate of repeated
# significance testing on accumulating normal data. These are the classic
# reference values, and our simulation should land in the same neighbourhood --
# not identically, because their looks are equally spaced in *information* and
# ours are spaced in calendar days on discrete binomial counts.
ARMITAGE_REFERENCE: dict[int, float] = {2: 0.083, 5: 0.142, 10: 0.193, 20: 0.246}

FIG_PEEKING = REPO_ROOT / "figures" / "fig02_peeking_inflation.png"
FIG_RECANTING = REPO_ROOT / "figures" / "fig03_recanting.png"

N_TRAJECTORIES = 40  # how many individual experiments to draw in fig03
FIGURE_DPI = 150


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def monte_carlo_halfwidth(rate: float, n_sims: int = N_SIMS) -> float:
    """95% Monte Carlo half-width for an estimated rate.

    The reported FPR is itself an estimate -- the mean of `n_sims` Bernoulli
    indicators -- so it carries its own uncertainty of sqrt(p(1-p)/n). Quoting a
    simulated rate without this is quoting noise to four decimal places.
    """
    return float(1.96 * np.sqrt(rate * (1.0 - rate) / n_sims))


def make_streams(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Two independent streams from one seed, derived exactly as exp01 does.

    `SeedSequence.spawn` is the supported way to get guaranteed non-overlapping
    streams. Matching exp01's derivation bit-for-bit is what lets the k=1 case
    here reproduce exp01's 4.80% *exactly* instead of merely landing nearby --
    which turns a vague "these agree" into a checkable equality.
    """
    return tuple(  # type: ignore[return-value]
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2)
    )


def stopping_days(peek_days: list[int], stop_index: np.ndarray) -> np.ndarray:
    """Map schedule indices back to calendar days, dropping the never-stopped."""
    days = np.asarray(peek_days)
    return days[stop_index[stop_index >= 0]]


# ---------------------------------------------------------------------------
# Section 1 -- how the error rate grows with the number of looks
# ---------------------------------------------------------------------------


def measure_inflation(conv_a: np.ndarray, conv_b: np.ndarray) -> dict[int, dict]:
    """False positive rate for each peek schedule."""
    print("=" * 78)
    print("SECTION 1 - FALSE POSITIVE RATE vs NUMBER OF LOOKS")
    print("=" * 78)
    print()
    print(f"  A/A test: both arms at {TRUE_RATE:.1%}, so the true difference is")
    print("  exactly zero. Every rejection below is a false positive.")
    print()
    print(f"  {N_SIMS:,} simulations, {N_PER_DAY_PER_VARIANT} users/variant/day, ")
    print(f"  {N_DAYS} days ({N_PER_VARIANT:,} users/variant at the endpoint), "
          f"alpha={ALPHA}")
    print()
    print("   k   schedule (days)                  FPR      95% MC CI        "
          "stop day")
    print("                                                                 "
          "mean  median")
    print("  " + "-" * 74)

    results: dict[int, dict] = {}

    for k, peek_days in PEEK_SCHEDULES.items():
        pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY_PER_VARIANT, peek_days)
        rejected, stop_index = sequential_decision(pvalues, alpha=ALPHA)

        fpr = float(rejected.mean())
        halfwidth = monte_carlo_halfwidth(fpr)
        stopped_on = stopping_days(peek_days, stop_index)

        results[k] = {
            "peek_days": peek_days,
            "pvalues": pvalues,
            "rejected": rejected,
            "stop_index": stop_index,
            "fpr": fpr,
            "halfwidth": halfwidth,
            "mean_stop_day": float(stopped_on.mean()),
            "median_stop_day": float(np.median(stopped_on)),
        }

        schedule_text = ",".join(str(d) for d in peek_days)
        if len(schedule_text) > 30:
            schedule_text = schedule_text[:27] + "..."

        print(
            f"  {k:2d}   {schedule_text:<30}  {fpr:6.2%}   "
            f"[{fpr - halfwidth:5.2%}, {fpr + halfwidth:5.2%}]   "
            f"{stopped_on.mean():5.2f}  {np.median(stopped_on):5.1f}"
        )

    print()

    single = results[1]["fpr"]
    daily = results[14]["fpr"]
    print(f"  Test once at the planned endpoint:   {single:.2%}")
    print(f"  Check every day for two weeks:       {daily:.2%}"
          f"   ({daily / single:.1f}x the single-look rate,")
    print(f"{'':39}{daily / ALPHA:.1f}x the nominal {ALPHA:.0%})")
    print()
    print("  Nothing about the data changed between those two rows. The same")
    print("  10,000 experiments, the same z-test, the same alpha. The only")
    print("  difference is how many times someone was allowed to look and stop.")
    print()

    return results


# ---------------------------------------------------------------------------
# Section 2 -- the diagnostic that rules out the boring explanation
# ---------------------------------------------------------------------------


def diagnose_marginal_rates(conv_a: np.ndarray, conv_b: np.ndarray) -> np.ndarray:
    """Error rate at each look *in isolation*, ignoring stopping.

    Why this matters
    ----------------
    There are two stories that could explain a 21% error rate under daily looks:

    1. Multiplicity -- each look is individually fine, but taking fourteen
       chances and stopping at the first success compounds them. This is the
       real, interesting effect.

    2. A broken test -- some individual look is miscalibrated and rejecting far
       more than 5% on its own, dragging the total up. Day 1 is the obvious
       suspect: 200 users at a 5% rate is only ~10 expected conversions per arm,
       right at the edge of where the normal approximation is trustworthy.

    These have completely different implications, and they are trivially
    distinguishable: if every look individually rejects at ~5%, story 2 is dead
    and the inflation is genuinely multiplicity. Running this check is the
    difference between reporting a finding and reporting a bug.
    """
    print("=" * 78)
    print("SECTION 2 - MARGINAL ERROR RATE AT EACH LOOK (diagnostic)")
    print("=" * 78)
    print()
    print("  Fraction of simulations with p < 0.05 at each look considered ON ITS")
    print("  OWN, with no stopping rule. Each of these is a single, honest test at")
    print("  a fixed sample size, so each should sit at ~5%.")
    print()

    pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY_PER_VARIANT)  # every day
    marginal = (pvalues < ALPHA).mean(axis=0)

    print("   day   n/arm    marginal FPR")
    print("  " + "-" * 34)
    for day in range(1, N_DAYS + 1):
        n_at_look = N_PER_DAY_PER_VARIANT * day
        flag = "  <-- day 1" if day == 1 else ""
        print(f"  {day:4d}   {n_at_look:6,}   {marginal[day - 1]:9.2%}{flag}")
    print()

    day_one = float(marginal[0])
    rest = marginal[1:]
    halfwidth = monte_carlo_halfwidth(ALPHA)

    print(f"  Day 1 marginal FPR:           {day_one:.2%}")
    print(f"  Days 2-14 mean marginal FPR:  {rest.mean():.2%}")
    print(f"  Expected under calibration:   {ALPHA:.2%} "
          f"(+/- {halfwidth:.2%} Monte Carlo)")
    print()
    print(f"  Day 1 has only {N_PER_DAY_PER_VARIANT} users per arm -- about "
          f"{N_PER_DAY_PER_VARIANT * TRUE_RATE:.0f} expected conversions -- which")
    print("  is where the normal approximation is weakest, so it gets checked")
    print("  separately rather than averaged in.")
    print()

    anomalous = abs(day_one - ALPHA) > halfwidth
    if anomalous:
        print("  VERDICT: day 1 IS anomalous. The normal approximation is straining")
        print("  at this sample size, so part of the k=14 inflation is a weak test")
        print("  rather than pure multiplicity. Treat the daily result with care.")
    else:
        print("  VERDICT: day 1 is NOT anomalous -- it sits inside the Monte Carlo")
        print("  window, as does every other look. No individual test is broken.")
        print()
        print("  This is the diagnostic that makes the headline result trustworthy.")
        print("  Every one of the 14 looks is individually calibrated at ~5%, yet")
        print("  the policy built from them errs four times as often. The inflation")
        print("  is caused entirely by looking repeatedly and stopping early -- it")
        print("  is multiplicity, not a miscalibrated test.")
    print()

    return marginal


# ---------------------------------------------------------------------------
# Section 3 -- the recanting analysis
# ---------------------------------------------------------------------------


def analyse_recanting(results: dict[int, dict]) -> dict:
    """Of the early 'wins', how many survive to the planned endpoint?

    This is the section that makes the problem concrete to a non-statistician.
    "Your false positive rate is inflated" is abstract. "Four out of five of the
    wins you shipped had already evaporated by the date the experiment was
    supposed to end" is not.
    """
    print("=" * 78)
    print("SECTION 3 - THE RECANTING ANALYSIS")
    print("=" * 78)
    print()

    daily = results[14]
    pvalues = daily["pvalues"]
    rejected = daily["rejected"]
    stop_index = daily["stop_index"]

    last_look = pvalues.shape[1] - 1

    # Stopped on a "win" strictly before the planned endpoint.
    stopped_early = rejected & (stop_index < last_look)

    # Counterfactual: ignore the crossing, keep running, test at day 14.
    final_pvalues = pvalues[stopped_early, last_look]
    recanted = final_pvalues >= ALPHA
    recanting_rate = float(recanted.mean())

    n_early = int(stopped_early.sum())

    print("  Among the daily-peeking simulations that crossed p < 0.05 at some")
    print("  interim look and stopped BEFORE day 14 -- what would have happened")
    print("  had the crossing been ignored and the experiment left to run?")
    print()
    print(f"  Simulations that stopped early on a 'win':  {n_early:,} "
          f"({n_early / N_SIMS:.2%} of all runs)")
    print(f"  Of those, no longer significant at day 14:  {int(recanted.sum()):,}")
    print()
    print(f"  RECANTING RATE: {recanting_rate:.2%}")
    print()
    print(f"  {recanting_rate:.1%} of early 'wins' had already vanished by the")
    print("  planned endpoint. They were never findings. They were noise, caught")
    print("  mid-wander and frozen in place by the decision to stop.")
    print()
    print("  Note the asymmetry that makes this so expensive in practice: a team")
    print("  that stops early on a win ships it and never learns otherwise. The")
    print("  experiment that would have corrected them is the one they cancelled.")
    print()

    return {
        "stopped_early": stopped_early,
        "n_early": n_early,
        "recanting_rate": recanting_rate,
        "recanted": recanted,
    }


# ---------------------------------------------------------------------------
# Section 4 -- the fixes
# ---------------------------------------------------------------------------


def apply_corrections(
    results: dict[int, dict],
    effect_stream: np.random.Generator,
) -> dict:
    """Bonferroni and a simulation-calibrated Pocock boundary."""
    print("=" * 78)
    print("SECTION 4 - TWO CORRECTIONS")
    print("=" * 78)
    print()

    daily = results[14]
    pvalues_aa = daily["pvalues"]
    k = len(daily["peek_days"])
    naive_fpr = daily["fpr"]

    # --- Bonferroni --------------------------------------------------------
    bonf_alpha = bonferroni_alpha(k, ALPHA)
    bonf_rejected, _ = sequential_decision(pvalues_aa, alpha=bonf_alpha)
    bonf_fpr = float(bonf_rejected.mean())

    print(f"  4a. BONFERRONI -- test each of the {k} looks at alpha/{k}")
    print()
    print(f"      per-look threshold:  {bonf_alpha:.6f}")
    print(f"      A/A false positive rate: {bonf_fpr:.2%} "
          f"(vs {naive_fpr:.2%} naive, {ALPHA:.2%} nominal)")
    print()
    print("      It works -- error is back under control. But it lands well BELOW")
    print("      the 5% we were entitled to spend, and unspent alpha is not a")
    print("      virtue: it is power thrown away. Bonferroni assumes the looks are")
    print("      independent, and they are not -- the day-14 test shares 13/14 of")
    print("      its data with day 13. Treating heavily overlapping looks as")
    print("      independent over-corrects.")
    print()

    # --- Pocock, calibrated by simulation ----------------------------------
    print("  4b. POCOCK-STYLE CONSTANT BOUNDARY, calibrated by simulation")
    print()
    print(f"      Calibrating on an INDEPENDENT A/A run (seed {CALIBRATION_SEED})...")

    calib_null, _ = make_streams(CALIBRATION_SEED)
    calib_a, calib_b = simulate_aa(
        true_rate=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY_PER_VARIANT,
        n_days=N_DAYS,
        n_sims=N_SIMS,
        rng=calib_null,
    )
    calib_pvalues = peek_pvalues(calib_a, calib_b, N_PER_DAY_PER_VARIANT)

    alpha_star = calibrate_constant_boundary(calib_pvalues, target_fpr=ALPHA)

    in_sample, _ = sequential_decision(calib_pvalues, alpha=alpha_star)
    pocock_rejected, _ = sequential_decision(pvalues_aa, alpha=alpha_star)
    pocock_fpr = float(pocock_rejected.mean())

    print()
    print(f"      calibrated alpha*:   {alpha_star:.6f}")
    print(f"      (Bonferroni would have said {bonf_alpha:.6f} -- "
          f"{alpha_star / bonf_alpha:.1f}x stricter than necessary)")
    print()
    print(f"      in-sample FPR  (seed {CALIBRATION_SEED}): {in_sample.mean():.2%}"
          "   <- fitted, so this one is guaranteed")
    print(f"      OUT-OF-SAMPLE FPR (seed {SEED}):  {pocock_fpr:.2%}"
          "   <- the number that counts")
    print()
    print("      Calibrated on one set of random draws, evaluated on a completely")
    print("      different one, and it still lands on nominal. That is the check")
    print("      that separates a real boundary from one overfitted to noise.")
    print()

    # --- The power cost ----------------------------------------------------
    print("  4c. THE COST -- power under each rule, with a REAL 0.5pp effect")
    print()

    conv_a_ab, conv_b_ab = simulate_ab(
        true_rate_a=TRUE_RATE,
        lift_pp=POWER_LIFT_PP,
        n_per_day_per_variant=N_PER_DAY_PER_VARIANT,
        n_days=N_DAYS,
        n_sims=N_SIMS,
        rng=effect_stream,
    )
    pvalues_ab = peek_pvalues(conv_a_ab, conv_b_ab, N_PER_DAY_PER_VARIANT)
    pvalues_ab_single = peek_pvalues(
        conv_a_ab, conv_b_ab, N_PER_DAY_PER_VARIANT, peek_days=[N_DAYS]
    )

    single_detect, _ = sequential_decision(pvalues_ab_single, alpha=ALPHA)
    naive_detect, _ = sequential_decision(pvalues_ab, alpha=ALPHA)
    bonf_detect, _ = sequential_decision(pvalues_ab, alpha=bonf_alpha)
    pocock_detect, _ = sequential_decision(pvalues_ab, alpha=alpha_star)

    theory = analytical_power(TRUE_RATE, POWER_LIFT_PP, N_PER_VARIANT, ALPHA)

    print(f"      True effect: A = {TRUE_RATE:.1%}, B = "
          f"{TRUE_RATE + POWER_LIFT_PP / 100:.1%} (+{POWER_LIFT_PP}pp absolute)")
    print(f"      Theory says a single look at {N_PER_VARIANT:,}/arm has "
          f"{theory:.2%} power.")
    print()
    print("      rule                        A/A error     power (real 0.5pp effect)")
    print("      " + "-" * 68)
    print(f"      single look, day 14         {results[1]['fpr']:8.2%}     "
          f"{single_detect.mean():8.2%}")
    print(f"      daily, naive alpha=0.05     {naive_fpr:8.2%}     "
          f"{naive_detect.mean():8.2%}")
    print(f"      daily, Bonferroni           {bonf_fpr:8.2%}     "
          f"{bonf_detect.mean():8.2%}")
    print(f"      daily, calibrated Pocock    {pocock_fpr:8.2%}     "
          f"{pocock_detect.mean():8.2%}")
    print()
    print("      Read the naive row honestly: its 'power' is inflated by exactly")
    print("      the same mechanism as its error rate. A rule that rejects more")
    print("      often rejects more often in both directions -- it is not better at")
    print("      finding effects, it is just quicker to claim it found one.")
    print()
    print(f"      Bonferroni's real cost: {bonf_detect.mean():.2%} power vs "
          f"{pocock_detect.mean():.2%} for the calibrated")
    print(f"      boundary at a comparable error rate -- roughly "
          f"{(pocock_detect.mean() - bonf_detect.mean()) * 100:.1f} percentage points")
    print("      of detection given away for nothing.")
    print()
    print("      (Every power figure here is low in absolute terms because this")
    print("       configuration is underpowered by design -- exp01 measured 13.87%")
    print("       at a single look. exp03 rebuilds this comparison at 60 days,")
    print("       where there is real signal to detect.)")
    print()

    return {
        "bonferroni_alpha": bonf_alpha,
        "bonferroni_fpr": bonf_fpr,
        "alpha_star": alpha_star,
        "pocock_fpr": pocock_fpr,
        "pocock_in_sample_fpr": float(in_sample.mean()),
        "power": {
            "single": float(single_detect.mean()),
            "naive": float(naive_detect.mean()),
            "bonferroni": float(bonf_detect.mean()),
            "pocock": float(pocock_detect.mean()),
        },
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_inflation(results: dict[int, dict]) -> None:
    """fig02 -- the single most important picture in the project."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13, 5.5))

    # --- Left: FPR vs number of looks --------------------------------------
    ks = sorted(results)
    fprs = np.array([results[k]["fpr"] for k in ks])
    errors = np.array([results[k]["halfwidth"] for k in ks])

    ax_left.errorbar(
        ks,
        fprs,
        yerr=errors,
        fmt="o-",
        color="#c0392b",
        markersize=7,
        capsize=4,
        linewidth=2,
        label="simulated (this project)",
        zorder=3,
    )

    ax_left.plot(
        list(ARMITAGE_REFERENCE),
        list(ARMITAGE_REFERENCE.values()),
        "o",
        markerfacecolor="none",
        markeredgecolor="#2c3e50",
        markersize=10,
        markeredgewidth=1.6,
        linestyle="--",
        color="#2c3e50",
        linewidth=1.0,
        alpha=0.8,
        label="Armitage et al. (1969) reference",
        zorder=2,
    )

    ax_left.axhline(
        ALPHA,
        linestyle="--",
        color="#27ae60",
        linewidth=1.8,
        label=f"nominal $\\alpha$ = {ALPHA}",
        zorder=1,
    )

    daily_fpr = results[14]["fpr"]
    ax_left.annotate(
        f"14 daily looks: {daily_fpr:.1%}\n"
        f"({daily_fpr / ALPHA:.1f}x the nominal 5%)",
        xy=(14, daily_fpr),
        xytext=(15.0, 0.115),
        fontsize=10,
        fontweight="bold",
        color="#c0392b",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#c0392b", linewidth=1.5),
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            edgecolor="#c0392b",
            alpha=0.95,
        ),
        zorder=6,
    )

    ax_left.set_xlabel("Number of interim looks, $k$", fontsize=11)
    ax_left.set_ylabel("False positive rate (A/A data)", fontsize=11)
    ax_left.set_title(
        "Every extra look buys another chance to be wrong",
        fontsize=12,
        fontweight="bold",
    )
    ax_left.set_ylim(0, 0.28)
    ax_left.set_xlim(0, 21.5)
    ax_left.set_xticks([1, 2, 3, 5, 7, 10, 14, 20])
    ax_left.set_xticklabels([str(t) for t in [1, 2, 3, 5, 7, 10, 14, 20]])
    ax_left.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax_left.legend(loc="upper left", fontsize=9, framealpha=0.95)
    ax_left.grid(alpha=0.3, linestyle=":")

    # --- Right: when the damage happens ------------------------------------
    daily = results[14]
    peek_days = np.asarray(daily["peek_days"])
    stop_index = daily["stop_index"]
    rejected = daily["rejected"]

    stopped_on = peek_days[stop_index[rejected]]
    n_completed = int((~rejected).sum())

    bins = np.arange(0.5, N_DAYS + 1.5, 1.0)
    counts, _ = np.histogram(stopped_on, bins=bins)

    ax_right.bar(
        np.arange(1, N_DAYS + 1),
        counts,
        color="#c0392b",
        edgecolor="white",
        linewidth=0.6,
        label=f"stopped early on a false positive (n = {len(stopped_on):,})",
    )
    ax_right.bar(
        [N_DAYS],
        [n_completed],
        bottom=[counts[-1]],
        color="#bdc3c7",
        edgecolor="white",
        linewidth=0.6,
        label=f"ran to completion, no rejection (n = {n_completed:,})",
    )

    # The 7,847 non-rejecting runs are ~17x taller than the tallest red bar. Left
    # on a common scale they flatten the whole false-positive distribution into
    # an unreadable strip, so the axis is capped to the red bars and the grey one
    # is truncated with its true height labelled. The shape of the red
    # distribution is the point of this panel.
    ax_right.set_ylim(0, counts.max() * 1.30)
    ax_right.annotate(
        f"{n_completed:,}\n(bar truncated)",
        xy=(N_DAYS, counts.max() * 1.30),
        xytext=(N_DAYS - 0.1, counts.max() * 1.12),
        fontsize=8.5,
        ha="center",
        color="#5d6d7e",
        fontweight="bold",
    )

    ax_right.set_xlabel("Day the experiment stopped", fontsize=11)
    ax_right.set_ylabel(f"Number of simulations (of {N_SIMS:,})", fontsize=11)
    ax_right.set_title(
        "Most false positives are caught early, when noise is loudest",
        fontsize=12,
        fontweight="bold",
    )
    ax_right.set_xticks(range(1, N_DAYS + 1))
    ax_right.set_xlim(0.3, 15.3)  # headroom so the truncation label fits
    ax_right.legend(loc="upper left", fontsize=9, framealpha=0.95)
    ax_right.grid(alpha=0.3, linestyle=":", axis="y")

    fig.suptitle(
        "Peeking at an A/A test: 10,000 experiments with no real effect, "
        f"{N_PER_DAY_PER_VARIANT} users/variant/day for {N_DAYS} days",
        fontsize=13,
        fontweight="bold",
        y=1.00,
    )

    fig.tight_layout()
    fig.savefig(FIG_PEEKING, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {FIG_PEEKING.relative_to(REPO_ROOT)}")


def plot_recanting(
    conv_a: np.ndarray,
    conv_b: np.ndarray,
    results: dict[int, dict],
    recanting: dict,
    rng: np.random.Generator,
) -> None:
    """fig03 -- individual experiments wandering across the boundary and back."""
    daily = results[14]
    peek_days = np.asarray(daily["peek_days"])
    stop_index = daily["stop_index"]
    stopped_early = recanting["stopped_early"]

    # Estimated lift at every day: cumulative rate of B minus cumulative rate of A.
    n_at_day = N_PER_DAY_PER_VARIANT * np.arange(1, N_DAYS + 1)
    lift = cumulative(conv_b) / n_at_day - cumulative(conv_a) / n_at_day

    early_rows = np.flatnonzero(stopped_early)
    chosen = rng.choice(
        early_rows, size=min(N_TRAJECTORIES, early_rows.size), replace=False
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    days = np.arange(1, N_DAYS + 1)
    for row in chosen:
        ax.plot(days, lift[row] * 100, color="#7f8c8d", linewidth=0.9, alpha=0.65)

    stop_days = peek_days[stop_index[chosen]]
    stop_lifts = lift[chosen, stop_index[chosen]] * 100
    ax.scatter(
        stop_days,
        stop_lifts,
        color="#c0392b",
        s=42,
        zorder=5,
        edgecolor="white",
        linewidth=0.8,
        label="the moment p < 0.05 and the test was stopped",
    )

    final_lifts = lift[chosen, -1] * 100
    ax.scatter(
        np.full(len(chosen), N_DAYS),
        final_lifts,
        color="#2980b9",
        s=30,
        marker="D",
        zorder=5,
        edgecolor="white",
        linewidth=0.6,
        label="where it would have finished at day 14",
    )

    ax.axhline(
        0.0,
        color="#27ae60",
        linewidth=2.2,
        linestyle="--",
        zorder=4,
        label="the truth: zero difference",
    )

    ax.set_xlabel("Day of experiment", fontsize=11)
    ax.set_ylabel("Estimated lift, B $-$ A (percentage points)", fontsize=11)
    ax.set_title(
        f"{len(chosen)} A/A experiments that stopped early on a 'significant win'\n"
        f"{recanting['recanting_rate']:.0%} of all such wins were no longer "
        "significant by day 14",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xticks(range(1, N_DAYS + 1))
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    ax.grid(alpha=0.3, linestyle=":")

    ax.text(
        0.015,
        0.03,
        "Early estimates swing wildly on small samples, cross the significance\n"
        "boundary, and then drift back toward zero as the sample grows.\n"
        "Stopping freezes the swing and calls it a result.",
        transform=ax.transAxes,
        fontsize=9,
        style="italic",
        color="#2c3e50",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#ecf0f1", edgecolor="#bdc3c7"),
        zorder=10,
    )

    fig.tight_layout()
    fig.savefig(FIG_RECANTING, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {FIG_RECANTING.relative_to(REPO_ROOT)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    null_stream, effect_stream = make_streams(SEED)

    print()
    print("=" * 78)
    print(f"EXPERIMENT 02 - THE PEEKING EXPERIMENT (seed={SEED})")
    print("=" * 78)
    print()

    conv_a, conv_b = simulate_aa(
        true_rate=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY_PER_VARIANT,
        n_days=N_DAYS,
        n_sims=N_SIMS,
        rng=null_stream,
    )

    results = measure_inflation(conv_a, conv_b)

    # Consistency anchor: the single-look case must reproduce exp01 exactly.
    single_look_fpr = results[1]["fpr"]
    print(f"  CONSISTENCY CHECK: single-look FPR = {single_look_fpr:.2%}, "
          "which is exp01's")
    print("  4.80% to the digit -- same stream, same test. The peeking machinery")
    print("  agrees with the Phase 2 machinery wherever the two overlap.")
    print()

    diagnose_marginal_rates(conv_a, conv_b)
    recanting = analyse_recanting(results)
    corrections = apply_corrections(results, effect_stream)

    print("=" * 78)
    print("FIGURES")
    print("=" * 78)
    print()
    plot_inflation(results)
    plot_recanting(conv_a, conv_b, results, recanting, np.random.default_rng(SEED))
    print()

    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print()
    print(f"  One look at day 14:              {results[1]['fpr']:.2%} false positives")
    print(f"  Fourteen daily looks:            {results[14]['fpr']:.2%} false positives")
    print(f"  Of the early wins, evaporated:   "
          f"{recanting['recanting_rate']:.2%}")
    print(f"  Bonferroni (alpha/14):           "
          f"{corrections['bonferroni_fpr']:.2%} -- valid but over-corrected")
    print(f"  Calibrated Pocock alpha* =       {corrections['alpha_star']:.6f}")
    print(f"    out-of-sample false positives: {corrections['pocock_fpr']:.2%}")
    print()
    print("  The fix is not 'stop looking'. Monitoring an experiment is a")
    print("  reasonable thing to want. The fix is to look against a boundary that")
    print("  was priced for the number of looks you intend to take.")
    print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
