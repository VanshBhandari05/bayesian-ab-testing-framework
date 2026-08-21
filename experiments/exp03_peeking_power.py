"""Experiment 03 -- the other side of the ledger: what peeking BUYS you.

Why this experiment exists
--------------------------
exp02 is a prosecution. It runs on A/A data where every rejection is a mistake,
so peeking can only ever look bad -- there is no upside available to measure,
because there is nothing true to find.

That is an incomplete picture, and stopping there would be the kind of one-sided
analysis that falls apart the moment someone pushes back. Peeking is not simply a
mistake people make out of ignorance. It is a rational response to a real cost:
experiments are expensive, and a rule that detects a genuine effect on day 20
instead of day 60 is worth something. A team that ships a real improvement six
weeks earlier has earned six weeks of that improvement.

So this experiment runs the same three policies against data with a REAL effect
and prices both sides: speed gained, and error paid.

The design change, stated explicitly
------------------------------------
Everything up to now used 14 days (2,800 users/variant). exp01 established that
this is badly underpowered for a 0.5pp lift -- 13.87% power -- and a speed
comparison between policies that almost never detect anything measures noise.

**This experiment therefore extends the horizon to 60 days** (12,000 users per
variant). Nothing else changes: same 5.0% baseline, same 0.5pp lift, same 200
users/variant/day, same 10,000 simulations.

An honest note on that horizon: 60 days yields roughly 41% power at the fixed
endpoint, not the ~60% one might assume. Reaching 60% power at this effect size
would take 19,493 users per arm -- 98 days. 60 days is enough signal for the
policies to be distinguishable, which is what this comparison needs, but it is
still not a well-powered experiment, and the absolute power numbers below should
be read with that in mind.

A note on the boundary
----------------------
The calibrated Pocock boundary is recalibrated here for 60 looks, using the same
procedure as exp02. A constant boundary is indexed by the number of looks: the
alpha* that holds 5% across 14 looks cannot also hold 5% across 60, because there
are four times as many chances to cross it. Section 4 measures exactly what
transplanting it would cost, because reusing a boundary calibrated for a
different schedule is an easy and expensive mistake.

Run with:
    python experiments/exp03_peeking_power.py

Writes:
    figures/fig04_speed_vs_error.png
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

from src.frequentist import analytical_power, required_sample_size  # noqa: E402
from src.sequential import (  # noqa: E402
    calibrate_constant_boundary,
    peek_pvalues,
    sequential_decision,
)
from src.simulate import simulate_aa, simulate_ab  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TRUE_RATE_A = 0.05
LIFT_PP = 0.5  # B converts at 5.5% -- a real, genuinely present effect
N_PER_DAY_PER_VARIANT = 200
N_DAYS = 60  # extended from 14; see the module docstring
N_SIMS = 10_000
ALPHA = 0.05
SEED = 42
CALIBRATION_SEED = 999

N_PER_VARIANT = N_PER_DAY_PER_VARIANT * N_DAYS  # 12,000 per arm

# The boundary exp02 calibrated for 14 daily looks, reused here only as a
# cautionary diagnostic in section 4.
ALPHA_STAR_14_LOOKS = 0.008807

FIG_TRADEOFF = REPO_ROOT / "figures" / "fig04_speed_vs_error.png"
FIGURE_DPI = 150


def make_streams(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Two independent streams from one seed, matching exp01/exp02 derivation."""
    return tuple(  # type: ignore[return-value]
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2)
    )


# ---------------------------------------------------------------------------
# Policy evaluation
# ---------------------------------------------------------------------------


def evaluate_policy(
    name: str,
    pvalues_ab: np.ndarray,
    pvalues_aa: np.ndarray,
    alpha: float | np.ndarray,
    peek_days: np.ndarray,
) -> dict:
    """Score one decision policy on both criteria at once.

    Every policy is scored on exactly the same two questions:

    - **Power**: run it on data with a real 0.5pp effect. What fraction of the
      time does it detect it? (Higher is better.)
    - **False positive rate**: run the identical rule on A/A data where there is
      nothing to find. What fraction of the time does it claim a winner anyway?
      (Lower is better; 5% is the promise.)

    Scoring both from the same rule is the point. A policy that looks good on one
    axis alone is trivial to construct -- always ship gives 100% power, never ship
    gives 0% error. Only the pair means anything.
    """
    detected, stop_index = sequential_decision(pvalues_ab, alpha=alpha)
    false_positive, _ = sequential_decision(pvalues_aa, alpha=alpha)

    # Days elapsed when the policy called a winner, among the runs where it did.
    days_when_detected = peek_days[stop_index[detected]]

    # Calendar time the policy actually consumes across ALL runs: a run that
    # never crosses the boundary is not "free", it burns the full horizon before
    # anyone concludes anything.
    all_days = np.where(detected, peek_days[stop_index], N_DAYS)

    return {
        "name": name,
        "power": float(detected.mean()),
        "fpr": float(false_positive.mean()),
        "mean_days_to_detection": float(days_when_detected.mean()),
        "median_days_to_detection": float(np.median(days_when_detected)),
        "mean_days_overall": float(all_days.mean()),
        "n_detected": int(detected.sum()),
    }


def main() -> int:
    null_stream, effect_stream = make_streams(SEED)

    print()
    print("=" * 78)
    print(f"EXPERIMENT 03 - THE COST OF NOT PEEKING (seed={SEED})")
    print("=" * 78)
    print()

    # --- The design change, announced up front -----------------------------
    print("  DESIGN CHANGE FROM exp01/exp02")
    print("  " + "-" * 74)
    print(f"  Horizon extended from 14 days to {N_DAYS} days "
          f"({N_PER_VARIANT:,} users/variant).")
    print()
    print("  Reason: exp01 measured 13.87% power for this effect at 2,800/arm. A")
    print("  speed comparison between policies that almost never detect anything")
    print("  is a comparison of noise. Extending the horizon buys real signal.")
    print()

    theory = analytical_power(TRUE_RATE_A, LIFT_PP, N_PER_VARIANT, ALPHA)
    n_for_60 = required_sample_size(TRUE_RATE_A, LIFT_PP, alpha=ALPHA, power=0.60)

    print(f"  True effect: A = {TRUE_RATE_A:.1%}, B = "
          f"{TRUE_RATE_A + LIFT_PP / 100:.1%} (+{LIFT_PP}pp absolute, "
          f"+{LIFT_PP / 100 / TRUE_RATE_A:.0%} relative)")
    print(f"  Fixed-horizon power at {N_PER_VARIANT:,}/arm: {theory:.1%} (theory)")
    print()
    print(f"  CAVEAT: {N_DAYS} days gives ~{theory:.0%} power, not the ~60% one")
    print(f"  might expect. 60% power at this effect size needs {n_for_60:,} users")
    print(f"  per arm -- {int(np.ceil(n_for_60 / N_PER_DAY_PER_VARIANT))} days. "
          "This is enough signal to tell the policies")
    print("  apart, which is what the comparison needs, but it is still not a")
    print("  well-powered experiment. Read the absolute power figures with that")
    print("  in mind; the RELATIVE ordering is what this experiment is about.")
    print()

    # --- Simulate ----------------------------------------------------------
    conv_a_ab, conv_b_ab = simulate_ab(
        true_rate_a=TRUE_RATE_A,
        lift_pp=LIFT_PP,
        n_per_day_per_variant=N_PER_DAY_PER_VARIANT,
        n_days=N_DAYS,
        n_sims=N_SIMS,
        rng=effect_stream,
    )
    conv_a_aa, conv_b_aa = simulate_aa(
        true_rate=TRUE_RATE_A,
        n_per_day_per_variant=N_PER_DAY_PER_VARIANT,
        n_days=N_DAYS,
        n_sims=N_SIMS,
        rng=null_stream,
    )

    daily_days = np.arange(1, N_DAYS + 1)
    final_day = np.array([N_DAYS])

    p_ab_daily = peek_pvalues(conv_a_ab, conv_b_ab, N_PER_DAY_PER_VARIANT)
    p_aa_daily = peek_pvalues(conv_a_aa, conv_b_aa, N_PER_DAY_PER_VARIANT)
    p_ab_final = peek_pvalues(
        conv_a_ab, conv_b_ab, N_PER_DAY_PER_VARIANT, peek_days=[N_DAYS]
    )
    p_aa_final = peek_pvalues(
        conv_a_aa, conv_b_aa, N_PER_DAY_PER_VARIANT, peek_days=[N_DAYS]
    )

    # --- Recalibrate the boundary for THIS number of looks ------------------
    print("  CALIBRATING THE POCOCK BOUNDARY FOR 60 DAILY LOOKS")
    print("  " + "-" * 74)
    print(f"  Independent A/A run, seed {CALIBRATION_SEED}, evaluated on seed {SEED}.")

    calib_null, _ = make_streams(CALIBRATION_SEED)
    calib_a, calib_b = simulate_aa(
        true_rate=TRUE_RATE_A,
        n_per_day_per_variant=N_PER_DAY_PER_VARIANT,
        n_days=N_DAYS,
        n_sims=N_SIMS,
        rng=calib_null,
    )
    alpha_star = calibrate_constant_boundary(
        peek_pvalues(calib_a, calib_b, N_PER_DAY_PER_VARIANT), target_fpr=ALPHA
    )

    print()
    print(f"  alpha* for {N_DAYS} looks: {alpha_star:.6f}")
    print(f"  alpha* for 14 looks (exp02): {ALPHA_STAR_14_LOOKS:.6f}")
    print()
    print("  The boundary tightens as looks are added, which it must: 60 chances")
    print("  to cross a line need a stricter line than 14 do to cost the same 5%.")
    print()

    # --- The three policies ------------------------------------------------
    policies = [
        evaluate_policy(
            "Fixed horizon (one look, day 60)",
            p_ab_final,
            p_aa_final,
            ALPHA,
            final_day,
        ),
        evaluate_policy(
            "Naive daily peeking (alpha=0.05)",
            p_ab_daily,
            p_aa_daily,
            ALPHA,
            daily_days,
        ),
        evaluate_policy(
            "Calibrated Pocock, daily",
            p_ab_daily,
            p_aa_daily,
            alpha_star,
            daily_days,
        ),
    ]

    print("=" * 78)
    print("THREE POLICIES, SAME DATA")
    print("=" * 78)
    print()
    print("                                     power    FPR      days to decision")
    print("  policy                            (0.5pp)  (A/A)    detected  overall")
    print("  " + "-" * 74)
    for policy in policies:
        print(
            f"  {policy['name']:<32} {policy['power']:6.2%}  {policy['fpr']:6.2%}"
            f"     {policy['mean_days_to_detection']:6.1f}   "
            f"{policy['mean_days_overall']:6.1f}"
        )
    print()
    print("  'detected' = mean days elapsed among runs that called a winner.")
    print("  'overall'  = mean days across all runs, counting the ones that never")
    print("               crossed and burned the full horizon. The second column is")
    print("               what a team actually experiences.")
    print()

    fixed, naive, pocock = policies

    # --- Reading the table -------------------------------------------------
    print("=" * 78)
    print("WHAT THE TABLE SAYS")
    print("=" * 78)
    print()
    print(f"  1. NAIVE PEEKING IS FAST AND DISHONEST. It reaches a decision in "
          f"{naive['mean_days_to_detection']:.0f}")
    print(f"     days instead of {N_DAYS}, and reports "
          f"{naive['power']:.0%} 'power' against the fixed")
    print(f"     horizon's {fixed['power']:.0%}. But it also fires on "
          f"{naive['fpr']:.0%} of experiments where")
    print(f"     there is nothing there at all -- {naive['fpr'] / fixed['fpr']:.0f}x "
          "the honest rate. Its extra")
    print("     'power' is not skill. The same trigger-happiness that finds real")
    print("     effects early invents fake ones just as eagerly; on A/A data that")
    print("     is all it does. You cannot buy the upside without the downside,")
    print("     because they are the same behaviour.")
    print()
    print(f"  2. THE CALIBRATED BOUNDARY BUYS SPEED HONESTLY. It decides in "
          f"{pocock['mean_days_to_detection']:.0f} days")
    print(f"     against the fixed horizon's {N_DAYS} -- roughly "
          f"{(1 - pocock['mean_days_to_detection'] / N_DAYS):.0%} of the calendar time")
    print(f"     removed -- while holding the false positive rate at "
          f"{pocock['fpr']:.2%}, which is")
    print(f"     statistically indistinguishable from the fixed horizon's "
          f"{fixed['fpr']:.2%}.")
    print("     It looks every single day and still keeps the promise alpha makes.")
    print()
    print(f"  3. THAT SPEED IS NOT FREE. Power falls from {fixed['power']:.0%} to "
          f"{pocock['power']:.0%} --")
    print(f"     {(fixed['power'] - pocock['power']) * 100:.0f} percentage points "
          "surrendered. A constant boundary spends")
    print("     alpha evenly across all 60 looks, so the final analysis is tested")
    print(f"     at {alpha_star:.4f} rather than 0.05, and effects that a single")
    print("     honest look would have caught at the endpoint now miss.")
    print()
    print("     This is precisely the weakness O'Brien-Fleming boundaries exist to")
    print("     fix: they spend almost nothing early and nearly the whole budget at")
    print("     the end, so the final test stays close to unadjusted and the power")
    print("     loss is small, while still permitting a genuinely large effect to")
    print("     stop the test early. That is why they are the industry standard,")
    print("     and implementing one is the most valuable next addition here.")
    print()
    print("  THE HONEST SUMMARY")
    print("  " + "-" * 74)
    print("  The answer is not 'never peek'. Peeking is how you catch a real win")
    print("  early and how you catch real harm before it costs you. The answer is")
    print("  that looking repeatedly at a threshold designed for a single look is")
    print("  what breaks -- so choose how often you will look, price the boundary")
    print("  for that many looks, and then look as much as you like.")
    print()

    # --- Section 4: the transplanted-boundary trap --------------------------
    print("=" * 78)
    print("DIAGNOSTIC - WHAT REUSING THE 14-LOOK BOUNDARY WOULD COST")
    print("=" * 78)
    print()

    transplanted, _ = sequential_decision(p_aa_daily, alpha=ALPHA_STAR_14_LOOKS)
    transplanted_power, _ = sequential_decision(p_ab_daily, alpha=ALPHA_STAR_14_LOOKS)

    print(f"  Applying exp02's alpha* = {ALPHA_STAR_14_LOOKS:.6f} (calibrated for 14")
    print(f"  looks) to {N_DAYS} daily looks instead:")
    print()
    print(f"      false positive rate: {transplanted.mean():.2%}  "
          f"(target {ALPHA:.0%})")
    print(f"      power:               {transplanted_power.mean():.2%}")
    print()
    print(f"  It silently fails -- {transplanted.mean():.2%} error against a 5% "
          "promise, with no")
    print("  warning that anything is wrong. A boundary is only valid for the")
    print("  look schedule it was calibrated against. Copying a Pocock constant")
    print("  out of a table or a previous analysis without checking that k matches")
    print("  is the kind of error that produces confidently wrong results, and it")
    print("  is worth stating because the failure is invisible from the output.")
    print()

    # --- Figure ------------------------------------------------------------
    plot_tradeoff(policies)
    print()

    return 0


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def plot_tradeoff(policies: list[dict]) -> None:
    """fig04 -- speed on one axis, error on the other, power as marker size."""
    fig, ax = plt.subplots(figsize=(10, 6.5))

    colours = ["#2980b9", "#c0392b", "#27ae60"]

    for policy, colour in zip(policies, colours):
        ax.scatter(
            policy["mean_days_to_detection"],
            policy["fpr"],
            s=policy["power"] * 2600,
            color=colour,
            alpha=0.55,
            edgecolor=colour,
            linewidth=2.2,
            zorder=3,
        )
        ax.annotate(
            f"{policy['name']}\n"
            f"power {policy['power']:.0%}  |  FPR {policy['fpr']:.1%}  |  "
            f"{policy['mean_days_to_detection']:.0f} days",
            xy=(policy["mean_days_to_detection"], policy["fpr"]),
            xytext=(0, -58),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=colour,
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor="white",
                edgecolor=colour,
                alpha=0.95,
            ),
            zorder=4,
        )

    ax.axhline(
        ALPHA,
        linestyle="--",
        color="#7f8c8d",
        linewidth=1.8,
        zorder=1,
        label=f"nominal $\\alpha$ = {ALPHA:.0%} -- the promise a p-value makes",
    )

    ax.set_xlabel(
        "Mean days to a decision, among runs that detected the effect "
        "(left = faster)",
        fontsize=11,
    )
    ax.set_ylabel("False positive rate on A/A data (lower = safer)", fontsize=11)
    ax.set_title(
        "Speed versus error: what each stopping rule actually costs\n"
        f"True effect 5.0% -> 5.5%, {N_PER_DAY_PER_VARIANT} users/variant/day, "
        f"{N_DAYS}-day horizon, {N_SIMS:,} simulations",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlim(5, 70)
    ax.set_ylim(-0.035, 0.40)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(alpha=0.3, linestyle=":")
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.95)

    ax.text(
        0.985,
        0.70,
        "Marker area is proportional to power.\n"
        "The bottom-left corner is where you\n"
        "want to be: fast AND correct.",
        transform=ax.transAxes,
        fontsize=9,
        style="italic",
        ha="right",
        color="#2c3e50",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#ecf0f1", edgecolor="#bdc3c7"),
        zorder=5,
    )

    fig.tight_layout()
    fig.savefig(FIG_TRADEOFF, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {FIG_TRADEOFF.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    raise SystemExit(main())
