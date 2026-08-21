"""Tests for the Phase 2 frequentist module.

The whole point of writing these statistics from scratch is to understand them.
The whole point of *these tests* is to prove that understanding produced correct
code. So the strategy is:

1. **Cross-validate against the libraries.** statsmodels is a mature, heavily
   used implementation. If our from-scratch z-test agrees with
   `proportions_ztest` to six decimal places on hand-picked cases, our formula is
   right -- and we still understand every line of it, which a bare library call
   would not have given us.

2. **Check the properties the maths guarantees.** Swapping the arms must flip the
   sign of z and leave the p-value alone. The sample size function and the MDE
   function must invert each other. These hold regardless of implementation and
   catch bugs a single numeric comparison would miss.

3. **Hammer the edge cases.** Zero conversions, everyone converting, arrays vs
   scalars. These are where hand-rolled statistics actually break.
"""

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.power import zt_ind_solve_power
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_effectsize,
    proportions_ztest,
)

from src.frequentist import (
    analytical_power,
    detectable_mde,
    diff_confidence_interval,
    required_sample_size,
    two_proportion_ztest,
)
from src.simulate import simulate_aa

# Hand-picked (conv_a, n_a, conv_b, n_b) cases spanning the situations that
# matter: a null-ish result, a clear win, a clear loss, unequal sample sizes,
# a low-rate/high-traffic case, and a high-rate case.
ZTEST_CASES = [
    (140, 2800, 154, 2800),  # 5.00% vs 5.50% -- the project's headline scenario
    (100, 1000, 150, 1000),  # 10% vs 15% -- unambiguous win for B
    (300, 1000, 250, 1000),  # 30% vs 25% -- unambiguous loss for B
    (50, 1000, 40, 500),  # unequal arm sizes
    (12, 5000, 30, 5000),  # rare event, lots of traffic
    (900, 1000, 890, 1000),  # high rate, near the upper boundary
]


# ---------------------------------------------------------------------------
# 1. Agreement with statsmodels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("conv_a, n_a, conv_b, n_b", ZTEST_CASES)
def test_ztest_agrees_with_statsmodels(conv_a, n_a, conv_b, n_b):
    """Our from-scratch z-test must match statsmodels to 6 decimal places.

    Argument order matters: `proportions_ztest([c1, c2], [n1, n2])` computes
    p1 - p2, and our convention is p_b - p_a, so B is passed first. statsmodels
    uses the pooled proportion for the variance when no `value` is supplied,
    which is exactly what our test does.
    """
    our_z, our_p = two_proportion_ztest(conv_a, n_a, conv_b, n_b)

    sm_z, sm_p = proportions_ztest(
        count=np.array([conv_b, conv_a]),
        nobs=np.array([n_b, n_a]),
    )

    assert float(our_z) == pytest.approx(sm_z, abs=1e-6)
    assert float(our_p) == pytest.approx(sm_p, abs=1e-6)


@pytest.mark.parametrize("conv_a, n_a, conv_b, n_b", ZTEST_CASES)
def test_confidence_interval_agrees_with_statsmodels(conv_a, n_a, conv_b, n_b):
    """The Wald interval must match statsmodels' unpooled Wald interval.

    This also confirms we used the UNPOOLED standard error here: statsmodels'
    `method="wald"` is the unpooled form, so a pooled implementation would
    disagree at the 4th decimal or so and fail this test.
    """
    _, our_lo, our_hi = diff_confidence_interval(conv_a, n_a, conv_b, n_b, alpha=0.05)

    # confint_proportions_2indep computes p1 - p2, so B goes first to match our
    # p_b - p_a convention.
    sm_lo, sm_hi = confint_proportions_2indep(
        count1=conv_b,
        nobs1=n_b,
        count2=conv_a,
        nobs2=n_a,
        compare="diff",
        method="wald",
        alpha=0.05,
    )

    assert float(our_lo) == pytest.approx(sm_lo, abs=1e-9)
    assert float(our_hi) == pytest.approx(sm_hi, abs=1e-9)


SAMPLE_SIZE_CASES = [
    (0.05, 0.5),
    (0.05, 1.0),
    (0.10, 1.0),
    (0.20, 2.0),
    (0.02, 0.5),
    (0.30, 3.0),
]


@pytest.mark.parametrize("baseline, mde_pp", SAMPLE_SIZE_CASES)
def test_required_sample_size_agrees_with_statsmodels(baseline, mde_pp):
    """Sample size must match statsmodels to within ~2%.

    Why only 2% and not 6 decimals: the two use genuinely different
    parameterisations. Ours plugs the raw proportions into the normal
    approximation directly. statsmodels works in Cohen's h, an arcsine-transformed
    effect size (`2*asin(sqrt(p2)) - 2*asin(sqrt(p1))`) chosen because it
    stabilises the variance. Both are standard and both are correct; they simply
    make slightly different approximations, and the gap widens as the baseline
    rate gets small. Demanding an exact match would be demanding that two
    different formulas be the same formula.
    """
    p1 = baseline
    p2 = baseline + mde_pp / 100

    ours = required_sample_size(baseline, mde_pp, alpha=0.05, power=0.80)

    theirs = zt_ind_solve_power(
        effect_size=proportion_effectsize(p2, p1),  # Cohen's h
        nobs1=None,
        alpha=0.05,
        power=0.80,
        ratio=1.0,
        alternative="two-sided",
    )

    assert ours == pytest.approx(theirs, rel=0.02)


# ---------------------------------------------------------------------------
# 2. Properties the mathematics guarantees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("baseline, mde_pp", SAMPLE_SIZE_CASES)
def test_sample_size_and_mde_round_trip(baseline, mde_pp):
    """`detectable_mde` must invert `required_sample_size`.

    Feed an MDE in, get a sample size out, feed that back in, and the original
    MDE should come back. Tolerance is 5% per the spec, though because
    `detectable_mde` solves the exact equation rather than approximating, the
    only real source of error is the integer ceiling on the sample size -- so in
    practice this lands far tighter than 5%.
    """
    n = required_sample_size(baseline, mde_pp, alpha=0.05, power=0.80)
    recovered = detectable_mde(baseline, n, alpha=0.05, power=0.80)

    assert recovered == pytest.approx(mde_pp, rel=0.05)


def test_halving_the_mde_roughly_quadruples_the_sample_size():
    """The 1/effect^2 scaling law -- the key intuition of experiment planning.

    Not exactly 4x, and the direction of the miss is worth understanding. The
    1/effect^2 term alone would give exactly 4x, but the variance term
    p1(1-p1) + p2(1-p2) also grows with the target rate, so the larger-effect
    calculation carries slightly more variance and is a little more expensive
    than the pure scaling law suggests. At a 5% baseline the observed ratio is
    3.83x rather than 4.00x.

    The window below expresses the claim ("roughly quadruples") rather than
    pinning the exact figure; the precise value is locked down by the doctest on
    `required_sample_size`.
    """
    n_big_effect = required_sample_size(0.05, 1.0)  # 1.0pp MDE
    n_half_effect = required_sample_size(0.05, 0.5)  # 0.5pp MDE

    ratio = n_half_effect / n_big_effect
    assert 3.5 < ratio < 4.5, f"ratio was {ratio:.3f}"


def test_swapping_arms_flips_z_and_preserves_p():
    """Symmetry: the labels "A" and "B" are arbitrary.

    The direction of the effect must flip, but "how surprising is a gap this
    large?" is a two-sided question and cannot depend on which arm we called A.
    """
    for conv_a, n_a, conv_b, n_b in ZTEST_CASES:
        z_forward, p_forward = two_proportion_ztest(conv_a, n_a, conv_b, n_b)
        z_swapped, p_swapped = two_proportion_ztest(conv_b, n_b, conv_a, n_a)

        assert float(z_swapped) == pytest.approx(-float(z_forward), abs=1e-12)
        assert float(p_swapped) == pytest.approx(float(p_forward), abs=1e-12)


def test_z_sign_points_at_the_better_variant():
    """Positive z means B won, negative means A won -- the documented convention."""
    z_b_wins, _ = two_proportion_ztest(100, 1000, 150, 1000)
    z_a_wins, _ = two_proportion_ztest(150, 1000, 100, 1000)

    assert z_b_wins > 0
    assert z_a_wins < 0


def test_p_value_matches_the_normal_tail_by_hand():
    """Recompute the p-value straight from the definition, independently.

    Deliberately avoids reusing the implementation's own path: this builds z from
    the pooled formula by hand and takes the two-sided tail with `norm.sf`, which
    is the numerically stable route the implementation notes describe.
    """
    conv_a, n_a, conv_b, n_b = 140, 2800, 154, 2800

    p_pool = (conv_a + conv_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z_expected = (conv_b / n_b - conv_a / n_a) / se
    p_expected = 2 * stats.norm.sf(abs(z_expected))

    z, p = two_proportion_ztest(conv_a, n_a, conv_b, n_b)

    assert float(z) == pytest.approx(z_expected, abs=1e-12)
    assert float(p) == pytest.approx(p_expected, abs=1e-12)


def test_confidence_interval_is_centred_on_the_observed_difference():
    """The Wald interval is symmetric around the point estimate by construction."""
    diff, lo, hi = diff_confidence_interval(140, 2800, 154, 2800)

    assert diff == pytest.approx(154 / 2800 - 140 / 2800)
    assert lo < diff < hi
    assert (diff - lo) == pytest.approx(hi - diff, abs=1e-12)


def test_lower_alpha_gives_a_wider_interval():
    """More confidence costs precision -- a 99% interval must contain the 95% one."""
    _, lo95, hi95 = diff_confidence_interval(140, 2800, 154, 2800, alpha=0.05)
    _, lo99, hi99 = diff_confidence_interval(140, 2800, 154, 2800, alpha=0.01)

    assert lo99 < lo95
    assert hi99 > hi95


def test_confidence_interval_coverage_is_about_95_percent():
    """The empirical check of what a 95% interval actually promises.

    Runs 2,000 A/A experiments where the true difference is exactly 0, and counts
    how often the interval contains it. This directly measures the *procedure's*
    track record -- the only interpretation of a confidence interval that is
    actually correct.

    The window is 0.93-0.97. Monte Carlo error at 2,000 sims is about 0.5pp; the
    extra room absorbs the Wald interval's known mild under-coverage.
    """
    n_sims = 2000
    n_per_day, n_days = 200, 14
    n_per_variant = n_per_day * n_days

    conv_a, conv_b = simulate_aa(
        true_rate=0.05,
        n_per_day_per_variant=n_per_day,
        n_days=n_days,
        n_sims=n_sims,
        rng=np.random.default_rng(2718),
    )

    totals_a = conv_a.sum(axis=1)
    totals_b = conv_b.sum(axis=1)

    _, lo, hi = diff_confidence_interval(totals_a, n_per_variant, totals_b, n_per_variant)

    true_difference = 0.0
    coverage = np.mean((lo <= true_difference) & (true_difference <= hi))

    assert 0.93 < coverage < 0.97, f"observed coverage {coverage:.4f}"


# ---------------------------------------------------------------------------
# 3. Edge cases
# ---------------------------------------------------------------------------


def test_zero_conversions_in_both_arms():
    """Nobody converted anywhere: no evidence of a difference, and no NaN.

    p_pool is 0, so the pooled standard error is 0 and z would be 0/0. The
    statistically honest answer is that the two arms produced identical results,
    hence z = 0 and p = 1.0. Crucially this must not raise, and must not leak a
    NaN into a downstream `p < alpha` comparison -- `nan < 0.05` is False, so a
    NaN would silently vanish rather than fail loudly.
    """
    z, p = two_proportion_ztest(0, 1000, 0, 1000)

    assert not np.isnan(float(z))
    assert not np.isnan(float(p))
    assert float(z) == 0.0
    assert float(p) == 1.0


def test_everyone_converts_in_both_arms():
    """The mirror-image degenerate case: p_pool == 1, so again se == 0."""
    z, p = two_proportion_ztest(1000, 1000, 1000, 1000)

    assert float(z) == 0.0
    assert float(p) == 1.0


def test_degenerate_entries_inside_an_array_do_not_contaminate_neighbours():
    """One degenerate simulation among many must not poison the rest.

    The realistic failure mode: 10,000 simulations, a handful of which had zero
    conversions, and the whole vectorised result comes back NaN.
    """
    conv_a = np.array([0, 140, 0, 100])
    conv_b = np.array([0, 154, 5, 150])
    n = np.array([1000, 2800, 1000, 1000])

    z, p = two_proportion_ztest(conv_a, n, conv_b, n)

    assert not np.any(np.isnan(z))
    assert not np.any(np.isnan(p))
    # The all-zero simulation is the degenerate one.
    assert z[0] == 0.0 and p[0] == 1.0
    # Its neighbours are unaffected -- identical to the standalone scalar calls.
    for i in (1, 2, 3):
        z_i, p_i = two_proportion_ztest(conv_a[i], n[i], conv_b[i], n[i])
        assert z[i] == pytest.approx(float(z_i), abs=1e-12)
        assert p[i] == pytest.approx(float(p_i), abs=1e-12)


def test_one_arm_with_zero_conversions_is_not_degenerate():
    """Only a pooled rate of exactly 0 or 1 is degenerate.

    If A converts nobody but B converts plenty, that is a real and highly
    significant difference -- it must NOT be swallowed by the degenerate branch.
    """
    z, p = two_proportion_ztest(0, 1000, 50, 1000)

    assert float(z) > 0
    assert float(p) < 0.001


@pytest.mark.parametrize(
    "kwargs",
    [
        {"conv_a": -1, "n_a": 100, "conv_b": 10, "n_b": 100},
        {"conv_a": 101, "n_a": 100, "conv_b": 10, "n_b": 100},
        {"conv_a": 10, "n_a": 0, "conv_b": 10, "n_b": 100},
    ],
)
def test_impossible_counts_are_rejected(kwargs):
    """Negative conversions, conversions above visitors, or zero visitors."""
    with pytest.raises(ValueError):
        two_proportion_ztest(**kwargs)


def test_required_sample_size_rejects_a_zero_mde():
    """Detecting an effect of exactly zero would take infinite data."""
    with pytest.raises(ValueError, match="non-zero"):
        required_sample_size(0.05, 0.0)


def test_detectable_mde_raises_when_nothing_is_detectable():
    """When even a 100% lift is out of reach, say so rather than return nonsense.

    The bracket used by the root-finder runs from a vanishing lift up to the
    largest one physically possible (pushing the rate all the way to 1.0). If
    even that needs more users than are available, no root exists and brentq
    would fail with an opaque "f(a) and f(b) must have different signs".

    Reaching that state takes a high baseline: at a 50% baseline the cheapest
    possible detection still needs ~8 users per arm, so 3 is genuinely
    impossible. (At a 5% baseline the same calculation needs under one user,
    which is why a low baseline never trips this branch -- the normal
    approximation is meaningless down there, but it is not *unsolvable*.)
    """
    with pytest.raises(ValueError, match="No detectable effect"):
        detectable_mde(0.5, n_per_variant=3)


def test_negative_mde_costs_the_same_as_the_matching_positive_one():
    """Only the squared effect enters the formula, so direction is irrelevant.

    Detecting a drop from 7% to 5% costs exactly what detecting a rise from 5% to
    7% costs -- the arms are just relabelled.
    """
    n_down = required_sample_size(0.07, -2.0)  # 7% -> 5%
    n_up = required_sample_size(0.05, 2.0)  # 5% -> 7%

    assert n_down == n_up


# ---------------------------------------------------------------------------
# 4. Vectorisation
# ---------------------------------------------------------------------------


def test_array_input_matches_elementwise_scalar_calls():
    """The vectorised path must give exactly the scalar answers, elementwise.

    This is the test that lets the rest of the project trust one array call over
    10,000 simulations instead of a loop.
    """
    conv_a = np.array([c[0] for c in ZTEST_CASES])
    n_a = np.array([c[1] for c in ZTEST_CASES])
    conv_b = np.array([c[2] for c in ZTEST_CASES])
    n_b = np.array([c[3] for c in ZTEST_CASES])

    z_vec, p_vec = two_proportion_ztest(conv_a, n_a, conv_b, n_b)

    assert z_vec.shape == (len(ZTEST_CASES),)
    assert p_vec.shape == (len(ZTEST_CASES),)

    for i, (ca, na, cb, nb) in enumerate(ZTEST_CASES):
        z_scalar, p_scalar = two_proportion_ztest(ca, na, cb, nb)
        assert z_vec[i] == pytest.approx(float(z_scalar), abs=1e-12)
        assert p_vec[i] == pytest.approx(float(p_scalar), abs=1e-12)


def test_scalar_visitor_counts_broadcast_against_conversion_arrays():
    """The common shape in this project: many simulations, one fixed sample size."""
    conv_a = np.array([130, 140, 150])
    conv_b = np.array([160, 140, 120])

    z_broadcast, p_broadcast = two_proportion_ztest(conv_a, 2800, conv_b, 2800)
    z_explicit, p_explicit = two_proportion_ztest(
        conv_a, np.full(3, 2800), conv_b, np.full(3, 2800)
    )

    np.testing.assert_allclose(z_broadcast, z_explicit, atol=1e-12)
    np.testing.assert_allclose(p_broadcast, p_explicit, atol=1e-12)


def test_confidence_interval_is_vectorised_too():
    """The interval accepts arrays as well, for coverage studies."""
    conv_a = np.array([130, 140, 150])
    conv_b = np.array([160, 140, 120])

    diff, lo, hi = diff_confidence_interval(conv_a, 2800, conv_b, 2800)

    assert diff.shape == lo.shape == hi.shape == (3,)
    assert np.all(lo < diff) and np.all(diff < hi)

    for i in range(3):
        d_i, lo_i, hi_i = diff_confidence_interval(conv_a[i], 2800, conv_b[i], 2800)
        assert diff[i] == pytest.approx(float(d_i), abs=1e-12)
        assert lo[i] == pytest.approx(float(lo_i), abs=1e-12)
        assert hi[i] == pytest.approx(float(hi_i), abs=1e-12)


def _null_p_values(seed: int, n_sims: int = 10_000):
    """A/A p-values: one look at the planned end, exactly as experiment 01 does."""
    n_per_day, n_days = 200, 14
    n_per_variant = n_per_day * n_days

    conv_a, conv_b = simulate_aa(
        true_rate=0.05,
        n_per_day_per_variant=n_per_day,
        n_days=n_days,
        n_sims=n_sims,
        rng=np.random.default_rng(seed),
    )

    _, p_values = two_proportion_ztest(
        conv_a.sum(axis=1), n_per_variant, conv_b.sum(axis=1), n_per_variant
    )
    return np.asarray(p_values)


@pytest.mark.parametrize("threshold", [0.01, 0.02, 0.05, 0.10, 0.20])
def test_null_p_values_are_calibrated_at_every_decision_threshold(threshold):
    """Under the null, P(p <= t) must equal t -- at every t, not just 0.05.

    This is what calibration actually means, and it is the property the whole
    project depends on. A pipeline can hit 5% by luck while being badly wrong at
    1%, so each threshold is checked separately.

    Tolerance is 4 Monte Carlo standard errors, where se = sqrt(t(1-t)/n_sims).
    Measured across five different seeds the worst deviation observed was 2.5 se,
    so 4 se is a real check that will not flake.
    """
    n_sims = 10_000
    p_values = _null_p_values(seed=1234, n_sims=n_sims)

    observed = float(np.mean(p_values <= threshold))
    se = np.sqrt(threshold * (1 - threshold) / n_sims)

    assert abs(observed - threshold) < 4 * se, (
        f"P(p <= {threshold}) = {observed:.4f}, expected {threshold} "
        f"(off by {(observed - threshold) / se:.2f} MC standard errors)"
    )


def test_null_p_values_are_uniform_over_the_decision_region():
    """A Kolmogorov-Smirnov test for uniformity across the region that matters.

    Checking the whole distribution at once is stronger than checking a handful
    of thresholds -- but it has to be done over the region where the p-value is
    genuinely continuous.

    WHY THE RANGE IS RESTRICTED TO p <= 0.5
    ---------------------------------------
    Conversion counts are integers, so the z-statistic can only land on a
    discrete lattice and the p-value inherits that discreteness. Two consequences
    that a naive full-range KS test flags as "failure" when nothing is wrong:

    1. ~2.7% of A/A simulations produce conv_a == conv_b *exactly*, giving z = 0
       and p = 1.0 exactly. That is a point mass, and a continuous Uniform(0,1)
       has no point masses. It alone accounts for essentially the entire
       full-range KS statistic.
    2. Near p = 1 the map from z to p is steep in lattice terms: the z-lattice
       spacing here is 1/sqrt(2*n*p*(1-p)) = 0.061, which translates to a
       p-spacing of about 0.049 -- wider than a 1/30 histogram bin. So the upper
       tail is inescapably lumpy.

    Neither affects any decision anyone ever makes, all of which live in the far
    left tail. Restricting to p <= 0.5 and rescaling to [0, 1] tests uniformity
    where the discreteness is negligible; the region above is covered by the
    separate structural check below. `experiments/exp01_validate_fpr.py` plots
    all of this.
    """
    p_values = _null_p_values(seed=1234)

    lower_half = p_values[p_values <= 0.5] / 0.5
    ks = stats.kstest(lower_half, "uniform")

    assert ks.pvalue > 0.01, (
        f"p-values are not uniform over the decision region "
        f"(KS statistic {ks.statistic:.5f}, p = {ks.pvalue:.5f})"
    )


def test_full_range_nonuniformity_is_entirely_the_exact_tie_atom():
    """Pin down the one deviation from uniformity, and prove it is benign.

    Rather than ignore the full-range KS failure, this asserts the *diagnosis*:
    the entire departure from Uniform(0,1) is the point mass at p = 1.0 created
    by simulations where the two arms converted exactly the same number of users.

    Two independent things are checked:

    - The mass of that atom matches theory. conv_b - conv_a is approximately
      Normal with sd = sqrt(2*n*p*(1-p)), so the chance of landing exactly on
      zero is about 1/(sd*sqrt(2*pi)).
    - The full-range KS statistic is no larger than that atom's mass (plus
      sampling slack). If some *other* problem existed, the deviation would
      exceed what the atom can explain.

    Note the direction of the error: discreteness makes the test slightly
    CONSERVATIVE (true false positive rate at or below nominal), which is the
    safe direction to be wrong in.
    """
    n_per_variant = 2800
    true_rate = 0.05

    p_values = _null_p_values(seed=1234)

    tie_mass = float(np.mean(p_values == 1.0))

    # sd of the difference in conversion counts between two independent arms
    sd_of_difference = np.sqrt(2 * n_per_variant * true_rate * (1 - true_rate))
    # Normal approximation to the probability of an exact tie.
    predicted_tie_mass = 1.0 / (sd_of_difference * np.sqrt(2 * np.pi))

    assert tie_mass == pytest.approx(predicted_tie_mass, rel=0.25), (
        f"exact-tie mass {tie_mass:.5f} does not match the predicted "
        f"{predicted_tie_mass:.5f} -- the deviation is not the atom we think it is"
    )

    ks_statistic = stats.kstest(p_values, "uniform").statistic

    # The atom fully explains the gap; nothing else is going on.
    assert ks_statistic <= tie_mass + 0.01, (
        f"full-range KS statistic {ks_statistic:.5f} exceeds what the exact-tie "
        f"atom ({tie_mass:.5f}) can account for"
    )


# ===========================================================================
# analytical_power  (promoted from exp01 into src/ in Phase 3)
#
# Two independent yardsticks, because a power formula that is subtly wrong is
# very hard to notice by eye:
#   1. statsmodels' `zt_ind_solve_power`, a mature implementation;
#   2. the empirical power measured by exp01 -- 13.87% over 10,000 simulated
#      A/B tests. Theory that disagrees with the simulator would mean one of the
#      two is broken, and Phase 3's cost analysis rests on both.
# ===========================================================================

# The exact configuration exp01 reports on: 5.0% baseline, 0.5pp lift, 2,800
# users per arm, alpha = 0.05.
EXP01_BASELINE = 0.05
EXP01_LIFT_PP = 0.5
EXP01_N_PER_VARIANT = 2800
EXP01_EMPIRICAL_POWER = 0.1387


def test_analytical_power_matches_exp01_empirical_result():
    """Theory must land within Monte Carlo noise of exp01's measured 13.87%.

    exp01 estimates power as the mean of 10,000 Bernoulli indicators, so its own
    standard error is sqrt(p(1-p)/10000) ~= 0.0035. A gap of 2 percentage points
    is roughly 6 of those, which is a generous tolerance -- the point is to catch
    a formula that is wrong by a factor, not to re-measure the noise.
    """
    predicted = analytical_power(
        EXP01_BASELINE, EXP01_LIFT_PP, EXP01_N_PER_VARIANT, alpha=0.05
    )
    assert predicted == pytest.approx(EXP01_EMPIRICAL_POWER, abs=0.02)


@pytest.mark.parametrize(
    "baseline, lift_pp, n_per_variant",
    [
        (0.05, 0.5, 2_800),
        (0.05, 0.5, 31_231),
        (0.05, 1.0, 10_000),
        (0.10, 2.0, 2_000),
        (0.20, -3.0, 1_500),
        (0.02, 0.4, 25_000),
    ],
)
def test_analytical_power_matches_statsmodels(baseline, lift_pp, n_per_variant):
    """Cross-validate against statsmodels to within 2 percentage points.

    statsmodels works on Cohen's h (an arcsine-transformed effect size) while we
    work directly on the difference of proportions with a normal approximation.
    The two are different parameterisations of the same idea and agree closely
    but not exactly, which is why the tolerance is 0.02 rather than 1e-9. An
    exact match would actually be suspicious.
    """
    ours = analytical_power(baseline, lift_pp, n_per_variant, alpha=0.05)

    theirs = zt_ind_solve_power(
        effect_size=proportion_effectsize(baseline + lift_pp / 100.0, baseline),
        nobs1=n_per_variant,
        alpha=0.05,
        ratio=1.0,
        alternative="two-sided",
    )

    assert ours == pytest.approx(float(theirs), abs=0.02)


def test_analytical_power_inverts_required_sample_size():
    """Feed in the n solved for 80% power and 80% must come back out.

    These two functions are the same equation rearranged, so this is the tightest
    available consistency check. It also pins down that both use the *unpooled*
    variance -- if one were changed to pool, this test would fail immediately.
    """
    for baseline, mde_pp in [(0.05, 0.5), (0.10, 1.0), (0.30, 2.5)]:
        n = required_sample_size(baseline, mde_pp, alpha=0.05, power=0.80)
        assert analytical_power(baseline, mde_pp, n, alpha=0.05) == pytest.approx(
            0.80, abs=0.001
        )


def test_analytical_power_increases_with_sample_size_and_effect():
    """Monotonicity: more traffic and bigger effects can only help."""
    powers_by_n = [analytical_power(0.05, 0.5, n) for n in (1_000, 5_000, 20_000)]
    assert powers_by_n == sorted(powers_by_n)

    powers_by_lift = [analytical_power(0.05, lift, 5_000) for lift in (0.2, 0.5, 1.0)]
    assert powers_by_lift == sorted(powers_by_lift)


def test_analytical_power_at_zero_effect_equals_alpha():
    """With no effect at all, "power" degenerates into the false positive rate.

    A test cannot detect something that is not there more often than it cries
    wolf, so power(effect=0) must equal alpha exactly. This is the boundary case
    that ties the power formula back to the definition of alpha.
    """
    for alpha in (0.01, 0.05, 0.10):
        assert analytical_power(0.05, 0.0, 5_000, alpha=alpha) == pytest.approx(
            alpha, abs=1e-12
        )


def test_analytical_power_is_symmetric_in_effect_direction():
    """A 1pp gain and a 1pp loss are equally detectable by a two-sided test."""
    up = analytical_power(0.50, 1.0, 5_000)
    down = analytical_power(0.50, -1.0, 5_000)
    assert up == pytest.approx(down, abs=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"baseline_rate": 0.0, "lift_pp": 0.5, "n_per_variant": 100},
        {"baseline_rate": 1.0, "lift_pp": 0.5, "n_per_variant": 100},
        {"baseline_rate": 0.05, "lift_pp": 0.5, "n_per_variant": 0},
        {"baseline_rate": 0.05, "lift_pp": 0.5, "n_per_variant": -10},
        {"baseline_rate": 0.05, "lift_pp": np.inf, "n_per_variant": 100},
        {"baseline_rate": 0.05, "lift_pp": 99.0, "n_per_variant": 100},
    ],
)
def test_analytical_power_rejects_nonsense_inputs(kwargs):
    with pytest.raises(ValueError):
        analytical_power(**kwargs)
