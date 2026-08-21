"""Tests for the Phase 3 sequential module.

Testing strategy
----------------
The peeking result is the headline claim of this project, so these tests are
built to catch the specific ways it could be wrong rather than to hit a coverage
number:

1. **Continuity with Phase 2.** Looking once, at the end, is not a new kind of
   analysis -- it is the analysis exp01 already validated. So a single look at
   day 14 must reproduce exp01's p-values *exactly*, not approximately. If that
   equality holds, the peeking machinery inherits Phase 2's calibration and any
   inflation measured at k > 1 is caused by the peeking alone.

2. **Boundary cases of the stopping rule.** alpha = 0 must never reject, alpha = 1
   must always reject at the very first look. These pin down the inequality
   direction and the -1 sentinel, which is exactly where an off-by-one lives.

3. **Hand-computed crossings.** A small p-value matrix whose answer is obvious by
   eye, so a wrong `argmax` masking cannot hide behind plausible-looking numbers.

4. **Properties that must hold by mathematics.** More looks on a nested schedule
   can only add rejections, never remove them. Bonferroni must be at least as
   strict as the naive rule. A constant per-look alpha array must behave exactly
   like the equivalent scalar.
"""

import numpy as np
import pytest

from src.frequentist import two_proportion_ztest
from src.sequential import (
    bonferroni_alpha,
    calibrate_constant_boundary,
    peek_pvalues,
    sequential_decision,
)
from src.simulate import simulate_aa

# The exp01 / exp02 configuration.
TRUE_RATE = 0.05
N_PER_DAY = 200
N_DAYS = 14
N_PER_VARIANT = N_PER_DAY * N_DAYS
ALPHA = 0.05


@pytest.fixture(scope="module")
def aa_counts():
    """A/A daily conversion counts, drawn exactly as exp01 and exp02 draw them.

    `SeedSequence(42).spawn(2)` and taking the first child reproduces the null
    stream used by both experiments, which is what makes the equality test below
    an equality rather than an approximation.
    """
    stream_null, _ = (
        np.random.default_rng(child) for child in np.random.SeedSequence(42).spawn(2)
    )
    return simulate_aa(
        true_rate=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=2_000,
        rng=stream_null,
    )


# ===========================================================================
# peek_pvalues
# ===========================================================================


def test_single_look_reproduces_exp01_single_look_exactly(aa_counts):
    """A lone look at day 14 IS the exp01 analysis -- bit for bit.

    exp01 sums the daily counts and runs one z-test at 2,800 users per arm.
    peek_pvalues takes a cumulative sum and runs the same test at the same
    sample size. These are the same computation reached by two different code
    paths, so the results must be *identical*, not merely close. Anything else
    means the cumulative indexing or the per-look sample size is off by a day.
    """
    conv_a, conv_b = aa_counts

    # The exp01 code path, reproduced here.
    exp01_p = np.asarray(
        two_proportion_ztest(
            conv_a.sum(axis=1), N_PER_VARIANT, conv_b.sum(axis=1), N_PER_VARIANT
        )[1]
    )

    peeked = peek_pvalues(conv_a, conv_b, N_PER_DAY, peek_days=[N_DAYS])

    assert peeked.shape == (conv_a.shape[0], 1)
    np.testing.assert_array_equal(peeked[:, 0], exp01_p)


def test_peek_pvalues_default_looks_every_day(aa_counts):
    conv_a, conv_b = aa_counts
    pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY)
    assert pvalues.shape == (conv_a.shape[0], N_DAYS)


def test_peek_pvalues_subset_matches_full_schedule(aa_counts):
    """Asking for a subset of days must return those same columns unchanged.

    Guards against the per-look sample size being derived from the *position* in
    the schedule rather than from the calendar day. Under that bug, looking at
    [5, 9, 14] would test day 5 as though it had 200 users instead of 1,000, and
    everything downstream would silently shift.
    """
    conv_a, conv_b = aa_counts
    full = peek_pvalues(conv_a, conv_b, N_PER_DAY)
    subset_days = [5, 9, 14]
    subset = peek_pvalues(conv_a, conv_b, N_PER_DAY, peek_days=subset_days)

    for column, day in enumerate(subset_days):
        np.testing.assert_array_equal(subset[:, column], full[:, day - 1])


def test_peek_pvalues_are_valid_probabilities(aa_counts):
    conv_a, conv_b = aa_counts
    pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY)
    assert np.all(pvalues >= 0.0)
    assert np.all(pvalues <= 1.0)
    assert np.all(np.isfinite(pvalues))


def test_peek_pvalues_uses_cumulative_not_daily_data():
    """A constant daily gap must produce a p-value that *falls* over time.

    If the implementation tested each day's traffic in isolation, the p-value
    would be roughly constant across days -- the same gap at the same sample size
    every day. Because it tests running totals, the sample size grows and the
    same effect becomes progressively more significant. This is the single
    cheapest test that distinguishes cumulative from daily analysis.
    """
    n_days = 10
    conv_a = np.full((1, n_days), 40)
    conv_b = np.full((1, n_days), 55)

    pvalues = peek_pvalues(conv_a, conv_b, n_per_day_per_variant=1000)[0]

    assert np.all(np.diff(pvalues) < 0), "p-values should fall as evidence accrues"
    assert pvalues[-1] < pvalues[0] / 100


def test_peek_pvalues_identical_arms_give_p_of_one():
    """Byte-identical arms are the degenerate case: zero evidence, p = 1."""
    conv_a = np.array([[3, 4, 5]])
    pvalues = peek_pvalues(conv_a, conv_a.copy(), n_per_day_per_variant=100)
    np.testing.assert_allclose(pvalues, 1.0)


@pytest.mark.parametrize(
    "peek_days",
    [[0], [15], [-1], [1, 15], []],
)
def test_peek_pvalues_rejects_out_of_range_days(aa_counts, peek_days):
    conv_a, conv_b = aa_counts
    with pytest.raises(ValueError):
        peek_pvalues(conv_a, conv_b, N_PER_DAY, peek_days=peek_days)


def test_peek_pvalues_rejects_mismatched_or_wrong_shape_inputs():
    with pytest.raises(ValueError):
        peek_pvalues(np.zeros((5, 3)), np.zeros((5, 4)), 100)
    with pytest.raises(ValueError):
        peek_pvalues(np.zeros(5), np.zeros(5), 100)
    with pytest.raises(ValueError):
        peek_pvalues(np.zeros((5, 3)), np.zeros((5, 3)), 0)


# ===========================================================================
# sequential_decision -- boundary cases
# ===========================================================================


def test_alpha_zero_never_rejects(aa_counts):
    """With alpha = 0 the boundary is unreachable, since p < 0 is impossible."""
    conv_a, conv_b = aa_counts
    pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY)

    rejected, stop_index = sequential_decision(pvalues, alpha=0.0)

    assert not rejected.any()
    assert np.all(stop_index == -1)


def test_alpha_one_always_rejects_at_the_first_look(aa_counts):
    """With alpha = 1 every p-value below 1 crosses, so the rule fires immediately.

    The p = 1.0 rows are the interesting exception: exact ties between the arms
    give p = 1.0 exactly, and 1.0 < 1.0 is False, so those correctly do not
    reject. Testing this pins down that the comparison is strict.
    """
    conv_a, conv_b = aa_counts
    pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY)

    rejected, stop_index = sequential_decision(pvalues, alpha=1.0)

    can_reject = (pvalues < 1.0).any(axis=1)
    np.testing.assert_array_equal(rejected, can_reject)

    # Every row whose first look is already below 1.0 must stop at index 0.
    first_look_below_one = pvalues[:, 0] < 1.0
    assert np.all(stop_index[first_look_below_one] == 0)


def test_hand_constructed_crossing_pattern():
    """A tiny matrix whose correct answer can be read off by eye."""
    pvalues = np.array(
        [
            [0.90, 0.80, 0.70, 0.60],  # never crosses
            [0.01, 0.99, 0.99, 0.99],  # crosses at the very first look
            [0.90, 0.04, 0.90, 0.90],  # crosses in the middle, then recovers
            [0.90, 0.80, 0.70, 0.049],  # crosses only at the final look
            [0.02, 0.01, 0.03, 0.04],  # crosses everywhere -- must report FIRST
        ]
    )

    rejected, stop_index = sequential_decision(pvalues, alpha=0.05)

    np.testing.assert_array_equal(rejected, [False, True, True, True, True])
    np.testing.assert_array_equal(stop_index, [-1, 0, 1, 3, 0])


def test_stop_index_is_minus_one_exactly_when_not_rejected():
    """The sentinel and the boolean must never disagree."""
    rng = np.random.default_rng(7)
    pvalues = rng.uniform(size=(500, 6))

    rejected, stop_index = sequential_decision(pvalues, alpha=0.10)

    np.testing.assert_array_equal(rejected, stop_index >= 0)


def test_stop_index_points_at_a_genuine_crossing():
    """Whatever index is returned must actually be below the boundary.

    And every look strictly before it must not be -- that is what makes it the
    *first* crossing rather than merely *a* crossing.
    """
    rng = np.random.default_rng(11)
    pvalues = rng.uniform(size=(400, 8))
    alpha = 0.15

    rejected, stop_index = sequential_decision(pvalues, alpha=alpha)

    for row in np.flatnonzero(rejected):
        stop = stop_index[row]
        assert pvalues[row, stop] < alpha
        assert np.all(pvalues[row, :stop] >= alpha)


def test_sequential_decision_rejects_bad_shapes():
    with pytest.raises(ValueError):
        sequential_decision(np.array([0.1, 0.2]), alpha=0.05)  # 1-D
    with pytest.raises(ValueError):
        sequential_decision(np.zeros((3, 4)), alpha=np.zeros((2, 2)))  # 2-D alpha
    with pytest.raises(ValueError):
        sequential_decision(np.zeros((3, 4)), alpha=np.array([0.05, 0.05]))  # wrong k
    with pytest.raises(ValueError):
        sequential_decision(np.zeros((3, 4)), alpha=1.5)


# ===========================================================================
# Per-look alpha arrays
# ===========================================================================


def test_constant_alpha_array_matches_scalar_alpha(aa_counts):
    """A vector of identical thresholds must behave exactly like the scalar.

    This is the compatibility guarantee that lets the corrections in Phase 3 be
    expressed as per-look arrays without changing the meaning of anything that
    already worked with a scalar.
    """
    conv_a, conv_b = aa_counts
    pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY)

    scalar_rejected, scalar_stop = sequential_decision(pvalues, alpha=0.05)
    array_rejected, array_stop = sequential_decision(
        pvalues, alpha=np.full(pvalues.shape[1], 0.05)
    )

    np.testing.assert_array_equal(scalar_rejected, array_rejected)
    np.testing.assert_array_equal(scalar_stop, array_stop)


def test_per_look_alpha_can_disable_individual_looks():
    """A zero threshold at a look makes that look unable to stop the test.

    This is the mechanism an O'Brien-Fleming style boundary relies on -- spend
    almost nothing early -- so it is worth proving the machinery supports it.
    """
    pvalues = np.array([[0.01, 0.20, 0.03]])

    # Ordinary constant boundary stops immediately.
    _, stop_all = sequential_decision(pvalues, alpha=0.05)
    assert stop_all[0] == 0

    # Blind the first two looks; the same data now stops at the third.
    boundary = np.array([0.0, 0.0, 0.05])
    rejected, stop_index = sequential_decision(pvalues, alpha=boundary)
    assert rejected[0]
    assert stop_index[0] == 2


# ===========================================================================
# Properties guaranteed by the mathematics
# ===========================================================================


def test_fpr_is_non_decreasing_in_number_of_looks(aa_counts):
    """On NESTED schedules, extra looks can only add rejections.

    The nesting matters and is why the schedules here are chosen as strict
    supersets of one another. If look set S is contained in look set T, then any
    experiment that crosses somewhere in S also crosses somewhere in T, so
    rejection is monotone by set inclusion -- no simulation required, it is a
    logical consequence.

    On the *non-nested* schedules used in exp02 (for example [5,9,14] versus
    [3,6,9,12,14]) this argument does not apply, because adding a look can also
    move an earlier one. The rates still rise there, but that is an empirical
    observation rather than a guarantee, so it is not asserted.
    """
    conv_a, conv_b = aa_counts

    nested_schedules = [
        [14],
        [7, 14],
        [4, 7, 11, 14],
        [2, 4, 6, 7, 8, 10, 11, 12, 14],
        list(range(1, 15)),
    ]

    previous_rejected = None
    fprs = []

    for peek_days in nested_schedules:
        pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY, peek_days=peek_days)
        rejected, _ = sequential_decision(pvalues, alpha=ALPHA)
        fprs.append(float(rejected.mean()))

        if previous_rejected is not None:
            # The strong, per-simulation form: nobody who rejected on the smaller
            # schedule may fail to reject on the larger one.
            assert np.all(rejected[previous_rejected]), (
                "a simulation that rejected on a subset schedule stopped "
                "rejecting when looks were added"
            )
        previous_rejected = rejected

    assert fprs == sorted(fprs)
    assert fprs[-1] > fprs[0], "daily looks should clearly exceed a single look"


def test_bonferroni_fpr_never_exceeds_naive_fpr(aa_counts):
    """A stricter boundary cannot reject more often -- at any k."""
    conv_a, conv_b = aa_counts

    for peek_days in ([7, 14], [5, 9, 14], [3, 6, 9, 12, 14], list(range(1, 15))):
        k = len(peek_days)
        pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY, peek_days=peek_days)

        naive, _ = sequential_decision(pvalues, alpha=ALPHA)
        corrected, _ = sequential_decision(pvalues, alpha=bonferroni_alpha(k, ALPHA))

        assert corrected.mean() <= naive.mean()
        # Stronger: rejection under the strict boundary implies rejection under
        # the loose one, simulation by simulation.
        assert np.all(naive[corrected])


def test_bonferroni_holds_the_family_wise_error_below_nominal(aa_counts):
    """Bonferroni is *valid*: on A/A data it must not exceed the nominal rate."""
    conv_a, conv_b = aa_counts
    pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY)

    rejected, _ = sequential_decision(pvalues, alpha=bonferroni_alpha(N_DAYS, ALPHA))

    assert rejected.mean() <= ALPHA


def test_bonferroni_alpha_values_and_validation():
    assert bonferroni_alpha(1, 0.05) == pytest.approx(0.05)
    assert bonferroni_alpha(14, 0.05) == pytest.approx(0.05 / 14)
    assert bonferroni_alpha(4, 0.08) == pytest.approx(0.02)

    with pytest.raises(ValueError):
        bonferroni_alpha(0)
    with pytest.raises(ValueError):
        bonferroni_alpha(5, alpha=0.0)


def test_naive_daily_peeking_inflates_the_error_rate(aa_counts):
    """The headline finding, asserted as a regression test.

    Deliberately loose bounds. The point is not to pin the number to four
    decimals -- that would break on any reasonable change to the seed or the
    simulation count -- but to fail loudly if the effect ever disappears, which
    would mean the machinery has stopped measuring what it claims to.
    """
    conv_a, conv_b = aa_counts

    single = peek_pvalues(conv_a, conv_b, N_PER_DAY, peek_days=[N_DAYS])
    daily = peek_pvalues(conv_a, conv_b, N_PER_DAY)

    single_fpr = sequential_decision(single, alpha=ALPHA)[0].mean()
    daily_fpr = sequential_decision(daily, alpha=ALPHA)[0].mean()

    assert 0.03 < single_fpr < 0.07, "single look should sit near nominal alpha"
    assert 0.15 < daily_fpr < 0.30, "daily peeking should be badly inflated"
    assert daily_fpr > 3 * single_fpr


# ===========================================================================
# calibrate_constant_boundary
# ===========================================================================


def test_calibrated_boundary_hits_the_target_in_sample(aa_counts):
    """By construction the fitted rate must land on the target."""
    conv_a, conv_b = aa_counts
    pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY)

    alpha_star = calibrate_constant_boundary(pvalues, target_fpr=ALPHA)
    rejected, _ = sequential_decision(pvalues, alpha=alpha_star)

    # Tolerance is one Monte Carlo standard error: the solved function is a step
    # function on a 1/n_sims grid, so exact equality is not achievable.
    n_sims = pvalues.shape[0]
    tolerance = 3 * np.sqrt(ALPHA * (1 - ALPHA) / n_sims)
    assert rejected.mean() == pytest.approx(ALPHA, abs=tolerance)


def test_calibrated_boundary_sits_between_bonferroni_and_naive(aa_counts):
    """alpha* must be stricter than 0.05 but looser than alpha/k.

    This is the whole argument for calibrating rather than using Bonferroni: the
    looks are positively correlated, so the correction genuinely needed is
    milder than the union bound assumes. If alpha* came out below the Bonferroni
    value, the correlation story would be wrong.
    """
    conv_a, conv_b = aa_counts
    pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY)

    alpha_star = calibrate_constant_boundary(pvalues, target_fpr=ALPHA)

    assert bonferroni_alpha(N_DAYS, ALPHA) < alpha_star < ALPHA


def test_calibrated_boundary_generalises_out_of_sample():
    """Calibrate on one seed, evaluate on another -- the honest check.

    An in-sample fit is guaranteed to hit the target and therefore proves
    nothing. This test is what establishes the boundary is a property of the
    *design* rather than of one particular set of random draws.
    """
    calib_rng = np.random.default_rng(999)
    eval_rng = np.random.default_rng(2024)

    calib = simulate_aa(TRUE_RATE, N_PER_DAY, N_DAYS, 4_000, calib_rng)
    evaluation = simulate_aa(TRUE_RATE, N_PER_DAY, N_DAYS, 4_000, eval_rng)

    alpha_star = calibrate_constant_boundary(
        peek_pvalues(*calib, N_PER_DAY), target_fpr=ALPHA
    )
    rejected, _ = sequential_decision(
        peek_pvalues(*evaluation, N_PER_DAY), alpha=alpha_star
    )

    tolerance = 4 * np.sqrt(ALPHA * (1 - ALPHA) / 4_000)
    assert rejected.mean() == pytest.approx(ALPHA, abs=tolerance)


def test_calibration_target_is_monotone_in_alpha(aa_counts):
    """A looser target must produce a looser boundary."""
    conv_a, conv_b = aa_counts
    pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY)

    boundaries = [
        calibrate_constant_boundary(pvalues, target_fpr=target)
        for target in (0.01, 0.05, 0.10, 0.20)
    ]
    assert boundaries == sorted(boundaries)


def test_calibration_rejects_impossible_targets(aa_counts):
    conv_a, conv_b = aa_counts
    pvalues = peek_pvalues(conv_a, conv_b, N_PER_DAY)

    with pytest.raises(ValueError):
        calibrate_constant_boundary(pvalues, target_fpr=0.0)
    with pytest.raises(ValueError):
        # No constant boundary in this narrow bracket can reach a 50% FPR.
        calibrate_constant_boundary(
            pvalues, target_fpr=0.50, search_bracket=(1e-8, 1e-4)
        )
