"""Tests for the Phase 1 simulator.

The simulator is the ground truth for every number this project will ever
produce. If it is subtly wrong -- say it quietly generates a 4.9% rate when told
0.05 -- then every false positive rate measured downstream is wrong too, and
nothing else in the test suite would catch it. So these tests check the
*distribution*, not just the plumbing: right mean, right variance, right shape,
right bounds.

A note on tolerances: several of these tests are statistical, so they compare
against a window rather than an exact value. Every window below is deliberately
wide relative to the Monte Carlo standard error (typically 10+ SE), which makes
these tests reliable rather than flaky -- a failure means a real bug, not bad luck.
"""

import numpy as np
import pandas as pd
import pytest

from src.simulate import (
    cumulative,
    simulate_aa,
    simulate_ab,
    simulate_experiment,
    simulate_many,
)

# Shared parameters, matching the Phase 2 validation experiment.
TRUE_RATE = 0.05
N_PER_DAY = 200
N_DAYS = 14


# ---------------------------------------------------------------------------
# Shape
# ---------------------------------------------------------------------------


def test_simulate_many_returns_expected_shape():
    """Rows are simulations, columns are days."""
    n_sims = 137  # deliberately not round, to catch a transposed shape

    conv_a, conv_b = simulate_many(
        true_rate_a=TRUE_RATE,
        true_rate_b=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=n_sims,
        rng=np.random.default_rng(0),
    )

    assert conv_a.shape == (n_sims, N_DAYS)
    assert conv_b.shape == (n_sims, N_DAYS)
    assert np.issubdtype(conv_a.dtype, np.integer)
    assert np.issubdtype(conv_b.dtype, np.integer)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def _draw(seed):
    return simulate_many(
        true_rate_a=TRUE_RATE,
        true_rate_b=TRUE_RATE + 0.005,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=200,
        rng=np.random.default_rng(seed),
    )


def test_same_seed_gives_identical_arrays():
    """The core reproducibility promise: same seed in, same data out."""
    a1, b1 = _draw(seed=42)
    a2, b2 = _draw(seed=42)

    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(b1, b2)


def test_different_seed_gives_different_arrays():
    """Different seeds must actually explore different randomness.

    Guards against a seed argument that is accepted but silently ignored -- a bug
    that would make every "independent" replication identical and quietly destroy
    every Monte Carlo estimate in the project.
    """
    a1, _ = _draw(seed=42)
    a2, _ = _draw(seed=43)

    assert not np.array_equal(a1, a2)


def test_variant_arms_are_independent_not_copies():
    """A and B must be independent draws, not the same numbers twice.

    With identical rates it would be easy to accidentally return the same array
    for both arms; that would make every simulated difference exactly zero and
    the measured false positive rate exactly 0%.
    """
    conv_a, conv_b = simulate_aa(
        true_rate=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=500,
        rng=np.random.default_rng(7),
    )

    assert not np.array_equal(conv_a, conv_b)


# ---------------------------------------------------------------------------
# Mean recovery -- the important one
# ---------------------------------------------------------------------------


def test_empirical_rate_recovers_true_rate():
    """The simulator must actually produce the rate it was asked for.

    Pools all 5,000 x 200 x 14 = 14 million simulated users and checks the overall
    conversion rate lands within 0.2 percentage points of the requested 5%.

    Context for the tolerance: the standard error of that pooled rate is
    sqrt(0.05 * 0.95 / 14e6) ~= 0.00006, so 0.002 is roughly 30 standard errors.
    This test will not flake; if it fails, the simulator is genuinely wrong.
    """
    n_sims = 5000

    conv_a, conv_b = simulate_many(
        true_rate_a=TRUE_RATE,
        true_rate_b=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=n_sims,
        rng=np.random.default_rng(2024),
    )

    total_users_per_arm = n_sims * N_PER_DAY * N_DAYS

    empirical_rate_a = conv_a.sum() / total_users_per_arm
    empirical_rate_b = conv_b.sum() / total_users_per_arm

    assert abs(empirical_rate_a - TRUE_RATE) < 0.002
    assert abs(empirical_rate_b - TRUE_RATE) < 0.002


# ---------------------------------------------------------------------------
# Variance sanity
# ---------------------------------------------------------------------------


def test_total_conversion_variance_matches_binomial():
    """Getting the mean right is not enough -- the spread must be right too.

    A simulator that produced the correct average with the wrong variance would
    give a wrong false positive rate while passing the mean test. The total across
    N_DAYS days is a sum of independent Binomials with the same p, which is itself
    Binomial(N, p) with N = n_per_day * n_days. So:

        Var(total) = N * p * (1 - p)                # binomial variance

    Tolerance is 10%. For reference, the sampling error of a variance estimated
    from 5,000 draws is about Var * sqrt(2 / (n_sims - 1)) ~= 2%, so 10% is
    roughly a 5-sigma window.
    """
    n_sims = 5000

    conv_a, _ = simulate_many(
        true_rate_a=TRUE_RATE,
        true_rate_b=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=n_sims,
        rng=np.random.default_rng(99),
    )

    totals = conv_a.sum(axis=1)  # one total per simulated experiment
    observed_variance = totals.var(ddof=1)

    n_total = N_PER_DAY * N_DAYS
    expected_variance = n_total * TRUE_RATE * (1 - TRUE_RATE)  # N * p * (1 - p)

    assert observed_variance == pytest.approx(expected_variance, rel=0.10)


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------


def test_conversions_stay_within_bounds():
    """Conversions are a count of users, so 0 <= conversions <= visitors always."""
    conv_a, conv_b = simulate_many(
        true_rate_a=0.90,  # high rate: pushes against the upper bound
        true_rate_b=0.001,  # low rate: pushes against the lower bound
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=1000,
        rng=np.random.default_rng(11),
    )

    for conversions in (conv_a, conv_b):
        assert conversions.min() >= 0
        assert conversions.max() <= N_PER_DAY


@pytest.mark.parametrize("rate", [0.0, 1.0])
def test_degenerate_rates_are_exact(rate):
    """Rates of exactly 0 and 1 are valid and produce the obvious answer."""
    conv_a, _ = simulate_many(
        true_rate_a=rate,
        true_rate_b=rate,
        n_per_day_per_variant=N_PER_DAY,
        n_days=5,
        n_sims=50,
        rng=np.random.default_rng(3),
    )

    assert np.all(conv_a == rate * N_PER_DAY)


# ---------------------------------------------------------------------------
# A/A wrapper
# ---------------------------------------------------------------------------


def test_simulate_aa_uses_the_same_rate_for_both_variants():
    """Both arms of an A/A test must come from the same underlying rate.

    Checked *statistically*, not by comparing arrays: the two arms are independent
    draws, so their data will differ -- what must match is the rate that generated
    them. Both are compared against the requested rate, and against each other.

    With 2,000 sims x 2,800 users = 5.6 million users per arm, the standard error
    of each arm's rate is about 0.00009 and of their difference about 0.00013, so
    the 0.002 window is roughly 15 standard errors wide.
    """
    n_sims = 2000

    conv_a, conv_b = simulate_aa(
        true_rate=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=n_sims,
        rng=np.random.default_rng(5),
    )

    users_per_arm = n_sims * N_PER_DAY * N_DAYS
    rate_a = conv_a.sum() / users_per_arm
    rate_b = conv_b.sum() / users_per_arm

    # Each arm matches the requested rate...
    assert abs(rate_a - TRUE_RATE) < 0.002
    assert abs(rate_b - TRUE_RATE) < 0.002
    # ...and, crucially, they match each other: no true difference exists.
    assert abs(rate_a - rate_b) < 0.002


# ---------------------------------------------------------------------------
# A/B wrapper -- percentage points, not relative percent
# ---------------------------------------------------------------------------


def test_simulate_ab_lift_is_absolute_percentage_points():
    """`lift_pp` must be an ABSOLUTE lift, not a relative one.

    This is the test that pins down the classic experimentation error. With a 5%
    baseline and lift_pp=0.5:

        correct   (absolute): 0.05 + 0.005      = 0.055
        incorrect (relative): 0.05 * (1 + 0.005) = 0.05025

    Those differ by 20x in effect size and ~400x in required sample size, so the
    window below (0.055 +/- 0.001) comfortably accepts the first and rejects the
    second.
    """
    n_sims = 3000
    baseline = 0.05
    lift_pp = 0.5

    conv_a, conv_b = simulate_ab(
        true_rate_a=baseline,
        lift_pp=lift_pp,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=n_sims,
        rng=np.random.default_rng(17),
    )

    users_per_arm = n_sims * N_PER_DAY * N_DAYS
    rate_a = conv_a.sum() / users_per_arm
    rate_b = conv_b.sum() / users_per_arm

    assert rate_a == pytest.approx(0.05, abs=0.001)
    assert rate_b == pytest.approx(0.055, abs=0.001)

    # And explicitly reject the relative-lift reading.
    relative_interpretation = baseline * (1 + lift_pp / 100)  # 0.05025
    assert abs(rate_b - 0.055) < abs(rate_b - relative_interpretation)


def test_simulate_ab_accepts_negative_lift():
    """A negative lift means variant B is genuinely worse."""
    n_sims = 2000

    conv_a, conv_b = simulate_ab(
        true_rate_a=0.10,
        lift_pp=-2.0,  # 10% -> 8%
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=n_sims,
        rng=np.random.default_rng(23),
    )

    users_per_arm = n_sims * N_PER_DAY * N_DAYS
    assert conv_b.sum() / users_per_arm == pytest.approx(0.08, abs=0.001)
    assert conv_a.sum() / users_per_arm == pytest.approx(0.10, abs=0.001)


def test_simulate_ab_rejects_impossible_lift():
    """A lift that pushes the rate past 100% is a bug, not a rounding issue."""
    with pytest.raises(ValueError, match="percentage POINTS"):
        simulate_ab(
            true_rate_a=0.95,
            lift_pp=10.0,  # would imply a 105% conversion rate
            n_per_day_per_variant=N_PER_DAY,
            n_days=N_DAYS,
            n_sims=10,
            rng=np.random.default_rng(0),
        )


# ---------------------------------------------------------------------------
# cumulative()
# ---------------------------------------------------------------------------


def test_cumulative_produces_running_totals():
    """Hand-checked example: running totals along the day axis."""
    counts = np.array([[1, 2, 3], [0, 5, 1]])

    np.testing.assert_array_equal(
        cumulative(counts),
        np.array([[1, 3, 6], [0, 5, 6]]),
    )


def test_cumulative_final_column_equals_row_totals():
    """The last running total is by definition the grand total for that row."""
    conv_a, _ = simulate_many(
        true_rate_a=TRUE_RATE,
        true_rate_b=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=100,
        rng=np.random.default_rng(31),
    )

    running = cumulative(conv_a)

    assert running.shape == conv_a.shape
    np.testing.assert_array_equal(running[:, -1], conv_a.sum(axis=1))
    # Running totals of non-negative counts can never decrease.
    assert np.all(np.diff(running, axis=1) >= 0)


# ---------------------------------------------------------------------------
# simulate_experiment -- the tidy DataFrame
# ---------------------------------------------------------------------------


def test_simulate_experiment_schema():
    """The long-format table has the promised columns, dtypes and row count."""
    df = simulate_experiment(
        true_rate_a=TRUE_RATE,
        true_rate_b=TRUE_RATE + 0.005,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        rng=np.random.default_rng(1),
    )

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["day", "variant", "visitors", "conversions"]
    assert len(df) == 2 * N_DAYS  # one row per (day, variant)

    assert pd.api.types.is_integer_dtype(df["day"])
    assert pd.api.types.is_integer_dtype(df["visitors"])
    assert pd.api.types.is_integer_dtype(df["conversions"])

    assert sorted(df["day"].unique()) == list(range(1, N_DAYS + 1))
    assert set(df["variant"]) == {"A", "B"}
    assert (df["visitors"] == N_PER_DAY).all()

    # Every (day, variant) pair appears exactly once.
    assert not df.duplicated(subset=["day", "variant"]).any()

    # Bounds hold in the DataFrame form too.
    assert (df["conversions"] >= 0).all()
    assert (df["conversions"] <= df["visitors"]).all()


def test_simulate_experiment_is_reproducible():
    """Same seed, same table."""
    kwargs = dict(
        true_rate_a=TRUE_RATE,
        true_rate_b=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
    )

    first = simulate_experiment(rng=np.random.default_rng(8), **kwargs)
    second = simulate_experiment(rng=np.random.default_rng(8), **kwargs)

    pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_rate", [-0.01, 1.01, np.nan])
def test_invalid_rates_are_rejected(bad_rate):
    """A rate outside [0, 1] is not a probability and must fail loudly."""
    with pytest.raises(ValueError):
        simulate_many(
            true_rate_a=bad_rate,
            true_rate_b=TRUE_RATE,
            n_per_day_per_variant=N_PER_DAY,
            n_days=N_DAYS,
            n_sims=10,
            rng=np.random.default_rng(0),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_per_day_per_variant": 0},
        {"n_days": 0},
        {"n_sims": 0},
        {"n_days": -3},
    ],
)
def test_invalid_counts_are_rejected(kwargs):
    """Zero or negative users, days or simulations make no sense."""
    base = dict(
        true_rate_a=TRUE_RATE,
        true_rate_b=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=10,
        rng=np.random.default_rng(0),
    )
    with pytest.raises(ValueError):
        simulate_many(**{**base, **kwargs})


def test_legacy_random_state_is_rejected():
    """Only the modern Generator API is allowed.

    The legacy `RandomState` carries hidden global state, which would break the
    "same seed -> same answer" guarantee this project depends on.
    """
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        simulate_many(
            true_rate_a=TRUE_RATE,
            true_rate_b=TRUE_RATE,
            n_per_day_per_variant=N_PER_DAY,
            n_days=N_DAYS,
            n_sims=10,
            rng=np.random.RandomState(0),
        )


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------


def test_large_simulation_is_fast():
    """10,000 x 14 must be milliseconds, not minutes.

    Not a micro-benchmark -- it is a guard against someone "fixing" the vectorised
    binomial draw into a Python loop over users, which would still be *correct*
    but would make the Phase 3 experiments impractical to run.
    """
    import time

    start = time.perf_counter()
    conv_a, conv_b = simulate_many(
        true_rate_a=TRUE_RATE,
        true_rate_b=TRUE_RATE,
        n_per_day_per_variant=N_PER_DAY,
        n_days=N_DAYS,
        n_sims=10_000,
        rng=np.random.default_rng(0),
    )
    elapsed = time.perf_counter() - start

    assert conv_a.shape == (10_000, N_DAYS)
    assert conv_b.shape == (10_000, N_DAYS)
    # Very loose ceiling so this is not flaky on a busy machine; a per-user loop
    # would take on the order of a minute and blow straight through it.
    assert elapsed < 2.0, f"simulate_many took {elapsed:.3f}s -- is it vectorised?"
