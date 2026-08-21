"""Phase 1 -- synthetic A/B test data with a known ground truth.

The whole framework rests on one idea: if *we* dictate the true conversion rates,
then we know the right answer in advance. Any time a statistical method disagrees
with the truth we handed it, that is a measurable error -- not a judgement call.
Later phases count how often that happens.

Modelling assumption
--------------------
Each visitor is an independent coin flip that lands "converted" with probability
`true_rate`. The number of conversions among `n` independent visitors is therefore
a Binomial(n, true_rate) random variable. That is the only assumption in this file,
and it is worth naming explicitly because it is also the assumption the frequentist
tests in Phase 2 rely on.

A practical consequence: we never simulate individual users. Summing `n` Bernoulli
draws and taking a single Binomial(n, p) draw are *mathematically identical* -- same
distribution, same everything -- but the Binomial draw is one RNG call instead of `n`.
At 10,000 simulations x 14 days that is the difference between milliseconds and minutes.

Reproducibility
---------------
Every function takes an explicit `numpy.random.Generator`. Nothing in this module
touches global RNG state, so two callers can never silently interfere with each
other, and any result can be reproduced by passing the same seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "simulate_experiment",
    "simulate_many",
    "cumulative",
    "simulate_aa",
    "simulate_ab",
]


# ---------------------------------------------------------------------------
# Input validation
#
# These simulators are the ground truth for everything downstream, so a silently
# nonsensical input (a negative rate, zero days) would corrupt every number in
# every later phase. Failing loudly here is much cheaper than debugging a
# mysterious false positive rate in Phase 3.
# ---------------------------------------------------------------------------


def _validate_rate(rate: float, name: str) -> None:
    """Raise if `rate` is not a usable probability in [0, 1]."""
    if not np.isfinite(rate):
        raise ValueError(f"{name} must be a finite number, got {rate!r}")
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1] (it is a probability), got {rate!r}")


def _validate_positive_int(value: int, name: str) -> None:
    """Raise if `value` is not a strictly positive whole number."""
    if int(value) != value:
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value!r}")


def _validate_rng(rng: np.random.Generator) -> None:
    """Raise if `rng` is not a modern numpy Generator.

    We deliberately reject the legacy `numpy.random` module-level functions and
    `RandomState`: those share hidden global state, which makes "same seed ->
    same answer" a promise we could not actually keep.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator, e.g. numpy.random.default_rng(42); "
            f"got {type(rng).__name__}"
        )


# ---------------------------------------------------------------------------
# Single experiment -> tidy DataFrame
# ---------------------------------------------------------------------------


def simulate_experiment(
    true_rate_a: float,
    true_rate_b: float,
    n_per_day_per_variant: int,
    n_days: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate one A/B test and return it as a tidy day-by-variant table.

    Plain English
    -------------
    Imagine running a real experiment for `n_days` days. Each day, the same fixed
    number of users lands in variant A and in variant B. Some fraction of them
    convert -- buy something, sign up, click. This function invents that data for
    you, using conversion rates *you* choose, so you always know what the honest
    answer would have been.

    This is the human-readable format: one row per (day, variant), the shape you
    would get from a real analytics export, and the shape you want when eyeballing
    a single experiment. For running thousands of replications, use
    :func:`simulate_many`, which skips the DataFrame entirely.

    Parameters
    ----------
    true_rate_a, true_rate_b : float
        The *true* per-user conversion probabilities for the two variants, in
        [0, 1]. These are the ground truth: no statistical method gets to see them.
    n_per_day_per_variant : int
        Users assigned to *each* variant *each* day. Total traffic across the whole
        experiment is therefore ``2 * n_per_day_per_variant * n_days``.
    n_days : int
        Number of days the experiment runs.
    rng : numpy.random.Generator
        Source of randomness, e.g. ``numpy.random.default_rng(42)``. Passing the
        same freshly-seeded generator reproduces the data exactly.

    Returns
    -------
    pandas.DataFrame
        Long format, ``2 * n_days`` rows, sorted by day then variant, with columns:

        - ``day``         (int) 1 ... n_days
        - ``variant``     (str) "A" or "B"
        - ``visitors``    (int) users assigned that day (constant by construction)
        - ``conversions`` (int) users who converted that day

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> df = simulate_experiment(0.05, 0.055, 200, 3, rng)
    >>> list(df.columns)
    ['day', 'variant', 'visitors', 'conversions']
    >>> len(df)
    6
    """
    _validate_rate(true_rate_a, "true_rate_a")
    _validate_rate(true_rate_b, "true_rate_b")
    _validate_positive_int(n_per_day_per_variant, "n_per_day_per_variant")
    _validate_positive_int(n_days, "n_days")
    _validate_rng(rng)

    # One Binomial draw per day per variant. Binomial(n, p) IS the sum of n
    # independent Bernoulli(p) trials, so this is not an approximation to
    # simulating users one at a time -- it is the same distribution, drawn directly.
    conversions_a = rng.binomial(n_per_day_per_variant, true_rate_a, size=n_days)
    conversions_b = rng.binomial(n_per_day_per_variant, true_rate_b, size=n_days)

    days = np.arange(1, n_days + 1)

    frame = pd.DataFrame(
        {
            "day": np.concatenate([days, days]),
            "variant": np.repeat(["A", "B"], n_days),
            "visitors": np.full(2 * n_days, n_per_day_per_variant),
            "conversions": np.concatenate([conversions_a, conversions_b]),
        }
    )

    # Sort so the table reads chronologically: (1, A), (1, B), (2, A), ...
    frame = frame.sort_values(["day", "variant"], kind="stable").reset_index(drop=True)

    # Pin the dtypes rather than trusting inference -- downstream code (and the
    # tests) treat these as integers, and a silent float column would be a bug
    # that only shows up as a weird-looking report.
    frame["day"] = frame["day"].astype(int)
    frame["visitors"] = frame["visitors"].astype(int)
    frame["conversions"] = frame["conversions"].astype(int)
    frame["variant"] = frame["variant"].astype(str)

    return frame


# ---------------------------------------------------------------------------
# Many experiments -> raw arrays (the workhorse)
# ---------------------------------------------------------------------------


def simulate_many(
    true_rate_a: float,
    true_rate_b: float,
    n_per_day_per_variant: int,
    n_days: int,
    n_sims: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate `n_sims` independent A/B tests at once, as plain arrays.

    Plain English
    -------------
    Same idea as :func:`simulate_experiment`, but run ten thousand times over.
    Measuring "how often does this method get it wrong?" needs many replications,
    and a DataFrame per replication would dominate the runtime for no benefit.
    So this returns raw integer arrays: rows are simulated experiments, columns
    are days.

    The entire job is two calls to ``rng.binomial`` with a 2-D ``size``. There is
    no Python-level loop anywhere, which is why 10,000 x 14 takes milliseconds.

    Parameters
    ----------
    true_rate_a, true_rate_b : float
        True per-user conversion probabilities, in [0, 1].
    n_per_day_per_variant : int
        Users per variant per day.
    n_days : int
        Days per simulated experiment.
    n_sims : int
        Number of independent experiments to simulate.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    (conv_a, conv_b) : tuple of numpy.ndarray
        Two integer arrays of shape ``(n_sims, n_days)``. Entry ``[i, j]`` is the
        number of conversions on day ``j`` of simulation ``i``.

        These are **daily** counts, not running totals. Use :func:`cumulative`
        when you need the running totals (for example, to analyse what a
        mid-experiment "peek" would have shown).

    Notes
    -----
    Visitor counts are not returned because they are constant by construction:
    every cell has exactly ``n_per_day_per_variant`` visitors, so the caller
    already knows them. Phase 1 deliberately holds traffic fixed; variable daily
    traffic is a complication worth adding only once the basics are validated.
    """
    _validate_rate(true_rate_a, "true_rate_a")
    _validate_rate(true_rate_b, "true_rate_b")
    _validate_positive_int(n_per_day_per_variant, "n_per_day_per_variant")
    _validate_positive_int(n_days, "n_days")
    _validate_positive_int(n_sims, "n_sims")
    _validate_rng(rng)

    # Fully vectorised: one RNG call fills an entire (n_sims, n_days) grid of
    # independent Binomial(n_per_day_per_variant, rate) draws.
    conv_a = rng.binomial(n_per_day_per_variant, true_rate_a, size=(n_sims, n_days))
    conv_b = rng.binomial(n_per_day_per_variant, true_rate_b, size=(n_sims, n_days))

    return conv_a, conv_b


def cumulative(counts: np.ndarray) -> np.ndarray:
    """Running totals along the day axis -- needed for peeking analysis later.

    Plain English
    -------------
    Turns "conversions on each day" into "conversions so far". Column ``j`` of the
    result is everything that happened on days 0 through ``j`` inclusive, which is
    exactly the number an analyst would have seen had they checked the dashboard
    at the end of day ``j``.

    That makes this the bridge to the peeking experiments in a later phase: to ask
    "what if we had stopped early?", you need the data as it looked at each
    intermediate moment, not just at the end.

    Parameters
    ----------
    counts : numpy.ndarray
        Daily counts of shape ``(n_sims, n_days)`` (or any array whose axis 1 is
        the day axis).

    Returns
    -------
    numpy.ndarray
        Same shape as the input; running totals along axis 1. The final column
        equals the row-wise sum of the input.

    Examples
    --------
    >>> cumulative(np.array([[1, 2, 3], [0, 5, 1]]))
    array([[1, 3, 6],
           [0, 5, 6]])
    """
    counts = np.asarray(counts)
    if counts.ndim < 2:
        raise ValueError(
            "counts must be at least 2-D with days along axis 1, got shape "
            f"{counts.shape}"
        )
    return np.cumsum(counts, axis=1)


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------


def simulate_aa(
    true_rate: float,
    n_per_day_per_variant: int,
    n_days: int,
    n_sims: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate A/A tests: both variants share the *same* true rate.

    Plain English
    -------------
    An A/A test is an experiment against itself. Both arms get identical
    treatment, so the true difference is exactly zero -- there is genuinely
    nothing to find.

    This makes it the single most useful calibration tool in experimentation:
    **every** "statistically significant" result an A/A test produces is, by
    construction, a false positive. If a method claims significance 5% of the
    time at alpha = 0.05, it is calibrated. If it claims 20%, the method (or the
    way it is being used) is broken, and no amount of real-world A/B data would
    have revealed that.

    Parameters
    ----------
    true_rate : float
        The conversion rate shared by *both* variants.
    n_per_day_per_variant, n_days, n_sims : int
        As in :func:`simulate_many`.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    (conv_a, conv_b) : tuple of numpy.ndarray
        Daily conversion counts, each of shape ``(n_sims, n_days)``.

    Notes
    -----
    The two arrays are drawn from the same distribution but are *independent* --
    they are not copies of each other. Testing this wrapper means comparing their
    means statistically, not asserting the arrays are equal.
    """
    return simulate_many(
        true_rate_a=true_rate,
        true_rate_b=true_rate,
        n_per_day_per_variant=n_per_day_per_variant,
        n_days=n_days,
        n_sims=n_sims,
        rng=rng,
    )


def simulate_ab(
    true_rate_a: float,
    lift_pp: float,
    n_per_day_per_variant: int,
    n_days: int,
    n_sims: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate A/B tests with a real effect, specified as an **absolute** lift.

    Plain English
    -------------
    Variant B is genuinely better (or worse) than variant A by `lift_pp`
    *percentage points*::

        true_rate_b = true_rate_a + lift_pp / 100

    So a baseline of 5.0% with ``lift_pp=0.5`` means B converts at **5.5%**.

    Read that again, because conflating the two kinds of "lift" is one of the
    classic experimentation errors and it changes answers by an order of magnitude:

    - **Absolute lift (what this function takes):** 5.0% -> 5.5% is ``lift_pp=0.5``,
      a half of a percentage point.
    - **Relative lift (NOT what this takes):** 5.0% -> 5.5% is a *10% relative*
      improvement. Passing ``0.5`` here does not mean "0.5% better"; a 0.5%
      relative lift would be 5.0% -> 5.025%, which is twenty times smaller and
      would need roughly four hundred times the sample size to detect.

    Sample size scales with ``1 / effect^2``, which is why mixing these up does
    not produce a slightly-off answer -- it produces a wildly wrong one. Stating
    the unit in the parameter name (``_pp``) is a deliberate defence against that.

    Parameters
    ----------
    true_rate_a : float
        Baseline (control) conversion rate, in [0, 1].
    lift_pp : float
        Absolute lift in percentage points, added to the baseline to get B's rate.
        May be negative (variant B is worse) or zero (equivalent to an A/A test).
        The resulting ``true_rate_b`` must still land in [0, 1].
    n_per_day_per_variant, n_days, n_sims : int
        As in :func:`simulate_many`.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    (conv_a, conv_b) : tuple of numpy.ndarray
        Daily conversion counts, each of shape ``(n_sims, n_days)``.

    Raises
    ------
    ValueError
        If ``true_rate_a + lift_pp / 100`` falls outside [0, 1].
    """
    _validate_rate(true_rate_a, "true_rate_a")
    if not np.isfinite(lift_pp):
        raise ValueError(f"lift_pp must be a finite number, got {lift_pp!r}")

    # Absolute lift in percentage points: 0.5 pp on a 5.0% baseline -> 5.5%.
    true_rate_b = true_rate_a + lift_pp / 100.0

    if not 0.0 <= true_rate_b <= 1.0:
        raise ValueError(
            f"true_rate_a={true_rate_a!r} with lift_pp={lift_pp!r} implies "
            f"true_rate_b={true_rate_b!r}, which is not a valid probability. "
            "Remember lift_pp is in percentage POINTS, not a relative percentage."
        )

    return simulate_many(
        true_rate_a=true_rate_a,
        true_rate_b=true_rate_b,
        n_per_day_per_variant=n_per_day_per_variant,
        n_days=n_days,
        n_sims=n_sims,
        rng=rng,
    )
