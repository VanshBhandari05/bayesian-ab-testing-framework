"""Phase 3 -- what happens when you check an experiment more than once.

The problem in one paragraph
----------------------------
A p-value threshold of 0.05 promises a 5% false positive rate **for a single
test**. Check the same accumulating experiment every day for two weeks and you
are not running one test, you are running fourteen -- and you get to stop at
whichever one happens to look good. Each look is another chance for noise to
wander across the boundary, and because you stop the moment it does, the
wandering only has to happen once. The nominal alpha stops describing anything
real.

This module is the machinery for measuring exactly how bad that is, and for
fixing it. It contains no experiment configuration and no printing: it takes
simulated conversion counts and returns numbers. The experiments in
`experiments/` supply the scenarios and do the reporting.

What lives here
---------------
- :func:`peek_pvalues`                -- the p-value an analyst would have seen
                                         at each interim look, on cumulative data
- :func:`sequential_decision`         -- the stopping rule: stop at the first
                                         look that crosses the boundary
- :func:`bonferroni_alpha`            -- the crude fix: split alpha across looks
- :func:`calibrate_constant_boundary` -- the good fix: find the per-look
                                         threshold that restores nominal error,
                                         by simulation rather than table lookup

Why "cumulative"
----------------
An analyst peeking on day 7 does not see day 7's traffic in isolation -- they see
everything since the experiment launched. So every interim test runs on running
totals, and successive looks are heavily overlapping: the day-8 test shares 7/8
of its data with the day-7 test. That correlation is the whole reason the
inflation is *less* than a naive Bonferroni calculation would predict. Fourteen
independent tests would reject 1 - 0.95**14 = 51% of the time; fourteen
overlapping looks at one experiment reject far less often than that, because they
are mostly re-reading the same noise.

Everything is vectorised across simulations. There is no Python loop over the
10,000 replications anywhere in this file.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

from src.frequentist import two_proportion_ztest
from src.simulate import cumulative

__all__ = [
    "peek_pvalues",
    "sequential_decision",
    "bonferroni_alpha",
    "calibrate_constant_boundary",
]


# ---------------------------------------------------------------------------
# 3.1  The p-value at every interim look
# ---------------------------------------------------------------------------


def peek_pvalues(
    conv_a: np.ndarray,
    conv_b: np.ndarray,
    n_per_day_per_variant: int,
    peek_days: list[int] | np.ndarray | None = None,
) -> np.ndarray:
    """P-value at each interim look, computed on **cumulative** totals.

    Plain English
    -------------
    Replays each simulated experiment day by day and asks: if someone had opened
    the dashboard at the end of day *d*, what p-value would have been staring
    back at them? The answer uses everything observed so far, because that is
    what a dashboard shows.

    The result is the raw material for every peeking question in this project.
    Once you have the p-value at every look, "what would policy X have done?"
    becomes a rule applied to this array -- no re-simulation needed.

    Parameters
    ----------
    conv_a, conv_b : numpy.ndarray
        **Daily** conversion counts of shape ``(n_sims, n_days)``, exactly as
        returned by :func:`simulate.simulate_many`. Not running totals -- this
        function takes the cumulative sum itself.
    n_per_day_per_variant : int
        Users per variant per day. Traffic is constant by construction, so the
        sample size at the end of day ``d`` is ``n_per_day_per_variant * d`` per
        arm.
    peek_days : sequence of int, optional
        Which days to look at, **1-indexed** (day 1 is the first day, not day 0).
        ``None`` means look every single day, the most aggressive schedule
        possible. Days must fall within ``1..n_days`` and are used in the order
        given.

    Returns
    -------
    numpy.ndarray
        Two-sided p-values of shape ``(n_sims, n_peeks)``. Entry ``[i, j]`` is
        the p-value simulation ``i`` would have shown at the ``j``-th look.

    Notes
    -----
    This is one vectorised call to :func:`frequentist.two_proportion_ztest`. The
    per-look sample size is a length-``n_peeks`` vector that numpy broadcasts
    across the simulation axis, so all ``n_sims * n_peeks`` tests are computed at
    once. Looping over simulations here would turn milliseconds into minutes and
    would be the slowest thing in the project.

    Examples
    --------
    Two simulated experiments over three days, 100 users per arm per day:

    >>> import numpy as np
    >>> conv_a = np.array([[5, 5, 5], [2, 2, 2]])
    >>> conv_b = np.array([[5, 5, 5], [9, 9, 9]])
    >>> p = peek_pvalues(conv_a, conv_b, n_per_day_per_variant=100)
    >>> p.shape
    (2, 3)

    The first experiment is a dead heat at every look, so its p-value is 1.0
    throughout:

    >>> np.round(p[0], 3)
    array([1., 1., 1.])

    The second has a gap that never changes size, yet its p-value still falls as
    the sample grows -- the same effect, measured with less noise:

    >>> bool(p[1, 0] > p[1, 1] > p[1, 2])
    True

    Looking only at the final day gives the honest single-look analysis:

    >>> final = peek_pvalues(conv_a, conv_b, 100, peek_days=[3])
    >>> final.shape
    (2, 1)
    >>> bool(np.allclose(final[:, 0], p[:, 2]))
    True
    """
    conv_a = np.asarray(conv_a)
    conv_b = np.asarray(conv_b)

    if conv_a.ndim != 2 or conv_b.ndim != 2:
        raise ValueError(
            "conv_a and conv_b must be 2-D arrays of shape (n_sims, n_days), got "
            f"{conv_a.shape} and {conv_b.shape}"
        )
    if conv_a.shape != conv_b.shape:
        raise ValueError(
            f"conv_a and conv_b must have the same shape, got {conv_a.shape} "
            f"and {conv_b.shape}"
        )
    if n_per_day_per_variant <= 0:
        raise ValueError(
            f"n_per_day_per_variant must be positive, got {n_per_day_per_variant!r}"
        )

    n_days = conv_a.shape[1]

    if peek_days is None:
        # The maximally aggressive policy: look every single day.
        peek_days = np.arange(1, n_days + 1)
    else:
        peek_days = np.asarray(peek_days, dtype=int)
        if peek_days.ndim != 1 or peek_days.size == 0:
            raise ValueError(
                f"peek_days must be a non-empty 1-D sequence, got {peek_days!r}"
            )
        if peek_days.min() < 1 or peek_days.max() > n_days:
            raise ValueError(
                f"peek_days must be 1-indexed days within 1..{n_days}, got "
                f"min={peek_days.min()}, max={peek_days.max()}"
            )

    # Running totals: column d-1 holds everything observed through day d.
    cum_a = cumulative(conv_a)
    cum_b = cumulative(conv_b)

    # 1-indexed days -> 0-indexed columns. Fancy indexing selects the scheduled
    # looks in one shot, giving (n_sims, n_peeks).
    look_columns = peek_days - 1
    totals_a = cum_a[:, look_columns]
    totals_b = cum_b[:, look_columns]

    # Sample size per arm at each look. Shape (n_peeks,), which broadcasts
    # against the (n_sims, n_peeks) totals -- every simulation shares the same
    # traffic schedule, so this is a row vector, not a full matrix.
    n_at_look = n_per_day_per_variant * peek_days

    _, p_values = two_proportion_ztest(totals_a, n_at_look, totals_b, n_at_look)

    return np.asarray(p_values, dtype=float)


# ---------------------------------------------------------------------------
# 3.1  The stopping rule
# ---------------------------------------------------------------------------


def sequential_decision(
    pvalues: np.ndarray,
    alpha: float | np.ndarray = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Stop at the **first** look where the p-value crosses the boundary.

    Plain English
    -------------
    This is the policy almost everyone actually follows, whether or not they
    admit it: watch the dashboard, and the moment it goes green, call the winner
    and ship. The crucial word is *first* -- the decision is irreversible, so
    what happens on later days never gets to talk you out of it.

    Encoding that as code is what makes the damage measurable. Run it on A/A data
    where the truth is "no difference", and every rejection it returns is a
    provable mistake.

    Parameters
    ----------
    pvalues : numpy.ndarray
        Shape ``(n_sims, n_peeks)``, as returned by :func:`peek_pvalues`. Columns
        must be in chronological order, because "first crossing" is defined by
        column order.
    alpha : float or numpy.ndarray, optional
        The significance boundary. Either a scalar applied at every look, or an
        array of shape ``(n_peeks,)`` giving a **per-look** threshold. The array
        form is what makes the Phase 3 corrections expressible: Bonferroni is a
        constant ``alpha/k`` vector, a Pocock boundary is a constant calibrated
        vector, and an O'Brien-Fleming boundary would be a vector that starts
        near zero and widens. Default 0.05.

    Returns
    -------
    (rejected, stop_index) : tuple of numpy.ndarray
        ``rejected`` is a boolean array of shape ``(n_sims,)``: did this
        simulation ever cross the boundary?

        ``stop_index`` is an integer array of shape ``(n_sims,)``: the **index
        into the peek schedule** of the first crossing, or ``-1`` if it never
        crossed. It is an index, not a day -- map it back with
        ``peek_days[stop_index]`` when you want calendar days.

    Notes
    -----
    Strict inequality (``p < alpha``) is used, matching the convention in
    :mod:`frequentist` and in exp01. It also makes ``alpha=0`` a rule that never
    rejects, which is a clean boundary case to test against.

    The implementation is two vectorised passes -- ``.any(axis=1)`` for whether,
    ``.argmax(axis=1)`` for where. ``argmax`` on a boolean array returns the
    index of the first ``True``, but returns ``0`` for an all-``False`` row,
    which is why never-crossed rows must be masked to ``-1`` afterwards rather
    than trusted.

    Examples
    --------
    >>> import numpy as np
    >>> pvalues = np.array([
    ...     [0.40, 0.30, 0.20],   # never crosses
    ...     [0.01, 0.90, 0.90],   # crosses immediately, then falls apart
    ...     [0.60, 0.04, 0.01],   # crosses at the second look
    ... ])
    >>> rejected, stop_index = sequential_decision(pvalues, alpha=0.05)
    >>> rejected
    array([False,  True,  True])
    >>> stop_index
    array([-1,  0,  1])

    The second row is the recanting story in miniature: it stopped on a p of 0.01
    and would have finished at 0.90 had it been left alone.

    A stricter per-look boundary is accepted in place of a scalar -- here
    Bonferroni over three looks (0.0167), which is tight enough to disqualify
    that 0.04, so the third experiment runs an extra day before stopping:

    >>> rejected, stop_index = sequential_decision(pvalues, alpha=0.05 / 3)
    >>> stop_index
    array([-1,  0,  2])
    """
    pvalues = np.asarray(pvalues, dtype=float)

    if pvalues.ndim != 2:
        raise ValueError(
            f"pvalues must be 2-D of shape (n_sims, n_peeks), got {pvalues.shape}"
        )

    alpha_arr = np.asarray(alpha, dtype=float)

    if alpha_arr.ndim == 0:
        pass  # a scalar broadcasts across every look
    elif alpha_arr.ndim == 1:
        if alpha_arr.size != pvalues.shape[1]:
            raise ValueError(
                "per-look alpha must have one entry per look: got "
                f"{alpha_arr.size} thresholds for {pvalues.shape[1]} looks"
            )
    else:
        raise ValueError(
            "alpha must be a scalar or a 1-D array of per-look thresholds, got "
            f"shape {alpha_arr.shape}"
        )

    if np.any(alpha_arr < 0.0) or np.any(alpha_arr > 1.0):
        raise ValueError("alpha must lie in [0, 1]")

    # (n_sims, n_peeks) boolean: did this look cross its own boundary?
    crossed = pvalues < alpha_arr

    rejected = crossed.any(axis=1)

    # argmax gives the first True per row -- but also gives 0 for rows that are
    # entirely False, so those must be overwritten with the -1 sentinel.
    first_crossing = crossed.argmax(axis=1)
    stop_index = np.where(rejected, first_crossing, -1)

    return rejected, stop_index


# ---------------------------------------------------------------------------
# 3.4  The corrections
# ---------------------------------------------------------------------------


def bonferroni_alpha(n_looks: int, alpha: float = 0.05) -> float:
    """Split the error budget evenly across looks: test each at ``alpha / k``.

    Plain English
    -------------
    The simplest possible fix, and the one everybody reaches for first. If you
    are going to take fourteen shots at significance, make each shot fourteen
    times harder, so that the fourteen together add up to the 5% you were
    promised one of.

    Why it over-corrects
    --------------------
    Bonferroni bounds the family-wise error rate with the union bound:
    ``P(any rejection) <= sum of P(each rejection)``. That inequality is tight
    only when the tests are independent -- and interim looks at one accumulating
    experiment are anything but. The day-14 test shares 13/14 of its data with the
    day-13 test, so the looks are strongly positively correlated and their union
    is much smaller than the sum of the parts.

    The result is a boundary that is *valid* but conservative: it holds the false
    positive rate below the nominal level, and pays for that in power. Phase 3
    measures the size of that payment. It is also why
    :func:`calibrate_constant_boundary` exists -- the same shape of rule, but with
    the threshold measured against the actual correlation structure instead of
    bounded by an inequality that ignores it.

    Parameters
    ----------
    n_looks : int
        Number of interim analyses, ``k``.
    alpha : float, optional
        Family-wise error rate to protect. Default 0.05.

    Returns
    -------
    float
        The per-look threshold ``alpha / n_looks``.

    Examples
    --------
    >>> round(bonferroni_alpha(1), 4)
    0.05
    >>> round(bonferroni_alpha(14), 6)
    0.003571
    """
    if n_looks < 1:
        raise ValueError(f"n_looks must be at least 1, got {n_looks!r}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha!r}")

    return alpha / n_looks


def calibrate_constant_boundary(
    pvalues: np.ndarray,
    target_fpr: float = 0.05,
    search_bracket: tuple[float, float] = (1e-6, 0.5),
) -> float:
    """Find the per-look threshold that makes repeated looking cost exactly `target_fpr`.

    Plain English
    -------------
    Bonferroni guesses at the correction using an inequality. This *measures* it.
    Given the p-values a whole population of A/A experiments would have shown at
    every look, find the single constant threshold ``alpha*`` at which the
    stop-at-first-crossing rule fires on exactly 5% of them. Because the input is
    A/A data, every firing is a false positive -- so "fraction that fire" is
    literally the family-wise error rate, not a proxy for it.

    This is a **Pocock-style** boundary: one constant threshold reused at every
    look. Pocock's original 1977 values came from numerical integration over the
    joint distribution of the interim statistics; here the same quantity is
    obtained by simulation, which has the advantage of automatically respecting
    whatever happens to be true of this design -- unequal spacing between looks,
    the discreteness of binomial counts at small samples, the correlation induced
    by overlapping data -- none of which a table lookup knows about.

    On the alternative: **O'Brien-Fleming** spending functions are the industry
    standard and are deliberately *not* implemented here. They spend the alpha
    budget unevenly -- almost nothing early, most of it at the final look -- which
    makes early stopping hard but leaves the final analysis close to an
    unadjusted test. That is usually what a business wants, because it protects
    against being scared off by an early wobble while still letting a genuinely
    huge effect stop the test. A constant boundary is the simpler Pocock variant,
    and O'Brien-Fleming is deferred to a later phase.

    Parameters
    ----------
    pvalues : numpy.ndarray
        A/A p-values of shape ``(n_sims, n_peeks)`` from :func:`peek_pvalues`.
        These must come from simulations where the null is **true**, or the
        "false positive rate" being solved for is not one.
    target_fpr : float, optional
        Family-wise error rate to hit. Default 0.05.
    search_bracket : tuple of float, optional
        ``(low, high)`` bracket for the root-finder, spanning from "essentially
        never reject" to "reject constantly".

    Returns
    -------
    float
        The calibrated per-look threshold ``alpha*``. Feed it straight back into
        :func:`sequential_decision` as its ``alpha`` argument.

    Notes
    -----
    The function being solved, ``observed_fpr(alpha*) - target``, is a monotone
    **step** function: with ``n_sims`` simulations it can only take values on a
    grid of spacing ``1/n_sims``. ``brentq`` handles this fine -- it converges to
    the location of the jump that straddles the target -- but it does mean the
    precision of the answer is limited by the number of simulations rather than
    by the root-finder's tolerance.

    It also means the returned value is fitted to *this particular set of random
    draws*. Calibrating and evaluating on the same draws would overfit the
    boundary to that specific noise and flatter the result, so callers must
    calibrate on one seed and evaluate on another. The experiments in this
    project calibrate on seed 999 and evaluate on seed 42.
    """
    pvalues = np.asarray(pvalues, dtype=float)

    if pvalues.ndim != 2:
        raise ValueError(
            f"pvalues must be 2-D of shape (n_sims, n_peeks), got {pvalues.shape}"
        )
    if not 0.0 < target_fpr < 1.0:
        raise ValueError(
            f"target_fpr must lie strictly between 0 and 1, got {target_fpr!r}"
        )

    low, high = search_bracket

    def fpr_excess(candidate_alpha: float) -> float:
        """How far the observed A/A error rate sits above the target."""
        rejected, _ = sequential_decision(pvalues, alpha=candidate_alpha)
        return float(rejected.mean()) - target_fpr

    excess_low = fpr_excess(low)
    excess_high = fpr_excess(high)

    if excess_low > 0.0 or excess_high < 0.0:
        raise ValueError(
            f"search_bracket {search_bracket} does not bracket the target FPR "
            f"{target_fpr}: it spans observed rates "
            f"[{excess_low + target_fpr:.4f}, {excess_high + target_fpr:.4f}]. "
            "Widen the bracket."
        )

    return float(optimize.brentq(fpr_excess, a=low, b=high, xtol=1e-10))
