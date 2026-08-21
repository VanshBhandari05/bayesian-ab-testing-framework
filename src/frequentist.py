"""Phase 2 -- classical (frequentist) A/B test machinery, written from scratch.

Everything here could be one line of statsmodels. It is written out longhand on
purpose: the point of this project is to be able to explain *why* each number is
what it is, and a library call explains nothing. The library versions are used in
`tests/test_frequentist.py` as an independent check that this code is right.

What lives here
---------------
- :func:`two_proportion_ztest`        -- is the observed gap bigger than noise?
- :func:`diff_confidence_interval`    -- how big is the gap, with uncertainty?
- :func:`required_sample_size`        -- how much traffic do I need?
- :func:`detectable_mde`              -- given the traffic I have, what can I see?
- :func:`analytical_power`            -- given the traffic I have, how often do I catch a real effect?

The normal approximation
------------------------
All four rest on the same approximation. A sample proportion p_hat, computed from
n independent users, is approximately Normal with mean p and variance p(1-p)/n --
that is the Central Limit Theorem applied to Bernoulli trials. It is an
*approximation*, and it degrades when n*p is small (a common rule of thumb is that
you want at least ~10 expected conversions per arm). At the sample sizes used in
this project (2,800 users at a 5% rate -> ~140 expected conversions) it is very
comfortable, and the A/A validation experiment confirms that empirically rather
than taking it on faith.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize
from scipy import stats

__all__ = [
    "two_proportion_ztest",
    "diff_confidence_interval",
    "required_sample_size",
    "detectable_mde",
    "analytical_power",
]


def _as_scalar_if_0d(array: np.ndarray) -> np.ndarray:
    """Unwrap a 0-d array into a numpy scalar, leaving real arrays untouched.

    Purely cosmetic: it means a scalar call returns something that prints and
    formats like a plain float, while an array call still returns an array.
    """
    return array[()] if array.ndim == 0 else array


# ---------------------------------------------------------------------------
# 2.1  Two-proportion z-test
# ---------------------------------------------------------------------------


def two_proportion_ztest(
    conv_a: int | np.ndarray,
    n_a: int | np.ndarray,
    conv_b: int | np.ndarray,
    n_b: int | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Test whether two conversion rates differ by more than chance would explain.

    Plain English -- what the p-value means
    ---------------------------------------
    Suppose the two variants are *genuinely identical* -- same true conversion
    rate, and every difference you see is just the luck of which users happened to
    land in which bucket. The p-value is the probability that pure luck would have
    produced a gap **at least as large as the one you observed**, in either
    direction.

    A small p-value means "luck alone rarely does this", which is evidence
    against the two variants being identical.

    What the p-value is NOT
    -----------------------
    It is **not** the probability that the null hypothesis is true. It is not the
    probability that you are wrong, and 1 - p is not the probability that B beats
    A. The p-value is computed by *assuming* the null is true; it can never turn
    around and tell you how likely that assumption was. Answering "what is the
    probability B is better?" requires a prior and Bayes' rule -- which is exactly
    what the Bayesian phase of this project is for.

    Also worth stating plainly: p < 0.05 is a convention, not a discovery. Even
    when nothing whatsoever is going on, 5% of experiments clear that bar. That
    fact is not a flaw being worked around -- it is the definition of alpha, and
    `experiments/exp01_validate_fpr.py` exists to confirm this implementation hits
    it on the nose.

    Parameters
    ----------
    conv_a, conv_b : int or array-like
        Conversion counts for variant A and variant B.
    n_a, n_b : int or array-like
        Visitor counts for variant A and variant B. Scalars broadcast against
        array conversion counts, which is the common case: thousands of simulated
        experiments that all ran to the same fixed sample size.

    Returns
    -------
    (z_statistic, two_sided_p_value) : tuple of numpy.ndarray
        Arrays shaped by numpy broadcasting of the four inputs (numpy scalars if
        every input was a scalar).

        ``z`` is signed from A's point of view: **positive means B converted
        better than A**, because the numerator is ``p_b - p_a``.

    Notes
    -----
    Vectorised on purpose. Measuring a false positive rate means running the test
    on 10,000 simulated experiments; doing that in a Python loop would take
    minutes, and this takes a few milliseconds.

    Degenerate inputs (nobody converted in either arm, or everybody did) are
    handled explicitly -- see the comments in the body.

    Examples
    --------
    A 5.00% vs 5.50% result on 2,800 users per arm -- the project's headline
    scenario. Note that a genuine half-point lift is nowhere near significant at
    this sample size, which is the point Diagnostic 3 of experiment 01 makes:

    >>> z, p = two_proportion_ztest(140, 2800, 154, 2800)
    >>> round(float(z), 4), round(float(p), 4)
    (0.8388, 0.4016)
    """
    # Work in float arrays throughout so integer division and broadcasting behave.
    conv_a = np.asarray(conv_a, dtype=float)
    n_a = np.asarray(n_a, dtype=float)
    conv_b = np.asarray(conv_b, dtype=float)
    n_b = np.asarray(n_b, dtype=float)

    if np.any(n_a <= 0) or np.any(n_b <= 0):
        raise ValueError("n_a and n_b must be strictly positive")
    if np.any(conv_a < 0) or np.any(conv_b < 0):
        raise ValueError("conversion counts cannot be negative")
    if np.any(conv_a > n_a) or np.any(conv_b > n_b):
        raise ValueError("conversion counts cannot exceed visitor counts")

    # Observed sample proportions.
    p_a = conv_a / n_a
    p_b = conv_b / n_b

    # --- Pooled proportion -------------------------------------------------
    # The null hypothesis says both arms share ONE common rate. Under that
    # assumption the best estimate of that single rate uses all the data at once,
    # so we pool the two arms together:
    #     p_pool = (conv_a + conv_b) / (n_a + n_b)
    p_pool = (conv_a + conv_b) / (n_a + n_b)

    # --- Pooled standard error of the difference ---------------------------
    # Var(p_hat) = p(1-p)/n for a sample proportion, and the two arms are
    # independent so their variances add:
    #     se = sqrt( p_pool * (1 - p_pool) * (1/n_a + 1/n_b) )
    # Using p_pool here (rather than p_a and p_b separately) is the correct
    # choice for a *test*: we are asking "how much would this statistic bounce
    # around IF the null were true", so we compute the noise under the null.
    # The confidence interval below does the opposite, and explains why.
    se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b))

    # --- Degenerate case ---------------------------------------------------
    # If p_pool is exactly 0 (nobody converted anywhere) or exactly 1 (everybody
    # did), then se == 0 and z is 0/0. Statistically there is no evidence of any
    # difference at all -- the two arms produced literally identical results --
    # so the honest answer is z = 0, p = 1.0. Masking rather than looping keeps
    # this vectorised.
    degenerate = se == 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        # --- z statistic ---------------------------------------------------
        #     z = (p_b - p_a) / se
        # i.e. "how many standard errors apart are the two arms?"
        z_raw = (p_b - p_a) / se

    z = np.where(degenerate, 0.0, z_raw)

    # --- Two-sided p-value -------------------------------------------------
    #     p = 2 * (1 - Phi(|z|))
    # Phi is the standard normal CDF. Phi(|z|) is the probability of landing
    # below |z|, so 1 - Phi(|z|) is the upper tail, and doubling it counts the
    # equally-surprising outcome in the other direction. "Two-sided" means we
    # would have been just as interested had B lost as badly as it won.
    #
    # Numerical note: for |z| beyond about 8, `1 - Phi(|z|)` underflows to
    # exactly 0 because Phi(|z|) rounds to 1.0 in double precision.
    # `2 * stats.norm.sf(|z|)` computes the same quantity without cancellation
    # and is what production code should use. The textbook form is kept here
    # because it is the one that matches the formula being explained, and at the
    # sample sizes in this project no |z| gets anywhere near 8.
    p_value_raw = 2.0 * (1.0 - stats.norm.cdf(np.abs(z)))
    p_value = np.where(degenerate, 1.0, p_value_raw)

    return _as_scalar_if_0d(z), _as_scalar_if_0d(p_value)


# ---------------------------------------------------------------------------
# 2.2  Confidence interval for the difference in rates
# ---------------------------------------------------------------------------


def diff_confidence_interval(
    conv_a: int | np.ndarray,
    n_a: int | np.ndarray,
    conv_b: int | np.ndarray,
    n_b: int | np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Estimate the size of the difference ``p_b - p_a``, with an uncertainty range.

    Plain English -- what a confidence interval means
    -------------------------------------------------
    The p-value answers a yes/no question. This answers the more useful one: *how
    big* is the difference, and how precisely do we know it?

    The correct interpretation is about the **procedure**, not this one interval:
    if you repeated this entire experiment many times and built a 95% interval
    each time in exactly this way, about 95% of those intervals would contain the
    true difference. That is a track record for the method.

    It is *not* a claim about the particular interval in front of you. Saying
    "there is a 95% probability the truth lies in [0.2pp, 1.4pp]" is the standard
    misreading. In the frequentist framework the true difference is a fixed
    number, not a random one -- it is either inside this interval or it is not,
    and no probability attaches to that. The randomness lives in which interval
    you happened to draw. (The interval that *does* support the intuitive
    reading is the Bayesian credible interval, in a later phase.)

    Practical reading: an interval that excludes 0 corresponds to a significant
    result, but the interval tells you more -- an interval of [0.01pp, 3.0pp] is
    "significant" while still being consistent with an effect too small to care
    about. That distinction is invisible in a p-value.

    Parameters
    ----------
    conv_a, conv_b : int or array-like
        Conversion counts for A and B.
    n_a, n_b : int or array-like
        Visitor counts for A and B.
    alpha : float, default 0.05
        Significance level; the interval has nominal coverage ``1 - alpha``. The
        default 0.05 gives a 95% interval.

    Returns
    -------
    (observed_diff, ci_lower, ci_upper) : tuple of float
        All three are on the **proportion** scale (0.01 = 1 percentage point),
        and all describe ``p_b - p_a``, so a positive value means B did better.
        Array inputs return arrays of the broadcast shape.

    Notes
    -----
    This is the *Wald* interval. It is the standard textbook choice and is what
    statsmodels' ``confint_proportions_2indep(..., method="wald")`` computes, but
    it is known to under-cover slightly when counts are small; Newcombe's
    score-based interval behaves better there. At this project's sample sizes the
    difference is minor, and `tests/test_frequentist.py` measures the actual
    coverage empirically rather than assuming it.

    Examples
    --------
    The interval spans zero, matching the non-significant p-value from the same
    counts -- but it also shows the data are consistent with anything from a
    0.67pp loss to a 1.67pp gain, which is the more useful summary:

    >>> diff, lo, hi = diff_confidence_interval(140, 2800, 154, 2800)
    >>> round(float(diff), 5), round(float(lo), 5), round(float(hi), 5)
    (0.005, -0.00668, 0.01668)
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha!r}")

    conv_a = np.asarray(conv_a, dtype=float)
    n_a = np.asarray(n_a, dtype=float)
    conv_b = np.asarray(conv_b, dtype=float)
    n_b = np.asarray(n_b, dtype=float)

    if np.any(n_a <= 0) or np.any(n_b <= 0):
        raise ValueError("n_a and n_b must be strictly positive")
    if np.any(conv_a < 0) or np.any(conv_b < 0):
        raise ValueError("conversion counts cannot be negative")
    if np.any(conv_a > n_a) or np.any(conv_b > n_b):
        raise ValueError("conversion counts cannot exceed visitor counts")

    p_a = conv_a / n_a
    p_b = conv_b / n_b

    observed_diff = p_b - p_a

    # --- Unpooled ("Wald") standard error ----------------------------------
    #     se_unpooled = sqrt( p_a(1-p_a)/n_a + p_b(1-p_b)/n_b )
    #
    # WHY THIS DIFFERS FROM THE TEST ABOVE -- this is the single most common
    # point of confusion in two-proportion inference, so it is worth being
    # explicit. The two functions are answering different questions:
    #
    #   two_proportion_ztest  asks "IF the two arms were identical, how often
    #                         would luck produce a gap this big?" It therefore
    #                         computes the noise *under the null*, where a single
    #                         shared rate exists -- so it POOLS the arms.
    #
    #   this function         asks "how big is the difference, really?" It makes
    #                         no assumption that the arms match -- assuming they
    #                         did would defeat the purpose of estimating the gap
    #                         -- so each arm contributes its OWN variance and
    #                         nothing is pooled.
    #
    # Consequence: at the boundary the two can disagree very slightly. An
    # interval that just barely excludes 0 does not always correspond to a
    # p-value that just barely clears alpha, because they use different standard
    # errors. That is expected behaviour, not a bug.
    se_unpooled = np.sqrt(p_a * (1.0 - p_a) / n_a + p_b * (1.0 - p_b) / n_b)

    # --- Critical value ----------------------------------------------------
    # z_{1 - alpha/2}: the point on the standard normal leaving alpha/2 in the
    # upper tail. alpha is split across two tails, hence alpha/2. For alpha=0.05
    # this is the familiar 1.959964 (the "1.96" of textbook fame).
    z_critical = stats.norm.ppf(1.0 - alpha / 2.0)

    # --- Interval ----------------------------------------------------------
    #     CI = (p_b - p_a) +/- z_{1-alpha/2} * se_unpooled
    margin_of_error = z_critical * se_unpooled
    ci_lower = observed_diff - margin_of_error
    ci_upper = observed_diff + margin_of_error

    return (
        _as_scalar_if_0d(observed_diff),
        _as_scalar_if_0d(ci_lower),
        _as_scalar_if_0d(ci_upper),
    )


# ---------------------------------------------------------------------------
# 2.3  Power analysis
# ---------------------------------------------------------------------------


def _required_sample_size_exact(
    baseline_rate: float,
    mde_pp: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Required sample size per variant as an exact (un-rounded) float.

    Factored out so :func:`detectable_mde` can invert a smooth, continuous
    function. Rounding up to a whole number of users creates tiny flat steps, and
    a root-finder handed a step function is a root-finder looking for trouble.
    """
    if not 0.0 < baseline_rate < 1.0:
        raise ValueError(
            f"baseline_rate must lie strictly between 0 and 1, got {baseline_rate!r}"
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha!r}")
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must lie strictly between 0 and 1, got {power!r}")
    if mde_pp == 0 or not np.isfinite(mde_pp):
        raise ValueError(
            "mde_pp must be a non-zero, finite number of percentage points -- "
            "detecting an effect of exactly zero requires infinite data"
        )

    p1 = baseline_rate
    # mde_pp is an ABSOLUTE lift in percentage points, matching simulate.simulate_ab.
    p2 = baseline_rate + mde_pp / 100.0

    if not 0.0 < p2 < 1.0:
        raise ValueError(
            f"baseline_rate={baseline_rate!r} with mde_pp={mde_pp!r} implies a "
            f"target rate of {p2!r}, which is not a valid probability. Remember "
            "mde_pp is in percentage POINTS, not a relative percentage."
        )

    # z_alpha: critical value for a two-sided test at level alpha. Controls the
    # false positive rate -- how often we cry wolf when nothing is happening.
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)

    # z_beta: quantile for the desired power. Controls the false NEGATIVE rate --
    # how often we miss a real effect. power = 1 - beta, so power=0.80 means we
    # accept a 20% chance of missing a true effect of exactly the MDE size.
    # Note this is norm.ppf(power), NOT norm.ppf(1 - power/2): power lives in one
    # tail only, because we only care about missing the effect, not about
    # "missing it in the wrong direction".
    z_beta = stats.norm.ppf(power)

    # --- Standard two-sided two-proportion sample size formula --------------
    #     n = (z_alpha + z_beta)^2 * (p1(1-p1) + p2(1-p2)) / (p2 - p1)^2
    #
    # Read it as: (how confident do I need to be)^2 * (how noisy is the metric)
    # / (how big is the effect I care about)^2.
    #
    # The (p2 - p1)^2 in the denominator is the punchline of the whole function:
    # sample size scales with the INVERSE SQUARE of the effect size. Halving the
    # MDE multiplies the required traffic by roughly four. That single fact
    # explains most of why real experiments run for weeks rather than days.
    numerator = (z_alpha + z_beta) ** 2 * (p1 * (1.0 - p1) + p2 * (1.0 - p2))
    denominator = (p2 - p1) ** 2

    return numerator / denominator


def required_sample_size(
    baseline_rate: float,
    mde_pp: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """How many users **per variant** are needed to reliably detect a given effect.

    Plain English
    -------------
    You are about to run an experiment. Before spending three weeks of traffic on
    it, you should know whether it can even answer your question. This function
    tells you: "to have an 80% chance of catching an effect of at least this size,
    you need this many users in each arm."

    Four numbers go in, and they trade off against each other:

    - **baseline_rate** -- how the control converts today. Rarer events are
      noisier relative to their size, so lower baselines need more traffic.
    - **mde_pp** -- the *minimum detectable effect*, the smallest lift you would
      actually care about, in percentage points. This is a business decision
      dressed up as a statistical one: it is you saying "an improvement smaller
      than this is not worth shipping."
    - **alpha** -- tolerance for false positives (crying wolf).
    - **power** -- probability of catching the effect if it is genuinely there.
      1 - power is your tolerance for false negatives (missing a real win).

    Two things people routinely get wrong
    -------------------------------------
    1. **This is PER VARIANT.** Total traffic for a two-arm test is ``2 * n``.
       Budget accordingly, or you will plan a 6-week experiment as a 3-week one.
    2. **Halving the MDE roughly QUADRUPLES the sample size.** Sample size scales
       with 1/effect^2. Going from "detect a 1pp lift" to "detect a 0.5pp lift"
       is not a bit more expensive -- it is about 4x more expensive. This is the
       most important intuition in experiment planning, and it is why chasing
       tiny effects is usually not worth it: the traffic cost explodes long
       before the business value does.

    A worked example, to make that concrete: a 5% baseline needs roughly 31,000
    users per variant to detect a 0.5pp lift at 80% power -- about 62,000 users
    in total. At 400 users a day that is over five months.

    Parameters
    ----------
    baseline_rate : float
        Control conversion rate, strictly between 0 and 1.
    mde_pp : float
        Minimum detectable effect as an **absolute** lift in percentage points
        (0.5 means 5.0% -> 5.5%). Negative values are allowed and give the same
        answer as their positive counterpart at the corresponding rate, since
        only the squared effect enters the formula.
    alpha : float, default 0.05
        Two-sided significance level.
    power : float, default 0.80
        Desired probability of detecting an effect of exactly ``mde_pp``.

    Returns
    -------
    int
        Users required **per variant**, rounded up (you cannot recruit a
        fractional user, and rounding down would leave you fractionally
        underpowered).

    Notes
    -----
    The variance term uses the two *separate* rates, ``p1(1-p1) + p2(1-p2)``, so
    it is the unpooled form. Some textbooks use a pooled variant
    ``2 * p_bar(1 - p_bar)``; the two agree to well under a percent for the effect
    sizes considered here. statsmodels takes a third route (Cohen's h, an arcsine
    transform), which is why the cross-check in the test suite allows ~2%
    tolerance instead of demanding an exact match.

    Examples
    --------
    >>> required_sample_size(0.05, 0.5)
    31231
    >>> required_sample_size(0.05, 1.0)   # doubling the MDE ~quarters the cost
    8155
    >>> round(required_sample_size(0.05, 0.5) / required_sample_size(0.05, 1.0), 2)
    3.83
    """
    exact = _required_sample_size_exact(baseline_rate, mde_pp, alpha, power)
    return math.ceil(exact)


def detectable_mde(
    baseline_rate: float,
    n_per_variant: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """The smallest effect a given amount of traffic can reliably detect.

    Plain English
    -------------
    The inverse of :func:`required_sample_size`, and usually the more honest
    question to ask. Instead of "how much traffic do I need?" (often answered
    with traffic you do not have), this asks "given the traffic I actually get,
    what is the smallest lift I have a real chance of seeing?"

    The answer is frequently sobering, and that is the point. If your site gets
    2,800 users per arm and this function says your MDE is 1.76pp on a 5% baseline
    -- a 35% relative improvement -- then any realistic optimisation is invisible
    to you at that sample size. Better to learn that before running the test than
    to run it, get p = 0.4, and wrongly conclude the change "didn't work". An
    underpowered null result means "we learned nothing", not "there is no effect".

    Parameters
    ----------
    baseline_rate : float
        Control conversion rate, strictly between 0 and 1.
    n_per_variant : int
        Users available **per variant** (so a total budget of ``2 * n``).
    alpha : float, default 0.05
        Two-sided significance level.
    power : float, default 0.80
        Desired probability of detecting the effect.

    Returns
    -------
    float
        The minimum detectable effect as a **positive absolute lift in percentage
        points**, matching the ``mde_pp`` convention used everywhere else in this
        project. Round-trips through :func:`required_sample_size` to within
        rounding error.

    Raises
    ------
    ValueError
        If no lift is detectable at this sample size -- that is, even the largest
        possible effect (pushing the rate all the way to 100%) would need more
        users than you have.

    Notes
    -----
    **Numerical vs algebraic inversion.** The sample size formula cannot be
    inverted in closed form, because the effect size appears in the variance term
    ``p2(1-p2)`` as well as in the denominator. There are two ways out:

    1. Approximate ``p2 ~= p1`` in the variance term, which linearises it and
       gives a tidy closed form.
    2. Solve the exact equation numerically.

    **This implementation uses (2), via ``scipy.optimize.brentq``.** The reason is
    consistency: option (1) introduces an approximation that ``required_sample_size``
    does not make, so the two functions would no longer be exact inverses and the
    round-trip test would only pass to within a few percent. Solving the real
    equation makes the round-trip exact up to the integer rounding, which means
    the test is checking the mathematics rather than the tolerance. Brent's
    method is a good fit here: the function is continuous and strictly monotone
    on the bracket, and brentq is bracketing (it cannot diverge the way Newton's
    method can).

    Examples
    --------
    Exact inverse of :func:`required_sample_size`:

    >>> round(detectable_mde(0.05, 31231), 4)
    0.5

    And the sobering version, at this project's actual sample size -- a 1.76pp
    MDE on a 5% baseline is a 35% relative improvement:

    >>> round(detectable_mde(0.05, 2800), 4)
    1.7602
    """
    if not 0.0 < baseline_rate < 1.0:
        raise ValueError(
            f"baseline_rate must lie strictly between 0 and 1, got {baseline_rate!r}"
        )
    if n_per_variant < 1:
        raise ValueError(f"n_per_variant must be at least 1, got {n_per_variant!r}")

    def excess_sample_size(mde_pp: float) -> float:
        """How many more users the given MDE needs than we actually have.

        Strictly decreasing in `mde_pp`: bigger effects are cheaper to detect.
        Its root is exactly the MDE our budget buys.
        """
        return _required_sample_size_exact(baseline_rate, mde_pp, alpha, power) - n_per_variant

    # Bracket the root. Both ends are chosen so brentq is guaranteed a sign change
    # whenever a solution exists at all.
    #
    # Lower end: a vanishingly small lift, which needs an astronomical sample size
    # (n ~ 1/effect^2), so `excess` is hugely positive there.
    #
    # Upper end: the largest lift physically possible -- pushing the rate all the
    # way to 1.0. Nothing bigger exists, so if `excess` is still positive here,
    # this sample size cannot detect anything and no root exists.
    smallest_mde_pp = 1e-9
    largest_mde_pp = (1.0 - baseline_rate) * 100.0

    excess_at_largest = _required_sample_size_exact(
        baseline_rate, largest_mde_pp * (1 - 1e-12), alpha, power
    ) - n_per_variant
    if excess_at_largest > 0:
        raise ValueError(
            f"No detectable effect at n_per_variant={n_per_variant} with "
            f"baseline_rate={baseline_rate}, alpha={alpha}, power={power}: even a "
            "lift all the way to a 100% conversion rate would need more users "
            "than that. You need more traffic, not a bigger effect size."
        )

    # brentq: bracketing root-finder combining bisection (safe) with inverse
    # quadratic interpolation (fast). Guaranteed to converge given a sign change.
    mde_pp = optimize.brentq(
        excess_sample_size,
        a=smallest_mde_pp,
        b=largest_mde_pp * (1 - 1e-12),
        xtol=1e-12,
        rtol=1e-14,
    )

    return float(mde_pp)


# ---------------------------------------------------------------------------
# 2.5  Power at a given sample size
#
# Promoted here from `experiments/exp01_validate_fpr.py` in Phase 3, which needs
# it to price the cost of each stopping rule. It is the exact inverse question to
# `required_sample_size`: that function asks "how much traffic buys 80% power?",
# this one asks "given the traffic I have, what power do I actually get?".
# ---------------------------------------------------------------------------


def analytical_power(
    baseline_rate: float,
    lift_pp: float,
    n_per_variant: int,
    alpha: float = 0.05,
) -> float:
    """Probability of detecting a real effect of a given size -- the theory value.

    Plain English
    -------------
    Suppose the effect is genuinely there: B really does convert `lift_pp`
    percentage points better than A. Run the experiment at `n_per_variant` users
    per arm and test once at the end. **What fraction of the time do you actually
    catch it?** That fraction is the power.

    Power is the half of experiment design that gets skipped. Teams argue about
    alpha (how often do we cry wolf?) and never ask about beta (how often do we
    miss a real win?). A test with 14% power is not a test -- it is a coin flip
    that mostly says "no", and a "not significant" result from it carries almost
    no information, because the test would have missed a true effect six times
    out of seven.

    The maths
    ---------
    The observed difference ``p_b_hat - p_a_hat`` is approximately Normal, centred
    on the true difference ``d = p2 - p1``, with standard error::

        se = sqrt( p1(1-p1)/n + p2(1-p2)/n )

    We declare significance when the observed difference exceeds
    ``z_{1-alpha/2} * se`` in absolute value. Power is therefore the probability
    that a Normal centred on ``d`` lands outside that band::

        power = Phi( d/se - z_{1-alpha/2} )  +  Phi( -d/se - z_{1-alpha/2} )

    The first term is "significant in the right direction". The second is
    "significant in the *wrong* direction" -- catching a true improvement while
    concluding the opposite. It is utterly negligible for a real effect (order
    1e-9 here) but it is part of the exact definition, so it is included rather
    than waved away.

    Note on variance
    ----------------
    This uses the **unpooled** variance ``p1(1-p1)/n + p2(1-p2)/n``, matching
    :func:`required_sample_size`, because power is computed under the
    *alternative* -- a world where the two arms genuinely differ, so they do not
    share a single rate. :func:`two_proportion_ztest` pools instead, because a
    test operates under the null where they do. See the "Design notes" section of
    the README; this asymmetry is deliberate, not an inconsistency.

    Parameters
    ----------
    baseline_rate : float
        Control conversion rate, strictly between 0 and 1.
    lift_pp : float
        True absolute lift in **percentage points** (0.5 means 5.0% -> 5.5%),
        matching :func:`simulate.simulate_ab`. May be negative.
    n_per_variant : int
        Users per arm at the single planned analysis.
    alpha : float, optional
        Two-sided significance level of the test. Default 0.05.

    Returns
    -------
    float
        Power, between 0 and 1.

    Examples
    --------
    The configuration used throughout this project is badly underpowered -- 2,800
    users per arm catches a half-point lift on a 5% baseline about one time in
    seven:

    >>> round(analytical_power(0.05, 0.5, 2800), 4)
    0.1337

    Feed it the sample size that was solved for 80% power and it returns 80%,
    which is the round trip that proves the two functions agree:

    >>> round(analytical_power(0.05, 0.5, required_sample_size(0.05, 0.5)), 3)
    0.8

    Power rises with the size of the effect you are looking for -- the same
    traffic that struggles with a 0.5pp lift handles a 1.0pp lift comfortably:

    >>> round(analytical_power(0.05, 1.0, 10000), 4)
    0.8734
    """
    if not 0.0 < baseline_rate < 1.0:
        raise ValueError(
            f"baseline_rate must lie strictly between 0 and 1, got {baseline_rate!r}"
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha!r}")
    if n_per_variant <= 0:
        raise ValueError(f"n_per_variant must be positive, got {n_per_variant!r}")
    if not np.isfinite(lift_pp):
        raise ValueError(f"lift_pp must be a finite number, got {lift_pp!r}")

    p1 = baseline_rate
    # lift_pp is an ABSOLUTE lift in percentage points, as everywhere else here.
    p2 = baseline_rate + lift_pp / 100.0

    if not 0.0 <= p2 <= 1.0:
        raise ValueError(
            f"baseline_rate={baseline_rate!r} with lift_pp={lift_pp!r} implies a "
            f"target rate of {p2!r}, which is not a valid probability. Remember "
            "lift_pp is in percentage POINTS, not a relative percentage."
        )

    # Unpooled standard error of the difference, under the alternative.
    se = np.sqrt(p1 * (1.0 - p1) / n_per_variant + p2 * (1.0 - p2) / n_per_variant)

    if se == 0.0:
        # Both arms pinned at 0 or 1 with no variance: any nonzero difference is
        # detected with certainty, and a zero difference never is.
        return 1.0 if p1 != p2 else float(alpha)

    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)

    # How many standard errors the true effect sits away from zero. This single
    # number determines the power; everything else is bookkeeping.
    standardised_effect = abs(p2 - p1) / se

    return float(
        stats.norm.cdf(standardised_effect - z_alpha)
        + stats.norm.cdf(-standardised_effect - z_alpha)
    )
