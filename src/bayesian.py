"""Phase 4 -- Bayesian A/B testing: posteriors, P(B>A), and expected loss.

What changes and what does not
------------------------------
The frequentist machinery in :mod:`frequentist` answers "would data this extreme
be surprising if the two variants were identical?". That is a question about the
*data*, computed under an assumption about the world.

This module answers a different question: given the data actually observed, what
should I now believe about the two conversion rates? That is a statement about
the *parameters*, and it is the question everybody thinks a p-value answers.

Getting the direct answer is not free -- it requires a prior, an honest statement
of what you believed before the experiment. The prior is the price of admission,
and pretending otherwise is how Bayesian analysis gets oversold.

What this module is NOT for
---------------------------
It is not here to argue that Bayesian methods are better. `exp04_bayesian_peeking`
exists specifically to demonstrate the most misunderstood thing about them: they
do **not** fix the peeking problem. Repeatedly examining accumulating noise
inflates the error rate of a threshold-based policy regardless of which
philosophy produced the threshold.

What lives here
---------------
- :func:`beta_posterior`      -- the conjugate update (two additions)
- :func:`prob_b_beats_a_mc`   -- P(B>A) by sampling; generalises to anything
- :func:`prob_b_beats_a_exact`-- P(B>A) in closed form; validates the sampler
- :func:`expected_loss`       -- the decision rule actually used in industry
- :func:`decide`              -- ship / keep / no-decision from expected loss
- :func:`credible_interval`   -- the interval people think a CI is
- :func:`prior_sensitivity`   -- does the conclusion survive a different prior?
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import betaln, logsumexp

__all__ = [
    "beta_posterior",
    "prob_b_beats_a_mc",
    "prob_b_beats_a_exact",
    "expected_loss",
    "decide",
    "credible_interval",
    "prior_sensitivity",
]


# ---------------------------------------------------------------------------
# 4.1  The posterior
# ---------------------------------------------------------------------------


def beta_posterior(
    conversions: int | np.ndarray,
    visitors: int | np.ndarray,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior over a conversion rate, by Beta-Binomial conjugacy.

    The entire update is two additions
    ----------------------------------
    ::

        alpha_post = prior_alpha + conversions
        beta_post  = prior_beta  + (visitors - conversions)

    That is not a simplification of the real calculation -- it *is* the real
    calculation. The Beta distribution is the conjugate prior for the Binomial
    likelihood, which means the posterior is guaranteed to be another Beta, and
    its parameters are obtained by adding the observed successes and failures to
    the prior's.

    **No MCMC. No variational inference. No PyMC.** This is worth stating
    explicitly because reaching for a sampler when a closed form exists is a
    knowledge signal pointing the wrong way: it says the conjugate structure was
    not recognised. Sampling is for models that have no analytic posterior; this
    model has one, exactly, in two lines. (:func:`prob_b_beats_a_mc` does sample,
    but from the *known* posteriors, and for a different reason -- see there.)

    What the prior means, concretely
    --------------------------------
    A Beta(a, b) prior behaves exactly like having already seen ``a`` successes
    and ``b`` failures before the experiment started. So its strength is ``a+b``,
    measured in imaginary observations:

    - ``Beta(1, 1)`` -- **uniform**. One imagined success, one imagined failure;
      every conversion rate between 0 and 1 equally plausible. Total weight: 2
      observations, which anything real swamps immediately. The honest default
      when you genuinely have no information.
    - ``Beta(0.5, 0.5)`` -- **Jeffreys**. Slightly lighter than uniform and
      invariant under reparameterisation; it pulls toward 0 and 1 rather than
      toward the middle.
    - ``Beta(30, 570)`` -- centred at 30/600 = **5%**, carrying the weight of
      **600 imagined observations**. Against 2,800 real users this is a genuine
      but minority voice. Against 50 users it would dominate completely.

    That last comparison is the whole intuition for prior sensitivity: what
    matters is not whether a prior is "informative" in the abstract, but how its
    weight compares to the sample size you actually collected.

    Parameters
    ----------
    conversions : int or array-like
        Number of conversions observed. Must not exceed `visitors`.
    visitors : int or array-like
        Number of visitors observed.
    prior_alpha, prior_beta : float, optional
        Prior pseudo-counts of successes and failures. Both default to 1.0
        (uniform). Must be strictly positive.

    Returns
    -------
    (alpha_post, beta_post) : tuple of numpy.ndarray
        Posterior Beta parameters, broadcast over the inputs.

    Examples
    --------
    140 conversions from 2,800 visitors, starting from a uniform prior:

    >>> a_post, b_post = beta_posterior(140, 2800)
    >>> float(a_post), float(b_post)
    (141.0, 2661.0)

    The posterior mean sits essentially at the observed rate, nudged a hair
    toward the prior's 50%:

    >>> round(float(a_post / (a_post + b_post)), 5)
    0.05032

    A strong prior centred at 5% and worth 600 observations barely moves this
    posterior, because 2,800 real users outweigh 600 imagined ones:

    >>> a_str, b_str = beta_posterior(140, 2800, prior_alpha=30, prior_beta=570)
    >>> round(float(a_str / (a_str + b_str)), 5)
    0.05

    Arrays work elementwise, which is what the peeking experiment needs:

    >>> a_post, b_post = beta_posterior(np.array([10, 20]), np.array([100, 200]))
    >>> a_post
    array([11., 21.])
    """
    conversions = np.asarray(conversions, dtype=float)
    visitors = np.asarray(visitors, dtype=float)

    if prior_alpha <= 0 or prior_beta <= 0:
        raise ValueError(
            f"prior parameters must be strictly positive, got "
            f"prior_alpha={prior_alpha!r}, prior_beta={prior_beta!r}"
        )
    if np.any(conversions < 0) or np.any(visitors < 0):
        raise ValueError("conversions and visitors must be non-negative")
    if np.any(conversions > visitors):
        raise ValueError("conversions cannot exceed visitors")

    alpha_post = prior_alpha + conversions
    beta_post = prior_beta + (visitors - conversions)

    return alpha_post, beta_post


# ---------------------------------------------------------------------------
# 4.2  P(B > A), two independent ways
# ---------------------------------------------------------------------------


def prob_b_beats_a_mc(
    a_post: tuple[np.ndarray, np.ndarray],
    b_post: tuple[np.ndarray, np.ndarray],
    n_samples: int = 200_000,
    rng: np.random.Generator | None = None,
) -> float | np.ndarray:
    """P(B > A) by Monte Carlo: draw from both posteriors and count.

    Plain English
    -------------
    The quantity a stakeholder actually wants: **the probability that variant B
    has a higher true conversion rate than variant A**, given what was observed.
    Note that this is a genuine probability statement about the world, which is
    exactly what a p-value is not and cannot be.

    The method is as direct as it looks. Draw a plausible conversion rate for A
    from A's posterior, draw one for B from B's, ask which is bigger, and repeat
    a few hundred thousand times. The fraction of draws where B wins *is* the
    probability, to within sampling error.

    Why sample when a closed form exists
    ------------------------------------
    :func:`prob_b_beats_a_exact` computes this quantity exactly, and is the right
    tool for a single comparison. Sampling earns its place for two reasons:

    1. **It generalises.** The exact formula works for two Beta posteriors and
       nothing else. Three variants, a revenue metric, a ratio of rates, "P(B
       beats A by at least 0.2pp)" -- all of those are one-line changes here and
       have no closed form.
    2. **It scales differently.** The exact sum is O(alpha_B), so it slows down as
       the data grows. Sampling cost is fixed. At 10,000 simulations x 14 looks,
       that difference decides whether the experiment finishes.

    Accuracy: the estimate is a proportion from `n_samples` draws, so its standard
    error is at most ``0.5/sqrt(n_samples)`` -- about 0.001 at the default. Good
    to roughly three decimal places, which is why the agreement test against the
    exact formula is stated at three decimals and not more.

    Parameters
    ----------
    a_post, b_post : tuple of (alpha, beta)
        Posterior parameters as returned by :func:`beta_posterior`. Scalars give
        a scalar result; equal-length arrays are treated as independent
        comparisons and give an array of probabilities.
    n_samples : int, optional
        Draws per comparison. Default 200,000.
    rng : numpy.random.Generator, optional
        Source of randomness. A fresh default generator is used if omitted.

    Returns
    -------
    float or numpy.ndarray
        P(B > A), one value per comparison.

    Examples
    --------
    Identical posteriors are a coin flip, by symmetry:

    >>> rng = np.random.default_rng(0)
    >>> p = prob_b_beats_a_mc((141.0, 2661.0), (141.0, 2661.0), 200_000, rng)
    >>> bool(abs(p - 0.5) < 0.01)
    True

    A clearly better B is near certainty:

    >>> p = prob_b_beats_a_mc((141.0, 2661.0), (200.0, 2602.0), 200_000, rng)
    >>> bool(p > 0.99)
    True
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_samples < 1:
        raise ValueError(f"n_samples must be positive, got {n_samples!r}")

    alpha_a, beta_a = (np.asarray(x, dtype=float) for x in a_post)
    alpha_b, beta_b = (np.asarray(x, dtype=float) for x in b_post)

    scalar_input = alpha_a.ndim == 0 and alpha_b.ndim == 0

    # Shape (n_comparisons, n_samples): one row of draws per comparison, so many
    # independent comparisons are handled in a single vectorised pass. This is
    # what makes the 10,000-simulation peeking experiment tractable.
    alpha_a, beta_a, alpha_b, beta_b = np.broadcast_arrays(
        alpha_a, beta_a, alpha_b, beta_b
    )
    draw_shape = (*alpha_a.shape, n_samples)

    samples_a = rng.beta(alpha_a[..., None], beta_a[..., None], size=draw_shape)
    samples_b = rng.beta(alpha_b[..., None], beta_b[..., None], size=draw_shape)

    probability = (samples_b > samples_a).mean(axis=-1)

    return float(probability) if scalar_input else probability


def prob_b_beats_a_exact(
    a_post: tuple[float, float],
    b_post: tuple[float, float],
) -> float:
    """P(B > A) in closed form -- Evan Miller's formula, computed in log space.

    The formula
    -----------
    For independent ``A ~ Beta(alpha_A, beta_A)`` and ``B ~ Beta(alpha_B, beta_B)``
    with **integer** parameters::

                        alpha_B - 1
                           ----          B(alpha_A + i, beta_A + beta_B)
        P(B > A)  =        \\             ------------------------------------
                           /             (beta_B + i) . B(1 + i, beta_B) . B(alpha_A, beta_A)
                           ----
                            i = 0

    where ``B(x, y)`` is the Beta function. It comes from integrating the joint
    density over the region where B exceeds A; the integer restriction is what
    lets the integral collapse into a finite sum.

    Why log space is mandatory, not stylistic
    -----------------------------------------
    The Beta function underflows fast. ``B(141, 2661)`` is around 1e-300, and at
    realistic sample sizes -- ``alpha_B`` in the hundreds -- the individual terms
    are far past the edge of double precision. Computed directly, every term
    rounds to zero and the answer comes back as 0.0 with no warning at all.

    So each term is computed as a log via :func:`scipy.special.betaln`, and the
    sum is taken with :func:`scipy.special.logsumexp`, which factors out the
    largest term before exponentiating and therefore never overflows. This is the
    standard defence, and knowing to reach for it is most of the difference
    between a formula that works and one that silently returns nonsense.

    Why keep an exact version at all
    --------------------------------
    It is the independent check on :func:`prob_b_beats_a_mc`. Two implementations
    resting on completely different principles -- one an analytic sum, one random
    sampling -- agreeing to three decimals is strong evidence that both are right.
    A single implementation agreeing with itself is evidence of nothing.

    Parameters
    ----------
    a_post, b_post : tuple of (alpha, beta)
        Posterior parameters. **Must be integer-valued** (integer conversion
        counts with integer priors). Non-integer input raises.

    Returns
    -------
    float
        P(B > A), exact up to floating-point rounding.

    Raises
    ------
    ValueError
        If any parameter is not integer-valued. A Jeffreys prior of Beta(0.5,
        0.5), for instance, is fine for every other function here but has no
        closed form of this type -- use :func:`prob_b_beats_a_mc` for it.

    Examples
    --------
    Symmetric posteriors give exactly one half:

    >>> round(prob_b_beats_a_exact((141, 2661), (141, 2661)), 10)
    0.5

    A real difference:

    >>> round(prob_b_beats_a_exact((141, 2661), (169, 2633)), 4)
    0.9494

    Complementary probabilities sum to one:

    >>> forward = prob_b_beats_a_exact((141, 2661), (169, 2633))
    >>> backward = prob_b_beats_a_exact((169, 2633), (141, 2661))
    >>> round(forward + backward, 10)
    1.0

    Non-integer parameters are rejected rather than silently mis-computed:

    >>> prob_b_beats_a_exact((0.5, 10), (3, 12))
    Traceback (most recent call last):
        ...
    ValueError: prob_b_beats_a_exact requires integer-valued posterior parameters, got alpha_a=0.5, beta_a=10.0, alpha_b=3.0, beta_b=12.0. This closed form is only valid for integer parameters (integer conversions with integer priors). Use prob_b_beats_a_mc for non-integer priors such as Jeffreys Beta(0.5, 0.5).
    """
    alpha_a, beta_a = (float(x) for x in a_post)
    alpha_b, beta_b = (float(x) for x in b_post)

    values = (alpha_a, beta_a, alpha_b, beta_b)
    if not all(float(v).is_integer() for v in values):
        raise ValueError(
            "prob_b_beats_a_exact requires integer-valued posterior parameters, "
            f"got alpha_a={alpha_a}, beta_a={beta_a}, alpha_b={alpha_b}, "
            f"beta_b={beta_b}. This closed form is only valid for integer "
            "parameters (integer conversions with integer priors). Use "
            "prob_b_beats_a_mc for non-integer priors such as Jeffreys "
            "Beta(0.5, 0.5)."
        )
    if min(values) <= 0:
        raise ValueError(f"posterior parameters must be positive, got {values}")

    # i = 0, 1, ..., alpha_B - 1
    i = np.arange(int(alpha_b), dtype=float)

    # log of each summand. Every Beta function becomes a betaln, and the division
    # becomes a subtraction -- which is the entire reason this stays finite.
    log_terms = (
        betaln(alpha_a + i, beta_a + beta_b)
        - np.log(beta_b + i)
        - betaln(1.0 + i, beta_b)
        - betaln(alpha_a, beta_a)
    )

    # logsumexp subtracts the maximum before exponentiating, so intermediate
    # values stay in range no matter how small the individual terms are.
    probability = float(np.exp(logsumexp(log_terms)))

    # Guard against floating-point drift a hair outside [0, 1].
    return min(1.0, max(0.0, probability))


# ---------------------------------------------------------------------------
# 4.3  Expected loss -- the decision rule
# ---------------------------------------------------------------------------


def expected_loss(
    a_post: tuple[np.ndarray, np.ndarray],
    b_post: tuple[np.ndarray, np.ndarray],
    n_samples: int = 200_000,
    rng: np.random.Generator | None = None,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """How much conversion rate you expect to forgo by picking each variant.

    Definition
    ----------
    ::

        loss_if_choose_b = E[ max(p_A - p_B, 0) ]
        loss_if_choose_a = E[ max(p_B - p_A, 0) ]

    Read the first one carefully. In the possible worlds where A is genuinely
    better, choosing B costs you the gap ``p_A - p_B``. In the worlds where B is
    better, choosing B costs nothing -- you were right, and being right does not
    become more valuable the more right you were. The ``max(..., 0)`` encodes
    exactly that asymmetry, and the expectation averages the damage over how
    likely each world is.

    So expected loss answers: **if I ship B and I turn out to be wrong, how wrong
    am I on average?** The units are absolute conversion rate, so a loss of
    0.0005 means "0.05 percentage points of conversion, on average".

    Why this beats "P(B>A) > 0.95" as a rule
    -----------------------------------------
    P(B>A) tells you the probability you are wrong. It says nothing whatever about
    the *magnitude* of being wrong, and those come apart constantly:

    - B wins with probability 0.90, and in the 10% of worlds where it loses, it
      loses by 0.02pp. Expected loss ~ 0.00002. **Ship it** -- the downside is
      nothing.
    - B wins with probability 0.96, and in the 4% of worlds where it loses, it
      loses by 3pp. Expected loss ~ 0.0012. **Wait** -- that tail is expensive.

    A 95% threshold ships the second and blocks the first, which is backwards.
    Expected loss integrates probability and magnitude into one number, in units
    a business can actually reason about, and that is why it is the rule used in
    practice rather than a probability threshold.

    It is also the reason a decision needs no "statistical significance" at all.
    The question is never "can I rule out zero?" -- it is "what does being wrong
    cost me?".

    Parameters
    ----------
    a_post, b_post : tuple of (alpha, beta)
        Posterior parameters from :func:`beta_posterior`.
    n_samples : int, optional
        Monte Carlo draws per comparison. Default 200,000.
    rng : numpy.random.Generator, optional
        Source of randomness.

    Returns
    -------
    (loss_if_choose_a, loss_if_choose_b) : tuple
        Both in absolute conversion-rate units. Multiply by 100 for percentage
        points.

    Notes
    -----
    Both losses are non-negative by construction, and at most one of them is
    meaningfully large: whichever variant is probably better has a loss near zero.

    Examples
    --------
    Identical posteriors -- symmetric, and neither choice is safe:

    >>> rng = np.random.default_rng(0)
    >>> loss_a, loss_b = expected_loss((141.0, 2661.0), (141.0, 2661.0), 200_000, rng)
    >>> bool(abs(loss_a - loss_b) < 1e-4)
    True

    When B is clearly better, the cost of shipping B collapses to nearly nothing,
    while the cost of staying on A is real:

    >>> loss_a, loss_b = expected_loss((141.0, 2661.0), (250.0, 2552.0), 200_000, rng)
    >>> bool(loss_b < 1e-5 < loss_a)
    True
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_samples < 1:
        raise ValueError(f"n_samples must be positive, got {n_samples!r}")

    alpha_a, beta_a = (np.asarray(x, dtype=float) for x in a_post)
    alpha_b, beta_b = (np.asarray(x, dtype=float) for x in b_post)

    scalar_input = alpha_a.ndim == 0 and alpha_b.ndim == 0

    alpha_a, beta_a, alpha_b, beta_b = np.broadcast_arrays(
        alpha_a, beta_a, alpha_b, beta_b
    )
    draw_shape = (*alpha_a.shape, n_samples)

    samples_a = rng.beta(alpha_a[..., None], beta_a[..., None], size=draw_shape)
    samples_b = rng.beta(alpha_b[..., None], beta_b[..., None], size=draw_shape)

    # Regret of each choice, averaged over the posterior.
    loss_if_choose_a = np.maximum(samples_b - samples_a, 0.0).mean(axis=-1)
    loss_if_choose_b = np.maximum(samples_a - samples_b, 0.0).mean(axis=-1)

    if scalar_input:
        return float(loss_if_choose_a), float(loss_if_choose_b)
    return loss_if_choose_a, loss_if_choose_b


def decide(
    a_post: tuple[np.ndarray, np.ndarray],
    b_post: tuple[np.ndarray, np.ndarray],
    threshold: float = 0.0005,
    n_samples: int = 200_000,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ship whichever variant's expected loss has fallen below `threshold`.

    The rule
    --------
    Ship B when ``loss_if_choose_b < threshold``; keep A when
    ``loss_if_choose_a < threshold``; otherwise keep running -- the data does not
    yet justify either move.

    What the threshold means
    ------------------------
    ``threshold = 0.0005`` is 0.05 percentage points, and it is a statement of
    business tolerance in plain terms: *"I am willing to be wrong by at most 0.05
    percentage points of conversion rate, on average."*

    That is a far more useful dial than alpha. It is denominated in the thing you
    care about, and it can be set from the economics -- if switching variants
    costs a week of engineering, you need a bigger edge to justify it than if it
    is a config flag. Note also what it does *not* require: no null hypothesis,
    no significance, no fixed sample size.

    Parameters
    ----------
    a_post, b_post : tuple of (alpha, beta)
        Posterior parameters from :func:`beta_posterior`.
    threshold : float, optional
        Maximum tolerable expected loss, in absolute conversion rate. Default
        0.0005 (0.05 percentage points).
    n_samples : int, optional
        Monte Carlo draws. Default 200,000.
    rng : numpy.random.Generator, optional
        Source of randomness.

    Returns
    -------
    (ship_b, keep_a, loss_if_choose_b) : tuple of numpy.ndarray
        Two boolean arrays and the underlying loss. Both booleans can be False
        (keep running); they cannot both be True unless the threshold is set
        absurdly high relative to the remaining uncertainty.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> ship_b, keep_a, loss = decide((141.0, 2661.0), (250.0, 2552.0), rng=rng)
    >>> bool(ship_b), bool(keep_a)
    (True, False)

    A dead heat justifies neither decision -- keep running:

    >>> ship_b, keep_a, _ = decide((141.0, 2661.0), (141.0, 2661.0), rng=rng)
    >>> bool(ship_b), bool(keep_a)
    (False, False)
    """
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold!r}")

    loss_a, loss_b = expected_loss(a_post, b_post, n_samples=n_samples, rng=rng)

    ship_b = np.asarray(loss_b) < threshold
    keep_a = np.asarray(loss_a) < threshold

    return ship_b, keep_a, np.asarray(loss_b)


# ---------------------------------------------------------------------------
# 4.4  Credible interval and prior sensitivity
# ---------------------------------------------------------------------------


def credible_interval(
    alpha_post: np.ndarray,
    beta_post: np.ndarray,
    level: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Equal-tailed credible interval for a conversion rate.

    Plain English
    -------------
    A 95% credible interval of [4.3%, 5.9%] means exactly what everyone wishes a
    confidence interval meant: **given the data, there is a 95% probability the
    true conversion rate lies between 4.3% and 5.9%.** It is a probability
    statement about the parameter, and it is licensed because the Bayesian
    framework treats the parameter as an uncertain quantity with a distribution.

    Contrast with the Phase 2 confidence interval
    ---------------------------------------------
    :func:`frequentist.diff_confidence_interval` produces something that looks
    almost identical and means something quite different. A 95% *confidence*
    interval is a statement about the **procedure**, not about your particular
    interval: if you repeated the whole experiment endlessly, 95% of the
    intervals generated this way would contain the true value. The true rate is
    fixed, not random; your specific interval either contains it or does not.
    There is no 95% about it once the data is in.

    So:

    - **Credible interval**: probability statement about the *parameter*, given
      this data. Requires a prior.
    - **Confidence interval**: probability statement about the *procedure*, over
      hypothetical repetitions. Requires no prior.

    The uncomfortable coincidence
    -----------------------------
    With a uniform prior and a decent sample size, the two intervals are
    numerically almost the same -- often to two or three decimal places. **That
    coincidence is precisely why the near-universal misinterpretation of
    confidence intervals is so durable.** People read a confidence interval as
    though it were a credible interval, and because the numbers nearly coincide
    in the common case, they are almost never punished for it. The interpretation
    is wrong; the number is fine. It stops being fine with small samples, strong
    priors, or anything more complicated than a proportion.

    "Equal-tailed" means 2.5% of posterior probability is cut from each end. The
    alternative is the HDI (highest density interval), which is the *shortest*
    interval containing 95%. They differ for skewed posteriors; equal-tailed is
    used here because it is simple, standard, and monotone under
    reparameterisation.

    Parameters
    ----------
    alpha_post, beta_post : array-like
        Posterior Beta parameters from :func:`beta_posterior`.
    level : float, optional
        Credible level, strictly between 0 and 1. Default 0.95.

    Returns
    -------
    (lower, upper) : tuple of numpy.ndarray
        Interval bounds, in absolute conversion rate.

    Examples
    --------
    >>> lower, upper = credible_interval(141.0, 2661.0)
    >>> round(float(lower), 4), round(float(upper), 4)
    (0.0425, 0.0587)

    Four times the data roughly halves the width, as sqrt(n) demands:

    >>> narrow_lower, narrow_upper = credible_interval(561.0, 10641.0)
    >>> round(float((upper - lower) / (narrow_upper - narrow_lower)), 2)
    2.0
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie strictly between 0 and 1, got {level!r}")

    alpha_post = np.asarray(alpha_post, dtype=float)
    beta_post = np.asarray(beta_post, dtype=float)

    if np.any(alpha_post <= 0) or np.any(beta_post <= 0):
        raise ValueError("posterior parameters must be strictly positive")

    tail = (1.0 - level) / 2.0

    lower = stats.beta.ppf(tail, alpha_post, beta_post)
    upper = stats.beta.ppf(1.0 - tail, alpha_post, beta_post)

    return lower, upper


def prior_sensitivity(
    conv_a: int,
    n_a: int,
    conv_b: int,
    n_b: int,
    priors: list[tuple[str, float, float]],
    n_samples: int = 200_000,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Recompute the conclusion under several priors -- does it survive?

    Why this is not optional
    ------------------------
    The prior is the one input a frequentist analysis does not require, so it is
    the obvious line of attack: *"you only got that answer because of the prior
    you picked."* The only real answer is to show the work -- run the analysis
    under a spread of priors, from uninformative to deliberately wrong, and
    report where (if anywhere) the conclusion flips.

    If the answer holds across all of them, the prior was never doing the work
    and the objection is dead. If it flips under a defensible prior, that is a
    genuine finding about the fragility of the conclusion, and far better
    discovered here than in a review.

    A useful mental model: a Beta(a, b) prior weighs ``a + b`` imagined
    observations against your ``n`` real ones. Whether a prior "matters" is
    therefore not a property of the prior at all -- it is a ratio.

    Parameters
    ----------
    conv_a, n_a, conv_b, n_b : int
        Observed conversions and visitors for each variant.
    priors : list of (name, prior_alpha, prior_beta)
        Priors to evaluate. The name is carried through for reporting.
    n_samples : int, optional
        Monte Carlo draws per prior. Default 200,000.
    rng : numpy.random.Generator, optional
        Source of randomness. Passing one makes the comparison across priors
        reproducible.

    Returns
    -------
    list of dict
        One entry per prior with keys: ``name``, ``prior_alpha``, ``prior_beta``,
        ``prior_strength`` (a + b, in imagined observations), ``prob_b_beats_a``,
        ``loss_if_choose_a``, ``loss_if_choose_b``, ``posterior_mean_a``,
        ``posterior_mean_b``, and ``ci_a`` / ``ci_b`` credible intervals.
    """
    if rng is None:
        rng = np.random.default_rng()

    results = []

    for name, prior_alpha, prior_beta in priors:
        a_post = beta_posterior(conv_a, n_a, prior_alpha, prior_beta)
        b_post = beta_posterior(conv_b, n_b, prior_alpha, prior_beta)

        probability = prob_b_beats_a_mc(a_post, b_post, n_samples=n_samples, rng=rng)
        loss_a, loss_b = expected_loss(a_post, b_post, n_samples=n_samples, rng=rng)

        results.append(
            {
                "name": name,
                "prior_alpha": prior_alpha,
                "prior_beta": prior_beta,
                "prior_strength": prior_alpha + prior_beta,
                "prob_b_beats_a": float(probability),
                "loss_if_choose_a": float(loss_a),
                "loss_if_choose_b": float(loss_b),
                "posterior_mean_a": float(a_post[0] / (a_post[0] + a_post[1])),
                "posterior_mean_b": float(b_post[0] / (b_post[0] + b_post[1])),
                "ci_a": tuple(float(x) for x in credible_interval(*a_post)),
                "ci_b": tuple(float(x) for x in credible_interval(*b_post)),
            }
        )

    return results
