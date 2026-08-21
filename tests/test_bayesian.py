"""Tests for the Phase 4 Bayesian module.

Testing strategy
----------------
1. **Two implementations, one answer.** P(B>A) is computed two completely
   different ways -- an analytic sum in log space, and Monte Carlo sampling. They
   share no code and rest on different principles, so agreement to three decimals
   across many cases is strong evidence both are right. A single implementation
   agreeing with itself proves nothing.

2. **Exact arithmetic where exact arithmetic exists.** The conjugate update is
   two additions, so its test is an equality, not an approximation.

3. **Symmetry and conservation.** P(B>A) + P(A>B) must be 1. Identical posteriors
   must give exactly 0.5 and equal losses. These hold by mathematics regardless
   of implementation and catch whole classes of indexing and sign errors.

4. **Frequency properties.** A 95% credible interval built from a uniform prior
   should contain the truth about 95% of the time. That is a *frequentist* check
   on a Bayesian object, and it is worth running precisely because it is not
   guaranteed by construction -- it is a property this particular prior happens
   to have, and confirming it is what licenses the "they nearly coincide" claim
   made in the docstrings.
"""

import numpy as np
import pytest

from src.bayesian import (
    beta_posterior,
    credible_interval,
    decide,
    expected_loss,
    prior_sensitivity,
    prob_b_beats_a_exact,
    prob_b_beats_a_mc,
)

# Posterior pairs spanning small samples, large samples, ties, and clear winners.
AGREEMENT_CASES = [
    ((141, 2661), (141, 2661)),  # identical -- must be exactly 0.5
    ((141, 2661), (169, 2633)),  # realistic, moderate difference
    ((11, 91), (21, 181)),  # small samples, near-tie
    ((51, 951), (76, 926)),  # clear winner
    ((6, 16), (9, 13)),  # tiny samples, skewed posteriors
    ((501, 9501), (560, 9442)),  # large samples
    ((2, 2), (3, 2)),  # degenerate-ish, very wide posteriors
]


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(20240816)


# ===========================================================================
# beta_posterior
# ===========================================================================


def test_beta_posterior_is_exactly_two_additions():
    """The conjugate update has a closed form, so this is an equality test."""
    alpha_post, beta_post = beta_posterior(140, 2800)
    assert float(alpha_post) == 141.0  # 1 + 140
    assert float(beta_post) == 2661.0  # 1 + (2800 - 140)


@pytest.mark.parametrize(
    "conversions, visitors, prior_alpha, prior_beta, expected",
    [
        (0, 100, 1.0, 1.0, (1.0, 101.0)),  # nobody converted
        (100, 100, 1.0, 1.0, (101.0, 1.0)),  # everybody converted
        (140, 2800, 30.0, 570.0, (170.0, 3230.0)),  # informative prior
        (5, 20, 0.5, 0.5, (5.5, 15.5)),  # Jeffreys
        (0, 0, 1.0, 1.0, (1.0, 1.0)),  # no data: posterior IS the prior
    ],
)
def test_beta_posterior_known_values(
    conversions, visitors, prior_alpha, prior_beta, expected
):
    alpha_post, beta_post = beta_posterior(
        conversions, visitors, prior_alpha, prior_beta
    )
    assert (float(alpha_post), float(beta_post)) == expected


def test_beta_posterior_with_no_data_returns_the_prior():
    """Zero observations must leave the prior untouched -- the sanity check that
    the update is adding data rather than inventing it."""
    alpha_post, beta_post = beta_posterior(0, 0, prior_alpha=7.0, prior_beta=3.0)
    assert (float(alpha_post), float(beta_post)) == (7.0, 3.0)


def test_beta_posterior_accepts_arrays():
    alpha_post, beta_post = beta_posterior(
        np.array([10, 20, 30]), np.array([100, 200, 300])
    )
    np.testing.assert_array_equal(alpha_post, [11.0, 21.0, 31.0])
    np.testing.assert_array_equal(beta_post, [91.0, 181.0, 271.0])


def test_beta_posterior_mean_approaches_observed_rate_as_n_grows():
    """The prior's influence must fade as sqrt-of-nothing -- it fades as 1/n."""
    gaps = []
    for n in (100, 1_000, 10_000, 100_000):
        alpha_post, beta_post = beta_posterior(int(0.05 * n), n)
        posterior_mean = float(alpha_post / (alpha_post + beta_post))
        gaps.append(abs(posterior_mean - 0.05))
    assert gaps == sorted(gaps, reverse=True)
    assert gaps[-1] < 1e-4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"conversions": 10, "visitors": 5},  # more conversions than visitors
        {"conversions": -1, "visitors": 100},
        {"conversions": 10, "visitors": 100, "prior_alpha": 0.0},
        {"conversions": 10, "visitors": 100, "prior_beta": -1.0},
    ],
)
def test_beta_posterior_rejects_nonsense(kwargs):
    with pytest.raises(ValueError):
        beta_posterior(**kwargs)


# ===========================================================================
# P(B > A) -- the two implementations must agree
# ===========================================================================


@pytest.mark.parametrize("a_post, b_post", AGREEMENT_CASES)
def test_mc_and_exact_agree_to_three_decimals(a_post, b_post, rng):
    """The headline cross-validation, on 7 cases.

    Tolerance is 0.002 rather than 0.0005 because the MC estimate is a proportion
    from 500,000 draws and carries a standard error of about 0.0007. Demanding
    more than three decimals would be demanding that random sampling stop being
    random.
    """
    exact = prob_b_beats_a_exact(a_post, b_post)
    monte_carlo = prob_b_beats_a_mc(
        tuple(float(x) for x in a_post),
        tuple(float(x) for x in b_post),
        n_samples=500_000,
        rng=rng,
    )
    assert exact == pytest.approx(monte_carlo, abs=0.002)


def test_identical_posteriors_give_exactly_one_half():
    """By symmetry P(B>A) must be 0.5 when the posteriors are identical.

    The exact version should nail this to machine precision. Any drift here means
    the summation is subtly asymmetric.
    """
    assert prob_b_beats_a_exact((141, 2661), (141, 2661)) == pytest.approx(
        0.5, abs=1e-10
    )
    assert prob_b_beats_a_exact((7, 3), (7, 3)) == pytest.approx(0.5, abs=1e-10)


def test_identical_posteriors_give_one_half_by_sampling(rng):
    probability = prob_b_beats_a_mc((141.0, 2661.0), (141.0, 2661.0), 400_000, rng)
    assert probability == pytest.approx(0.5, abs=0.005)


@pytest.mark.parametrize("a_post, b_post", AGREEMENT_CASES)
def test_probabilities_are_complementary(a_post, b_post):
    """P(B>A) + P(A>B) = 1.

    Exactly true for continuous distributions, since P(A == B) = 0. This is the
    conservation law of the whole calculation.
    """
    forward = prob_b_beats_a_exact(a_post, b_post)
    backward = prob_b_beats_a_exact(b_post, a_post)
    assert forward + backward == pytest.approx(1.0, abs=1e-10)


def test_exact_formula_survives_large_parameters():
    """The reason log space is mandatory: this underflows to 0.0 computed directly.

    B(1501, 28501) is far below the smallest representable double, so a naive
    implementation returns 0.0 with no error at all -- the worst kind of failure.
    """
    probability = prob_b_beats_a_exact((1501, 28501), (1601, 28401))
    assert 0.0 < probability < 1.0
    assert probability > 0.95  # B is clearly ahead at this sample size


def test_exact_formula_rejects_non_integer_parameters():
    """Jeffreys priors give half-integer posteriors, which this formula cannot take."""
    with pytest.raises(ValueError, match="integer-valued"):
        prob_b_beats_a_exact((5.5, 15.5), (7.5, 13.5))

    # The error must name the alternative, not just complain.
    with pytest.raises(ValueError, match="prob_b_beats_a_mc"):
        prob_b_beats_a_exact((0.5, 10), (3, 12))


def test_prob_b_beats_a_mc_handles_arrays(rng):
    """Vectorised across comparisons -- what the peeking experiment relies on."""
    a_post = (np.array([141.0, 141.0, 141.0]), np.array([2661.0, 2661.0, 2661.0]))
    b_post = (np.array([141.0, 200.0, 100.0]), np.array([2661.0, 2602.0, 2702.0]))

    probabilities = prob_b_beats_a_mc(a_post, b_post, n_samples=100_000, rng=rng)

    assert probabilities.shape == (3,)
    assert probabilities[0] == pytest.approx(0.5, abs=0.01)  # tie
    assert probabilities[1] > 0.99  # B clearly better
    assert probabilities[2] < 0.01  # B clearly worse


def test_more_data_sharpens_the_probability(rng):
    """The same observed rates, ten times the data, must give more confidence."""
    small = prob_b_beats_a_mc((11.0, 191.0), (16.0, 186.0), 200_000, rng)
    large = prob_b_beats_a_mc((101.0, 1901.0), (151.0, 1851.0), 200_000, rng)
    assert large > small


# ===========================================================================
# Expected loss
# ===========================================================================


def test_expected_loss_is_non_negative(rng):
    for a_post, b_post in AGREEMENT_CASES:
        loss_a, loss_b = expected_loss(
            tuple(float(x) for x in a_post),
            tuple(float(x) for x in b_post),
            n_samples=50_000,
            rng=rng,
        )
        assert loss_a >= 0.0
        assert loss_b >= 0.0


def test_identical_posteriors_give_equal_losses(rng):
    """Symmetry again: with nothing to choose between, both choices cost the same."""
    loss_a, loss_b = expected_loss((141.0, 2661.0), (141.0, 2661.0), 400_000, rng)
    assert loss_a == pytest.approx(loss_b, abs=2e-4)
    assert loss_a > 0.0  # a coin flip is not free -- there IS regret either way


def test_loss_of_choosing_the_clearly_better_arm_is_near_zero(rng):
    """When B is obviously better, shipping B has almost nothing to regret."""
    a_post = (141.0, 2661.0)  # ~5.0%
    b_post = (400.0, 2402.0)  # ~14.3%, overwhelmingly better

    loss_a, loss_b = expected_loss(a_post, b_post, n_samples=200_000, rng=rng)

    assert loss_b < 1e-6, "shipping the clearly better arm should cost ~nothing"
    assert loss_a > 0.05, "staying on the worse arm should cost a lot"


def test_losses_are_ordered_by_which_arm_is_ahead(rng):
    """Whichever arm is ahead must be the cheaper choice."""
    loss_a, loss_b = expected_loss((141.0, 2661.0), (200.0, 2602.0), 200_000, rng)
    assert loss_b < loss_a  # B is ahead, so choosing B is the safer bet


def test_expected_loss_shrinks_as_evidence_accumulates(rng):
    """More data on the same rates means less residual regret either way."""
    losses = []
    for scale in (1, 4, 16):
        a_post = (1 + 140.0 * scale, 1 + 2660.0 * scale)
        b_post = (1 + 168.0 * scale, 1 + 2632.0 * scale)
        _, loss_b = expected_loss(a_post, b_post, n_samples=200_000, rng=rng)
        losses.append(loss_b)
    assert losses == sorted(losses, reverse=True)


def test_expected_loss_handles_arrays(rng):
    a_post = (np.array([141.0, 141.0]), np.array([2661.0, 2661.0]))
    b_post = (np.array([141.0, 400.0]), np.array([2661.0, 2402.0]))

    loss_a, loss_b = expected_loss(a_post, b_post, n_samples=50_000, rng=rng)

    assert loss_a.shape == (2,)
    assert loss_b[1] < loss_b[0]  # the clear winner is the safer ship


# ===========================================================================
# decide
# ===========================================================================


def test_decide_ships_a_clear_winner(rng):
    ship_b, keep_a, loss_b = decide((141.0, 2661.0), (400.0, 2402.0), rng=rng)
    assert bool(ship_b)
    assert not bool(keep_a)
    assert float(loss_b) < 0.0005


def test_decide_refuses_to_call_a_tie(rng):
    """A dead heat justifies neither decision -- both flags stay False."""
    ship_b, keep_a, _ = decide((141.0, 2661.0), (141.0, 2661.0), rng=rng)
    assert not bool(ship_b)
    assert not bool(keep_a)


def test_decide_threshold_controls_strictness(rng):
    """A looser tolerance ships sooner. This is the dial the business turns."""
    a_post, b_post = (141.0, 2661.0), (165.0, 2637.0)

    strict, _, _ = decide(a_post, b_post, threshold=1e-6, rng=rng)
    loose, _, _ = decide(a_post, b_post, threshold=0.01, rng=rng)

    assert not bool(strict)
    assert bool(loose)


def test_decide_rejects_non_positive_threshold(rng):
    with pytest.raises(ValueError):
        decide((141.0, 2661.0), (141.0, 2661.0), threshold=0.0, rng=rng)


# ===========================================================================
# credible_interval
# ===========================================================================


def test_credible_interval_brackets_the_posterior_mean():
    lower, upper = credible_interval(141.0, 2661.0)
    mean = 141.0 / (141.0 + 2661.0)
    assert float(lower) < mean < float(upper)


def test_credible_interval_width_shrinks_as_sqrt_n():
    """Quadrupling the data must roughly halve the interval.

    This is the 1/sqrt(n) law that governs every sample size decision in the
    project -- and the reason halving the MDE quadruples the required traffic.
    """
    widths = []
    for scale in (1, 4, 16, 64):
        conversions = int(0.05 * 2800 * scale)
        visitors = 2800 * scale
        lower, upper = credible_interval(*beta_posterior(conversions, visitors))
        widths.append(float(upper - lower))

    for narrower, wider in zip(widths[1:], widths[:-1]):
        assert wider / narrower == pytest.approx(2.0, rel=0.05)


def test_credible_interval_level_controls_width():
    narrow = credible_interval(141.0, 2661.0, level=0.50)
    wide = credible_interval(141.0, 2661.0, level=0.99)
    assert float(wide[1] - wide[0]) > float(narrow[1] - narrow[0])


def test_credible_interval_coverage_is_at_least_nominal():
    """Does a 95% credible interval contain the truth 95% of the time?

    This is a frequentist question asked of a Bayesian object, and it is not
    guaranteed by construction -- a credible interval is only obliged to contain
    95% of the POSTERIOR, which says nothing a priori about long-run coverage.

    That the two coincide here (uniform prior, reasonable n) is exactly what
    licenses the claim in `credible_interval`'s docstring that credible and
    confidence intervals nearly agree in the common case -- and therefore why
    misinterpreting a confidence interval usually goes unpunished.

    Tolerance: 1,000 replications give a standard error of ~0.7pp on a 95% rate,
    so the assertion allows 93.5% rather than demanding a bare 95%.
    """
    rng = np.random.default_rng(4242)
    n_sims = 1_000
    true_rate = 0.05
    n_visitors = 2_000

    conversions = rng.binomial(n_visitors, true_rate, size=n_sims)
    lower, upper = credible_interval(*beta_posterior(conversions, n_visitors))

    coverage = float(((lower <= true_rate) & (true_rate <= upper)).mean())

    assert coverage >= 0.935, f"coverage {coverage:.3f} is well below nominal 95%"
    assert coverage <= 0.99, f"coverage {coverage:.3f} is suspiciously conservative"


def test_credible_interval_rejects_bad_input():
    with pytest.raises(ValueError):
        credible_interval(141.0, 2661.0, level=0.0)
    with pytest.raises(ValueError):
        credible_interval(141.0, 2661.0, level=1.0)
    with pytest.raises(ValueError):
        credible_interval(0.0, 2661.0)


# ===========================================================================
# prior_sensitivity
# ===========================================================================


def test_strong_wrong_prior_shifts_posterior_mean_upward(rng):
    """A prior centred at 10% must drag a 5% observation upward, not downward."""
    conversions, visitors = 140, 2800

    uniform_alpha, uniform_beta = beta_posterior(conversions, visitors, 1.0, 1.0)
    wrong_alpha, wrong_beta = beta_posterior(conversions, visitors, 50.0, 450.0)

    uniform_mean = float(uniform_alpha / (uniform_alpha + uniform_beta))
    wrong_mean = float(wrong_alpha / (wrong_alpha + wrong_beta))

    assert wrong_mean > uniform_mean, "a prior centred at 10% must pull upward"
    assert 0.05 < wrong_mean < 0.10, "but it must not overshoot its own centre"


def test_strong_low_prior_shifts_posterior_mean_downward():
    """The mirror image, so the test is not passing on a one-sided accident."""
    conversions, visitors = 140, 2800

    baseline_alpha, baseline_beta = beta_posterior(conversions, visitors)
    low_alpha, low_beta = beta_posterior(conversions, visitors, 5.0, 495.0)  # 1%

    baseline_mean = float(baseline_alpha / (baseline_alpha + baseline_beta))
    low_mean = float(low_alpha / (low_alpha + low_beta))

    assert low_mean < baseline_mean


def test_prior_sensitivity_returns_one_row_per_prior(rng):
    priors = [
        ("uniform", 1.0, 1.0),
        ("jeffreys", 0.5, 0.5),
        ("weak", 5.0, 95.0),
        ("strong", 50.0, 950.0),
        ("wrong", 50.0, 450.0),
    ]
    results = prior_sensitivity(134, 2800, 150, 2800, priors, 50_000, rng)

    assert len(results) == len(priors)
    for row, (name, prior_alpha, prior_beta) in zip(results, priors):
        assert row["name"] == name
        assert row["prior_strength"] == prior_alpha + prior_beta
        assert 0.0 <= row["prob_b_beats_a"] <= 1.0
        assert row["loss_if_choose_a"] >= 0.0
        assert row["loss_if_choose_b"] >= 0.0
        assert row["ci_a"][0] < row["posterior_mean_a"] < row["ci_a"][1]


def test_conclusion_is_robust_to_reasonable_priors(rng):
    """The finding from exp05, asserted: at n=2,800 the data dominates.

    Every prior weighing 1,000 imagined observations or fewer must leave P(B>A)
    within a few points of the uniform-prior answer. If this ever fails, the
    "data dominates" claim in the README has stopped being true.
    """
    priors = [
        ("uniform", 1.0, 1.0),
        ("jeffreys", 0.5, 0.5),
        ("weak", 5.0, 95.0),
        ("strong", 50.0, 950.0),
        ("wrong", 50.0, 450.0),
    ]
    results = prior_sensitivity(134, 2800, 150, 2800, priors, 200_000, rng)
    probabilities = [row["prob_b_beats_a"] for row in results]

    assert max(probabilities) - min(probabilities) < 0.06


def test_symmetric_prior_cannot_reverse_the_conclusion(rng):
    """Even an absurdly strong prior only dilutes toward 0.5 -- it never flips.

    A prior applied identically to both arms carries no information about which
    arm is better, so it can wash the evidence out but cannot invert it. This is
    the structural claim exp05 makes, and it is worth pinning down because it is
    the strongest available answer to "you just picked a convenient prior".
    """
    conversions_a, conversions_b, visitors = 134, 150, 2800

    previous = 1.0
    for strength in (2, 1_000, 10_000, 100_000, 1_000_000):
        prior_alpha = 0.10 * strength  # deliberately wrong centre, 10%
        prior_beta = 0.90 * strength
        probability = prob_b_beats_a_mc(
            beta_posterior(conversions_a, visitors, prior_alpha, prior_beta),
            beta_posterior(conversions_b, visitors, prior_alpha, prior_beta),
            n_samples=100_000,
            rng=rng,
        )
        assert probability > 0.5, "a symmetric prior must never reverse the ordering"
        assert probability <= previous + 0.01, "stronger priors must dilute, not sharpen"
        previous = float(probability)
