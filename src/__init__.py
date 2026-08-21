"""Bayesian A/B Testing Framework.

Phase 1: `simulate`    -- synthetic experiment data with a known ground truth.
Phase 2: `frequentist` -- from-scratch classical tests, intervals and power.
Phase 3: `sequential`  -- interim looks, stopping rules and error-spending boundaries.
Phase 4: `bayesian`    -- Beta-Binomial posteriors, P(B>A) and expected loss.
"""

__all__ = ["simulate", "frequentist", "sequential", "bayesian"]
