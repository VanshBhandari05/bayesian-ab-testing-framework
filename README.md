# How Often Is Your A/B Test Wrong?

**Checking an A/B test daily for two weeks instead of once at a planned endpoint raises the false positive rate from 4.80% to 21.53% — and 79.70% of the "wins" found that way have already evaporated by the date the experiment was supposed to end.** This repository measures that on 10,000 simulated experiments where the truth is known by construction, then implements the fix: a stopping boundary calibrated by simulation (α\* = 0.008807) that restores nominal error control while still allowing a look every single day.

![Summary of findings](figures/fig00_summary.png)

## The problem

An A/B test asks whether the gap between two versions is real or noise. The standard tool is a p-value with a 0.05 threshold, and that threshold makes a specific promise: *if there is genuinely no difference, you will be fooled 5% of the time.*

That promise holds for **one test at a sample size fixed in advance**. Almost nobody does that. Teams launch an experiment, watch the dashboard every morning, and ship the moment it goes green.

That habit changes the experiment. Checking fourteen times and stopping at whichever look looks best is not one test — it is fourteen chances for noise to wander across the line, and it only has to happen once. Early on, when samples are small, the estimated difference swings hardest, so early looks are where noise crosses most often. Stopping freezes that swing and calls it a result. The 5% promise stops describing anything real, and nothing in the output warns you.

## Why simulation

This project uses **synthetic data with a known ground truth**. That is a design decision, not a limitation.

Real data cannot tell you how often a method is wrong, because you never learn the truth: a test says "significant", you ship, and the counterfactual is gone. There is no error rate to compute without an answer key.

Simulation supplies one. When the true rates are dictated up front, every disagreement between a method and reality is a countable error rather than a matter of opinion. Running 10,000 A/A tests — both arms *identical*, so every "winner" is provably false — is the only way to grade a decision rule instead of arguing about it.

## Method

- **`src/simulate.py`** — vectorised binomial simulator. One `rng.binomial` call fills an entire `(n_sims, n_days)` grid; 10,000 experiments × 14 days takes milliseconds.
- **`src/frequentist.py`** — two-proportion z-test, Wald intervals, sample-size and power analysis, written from scratch and cross-validated against `statsmodels` in the tests. Nothing in `src/` calls a library to do the actual statistics.
- **`src/sequential.py`** — interim-look p-values on cumulative data, a first-crossing stopping rule accepting per-look boundaries, Bonferroni, and a Pocock-style constant boundary calibrated via `scipy.optimize.brentq`.
- **`src/bayesian.py`** — Beta-Binomial posteriors, P(B>A) two independent ways (closed form in log space, and Monte Carlo), expected-loss decision rules, credible intervals, prior sensitivity.

**193 tests pass**, including doctests that execute in the suite — so no worked example in any docstring can silently drift out of date.

## Findings

### The pipeline is calibrated before anything is built on it

![p-value uniformity](figures/fig01_pvalue_uniformity.png)

10,000 A/A tests give a **4.80% false positive rate** against a nominal 5%, inside the Monte Carlo window [4.57%, 5.43%]. It holds at other levels too: 0.95% at α=0.01, 9.82% at α=0.10. Without this check, every number below would be measuring a bug.

### Peeking inflates the error rate roughly fourfold

![Peeking inflation](figures/fig02_peeking_inflation.png)

| Looks | Schedule (days) | False positive rate |
|---|---|---|
| 1 | 14 | **4.80%** |
| 2 | 7, 14 | 8.25% |
| 3 | 5, 9, 14 | 10.60% |
| 5 | 3, 6, 9, 12, 14 | 13.46% |
| 7 | 2, 4, 6, 8, 10, 12, 14 | 16.52% |
| 14 | every day | **21.53%** |

Fourteen looks take the false positive rate to **21.53%** — 4.3× nominal. The curve tracks the Armitage et al. (1969) reference values closely.

Crucially, **every individual look is correctly calibrated**: marginal error rates range 4.57%–5.24%, and day 1 — the obvious suspect at only ~10 expected conversions per arm — comes in at **4.70%**, well inside the Monte Carlo window. The inflation is genuine multiplicity, not one broken test dragging up the average. That distinction is the difference between a finding and a bug.

### Four out of five early "wins" were never real

![Recanting trajectories](figures/fig03_recanting.png)

Of the A/A simulations that crossed p < 0.05 at an interim look and stopped early, **79.70% were no longer significant by day 14.** Each grey line is one experiment's estimated lift; the truth is zero everywhere. They swing wildly, cross the boundary, and drift back.

The asymmetry is what makes this expensive: a team that stops early on a win ships it and never finds out. The experiment that would have corrected them is the one they cancelled.

### The fix: a boundary priced for the number of looks

| Rule | Per-look threshold | A/A error rate |
|---|---|---|
| Naive daily | 0.05 | 21.53% |
| Bonferroni | α/14 = 0.003571 | 2.19% |
| **Calibrated Pocock** | **α\* = 0.008807** | **4.89%** (out-of-sample) |

Bonferroni works but over-corrects to less than half its error budget, because the union bound assumes independent tests while consecutive looks share nearly all their data. Calibrating by simulation measures the real correlation structure and recovers the unspent power. Calibration uses seed 999 and evaluation seed 42 — fitting and grading on the same draws would overfit the boundary to that noise.

### Peeking buys real speed; the boundary keeps most of it

![Speed versus error](figures/fig04_speed_vs_error.png)

Peeking is a rational response to a real cost, so the comparison prices both sides. At a 60-day horizon with a genuine 0.5pp lift:

| Policy | Power | A/A error | Mean days to decision |
|---|---|---|---|
| Fixed horizon, one look at day 60 | 41.49% | 4.88% | 60.0 |
| Naive daily peeking | 65.83% | **32.73%** | 20.3 |
| Calibrated Pocock, daily | 27.48% | 4.87% | 30.0 |

Naive peeking looks more powerful, but that is the same trigger-happiness producing its 32.73% error rate — not better at finding effects, just quicker to claim it found one. The calibrated boundary halves time-to-decision while holding error at nominal, and pays in power: a constant boundary spends α evenly, so the final analysis is tested at 0.0052 instead of 0.05. That specific weakness is what O'Brien–Fleming spending functions exist to fix.

### Bayesian methods do not fix peeking

![Bayesian peeking](figures/fig06_bayesian_peeking.png)

| Rule | One look | Daily peeking | Inflation |
|---|---|---|---|
| Frequentist, p < 0.05 | 4.65% | 20.95% | 4.5× |
| Bayesian, P(B>A) > 0.95 or < 0.05 | 9.05% | 37.80% | 4.2× |
| Bayesian, expected loss < 0.0005 | 32.10% | 65.90% | 2.1× |

All three rise together. Two caveats on reading the table: the P(B>A) rule fires above 0.95 *or* below 0.05, making it a 10%-level rule, so its 9.05% single-look rate is correct behaviour. And a 0.05pp loss threshold is loose at n=2,800 — it works out to roughly |z| > 0.98, and P(|Z| > 0.98) = 32.5%, essentially the 32.10% observed.

**The counterargument, stated fairly:** a Bayesian would object that "error rate under repeated sampling" is a frequentist criterion, and that by the likelihood principle the stopping rule never enters the likelihood and so cannot affect the posterior. That is technically correct. It does not rescue the practice, because a business shipping on P(B>A) > 0.95 after daily looks will be wrong 38% of the time on features that do nothing — and that frequency decides whether the roadmap is built on real effects, whether or not you are a frequentist. Bayesian methods change what the number *means*, not how often a threshold policy misfires. The fix is the boundary, not the philosophy.

### The prior matters far less than people fear

![Prior sensitivity](figures/fig05_prior_sensitivity.png)

Across uniform Beta(1,1), Jeffreys Beta(0.5,0.5), weak Beta(5,95), strong Beta(50,950), and a deliberately **wrong** Beta(50,450) centred at 10%, P(B>A) spans only 0.7991–0.8363. At n=2,800 per arm the data dominates.

The wrong prior shifts the posterior means (4.8%/5.4% → 5.6%/6.1%) but barely moves P(B>A), because a prior applied symmetrically to both arms carries no information about *which* arm is better. Pushed to 1,000,000 imagined observations, P(B>A) decays toward 0.50 but never crosses it. A symmetric prior can dilute evidence; it cannot invert it.

## When to use what

| Situation | Use | Because |
|---|---|---|
| Standard feature test, traffic available | Fixed horizon, pre-registered *n* | Cleanest inference, no correction needed |
| Need to monitor for harm | Sequential test with a calibrated boundary | Early stopping without error inflation |
| Business wants "probability B wins" | Bayesian posterior + expected loss | Directly interpretable, weighs magnitude as well as probability |
| Many variants, optimisation not inference | Bandit (not implemented — later phase) | Minimises regret; gives biased effect estimates |

## Design notes

**Pooled vs unpooled variance — deliberate.** `two_proportion_ztest` pools the arms into a single rate for its standard error; `required_sample_size`, `analytical_power`, and `diff_confidence_interval` do not. A *test* operates under the null, a world where both arms share one true rate, so the noise is computed under that assumption. An *interval* or a *power calculation* estimates an actual non-zero difference, in a world where the arms genuinely differ — pooling there would assume away the thing being measured.

**The p-value discreteness artifact.** A full-range KS test of the A/A p-values against Uniform(0,1) rejects (p ≈ 8e-7). This is expected and benign: conversion counts are integers, so p-values are discrete, and ~2.7% of A/A runs produce an exact tie (`conv_A == conv_B`) giving p = 1.0. That single atom accounts for the entire KS statistic. Over the decision-relevant region (p ≤ 0.5) the fit is uniform to within Monte Carlo error (KS p = 0.805), and the discreteness makes the test mildly *conservative* — the safe direction.

**Boundaries are indexed by the number of looks.** The α\* calibrated for 14 looks yields 8.06% error when applied to 60 daily looks. `exp03` measures this deliberately, because transplanting a boundary across schedules fails invisibly.

## Limitations

- **Synthetic data only.** No bots, assignment bugs, cross-device users, novelty effects, or sample ratio mismatch — several of which break the independence assumption the model rests on.
- **Binary conversion metric only.** No revenue or continuous metrics, which have heavier tails and need far more data, or a different test.
- **Fixed daily traffic.** No weekday/weekend seasonality, spikes, or ramp-up. Seasonality interacts badly with early stopping.
- **One metric, two variants.** No correction across metrics or across more than two arms — a second, largely independent multiplicity problem.
- **No O'Brien–Fleming spending functions**, which are the industry standard and would fix the power loss documented above. No CUPED, no bandits. All deferred.
- **The p-value discreteness artifact**, above.
- **Calibrated boundaries are simulation-specific.** α\* depends on the look schedule, traffic pattern, and baseline rate. It is not a constant to copy elsewhere.

## Reproduce it

```bash
git clone <repo-url>
cd ab-testing-framework

python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

pytest                                          # 193 tests incl. doctests, ~3s
```

Then, from the repository root:

```bash
python experiments/exp01_validate_fpr.py        # A/A calibration          ~4s
python experiments/exp02_peeking.py             # peeking + corrections    ~4s
python experiments/exp03_peeking_power.py       # speed vs error at 60d    ~3s
python experiments/exp04_bayesian_peeking.py    # Bayesian peeking        ~15s
python experiments/exp05_prior_sensitivity.py   # posteriors + priors      ~3s
python experiments/make_summary_figure.py       # builds fig00             ~2s
```

Every script is seeded and writes figures into `figures/`. Timings are from a clean run on Python 3.11.9.

## Layout

```
src/simulate.py                        binomial simulator, vectorised
src/frequentist.py                     z-test, CIs, sample size, power
src/sequential.py                      interim looks, stopping rules, boundaries
src/bayesian.py                        posteriors, P(B>A), expected loss
experiments/exp01_validate_fpr.py      A/A calibration + diagnostics
experiments/exp02_peeking.py           the peeking experiment + both corrections
experiments/exp03_peeking_power.py     speed/error trade-off at a 60-day horizon
experiments/exp04_bayesian_peeking.py  does Bayesian fix peeking? (no)
experiments/exp05_prior_sensitivity.py posteriors, credible intervals, priors
experiments/make_summary_figure.py     builds fig00_summary.png
tests/                                 193 tests, cross-validated vs statsmodels
docs/interview_notes.md                the statistics, explained in plain English
figures/                               generated plots
```
