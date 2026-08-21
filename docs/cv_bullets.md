# CV bullets

Every number below is computed by the code in this repository. Sources are noted
after each bullet; the notes are for you, not for the CV.

---

**Experimentation Framework — Bayesian & Sequential A/B Testing**
*(Python, NumPy, SciPy, statsmodels, matplotlib)*

- Built a simulation framework with known ground truth to measure how often A/B testing decision rules are wrong; validated calibration at **4.80% empirical false-positive rate** against a 5% nominal level across 10K trials, with a 193-test suite cross-validated against statsmodels.

- Quantified the sequential-peeking problem: **21.53% false-positive rate under 14 interim looks vs 4.80% at a fixed horizon**, with **79.70% of early "wins" no longer significant** by the planned endpoint; implemented a simulation-calibrated Pocock boundary restoring nominal error control at **α\* = 0.008807** (4.89% out-of-sample).

- Implemented Beta-Binomial posterior inference with an expected-loss decision rule, and demonstrated that Bayesian stopping rules inflate error comparably under repeated looks (**9.05% → 37.80%**) — establishing that the fix is the boundary, not the philosophy.

---

## Length check

Rendered at ~95 characters per line (typical for a one-page CV at 10–11pt):

| Bullet | Characters | Est. lines | Status |
|---|---|---|---|
| 1 | 277 | ~2.9 | **over two lines** |
| 2 | 320 | ~3.4 | **over two lines** |
| 3 | 256 | ~2.7 | **over two lines** |

All three exceed two lines at typical one-page CV width. Shortened variants
below hold to two lines (~190 characters) while keeping the headline numbers.

### Two-line versions

- Built a ground-truth simulation framework to measure how often A/B decision rules are wrong; validated at **4.80% false-positive rate** vs 5% nominal across 10K trials (193 tests, cross-validated vs statsmodels).

- Quantified sequential peeking: **21.53% false-positive rate at 14 interim looks vs 4.80% at a fixed horizon**, with **79.70% of early wins evaporating** by the endpoint; built a calibrated Pocock boundary (**α\* = 0.0088**) restoring nominal control.

- Implemented Beta-Binomial inference with an expected-loss decision rule, showing Bayesian stopping rules inflate error comparably (**9.05% → 37.80%**) — the fix is the boundary, not the philosophy.

| Bullet | Characters | Est. lines |
|---|---|---|
| 1 | 208 | ~2.2 |
| 2 | 237 | ~2.5 |
| 3 | 193 | ~2.0 |

Bullet 3 fits two lines at 95 chars; bullets 1 and 2 are marginally over. At
~110 chars/line (common at 10pt in a single-column layout) all three fit. If space is
genuinely tight, drop the parenthetical from bullet 1 and "with 79.70% of early
wins evaporating by the endpoint" from bullet 2 — those are the least load-bearing
clauses, and the peeking number carries the bullet on its own.

## Source of each number

| Number | Where it comes from |
|---|---|
| 4.80% FPR, 10K trials | `exp01_validate_fpr.py`, also reproduced as k=1 in `exp02` |
| 193 tests | `pytest` (177 in `tests/` + 16 executing doctests in `src/`) |
| 21.53% at 14 looks | `exp02_peeking.py`, section 1 |
| 79.70% recanting | `exp02_peeking.py`, section 3 |
| α\* = 0.008807, 4.89% out-of-sample | `exp02_peeking.py`, section 4b |
| 9.05% → 37.80% | `exp04_bayesian_peeking.py` (2,000-sim subsample) |
