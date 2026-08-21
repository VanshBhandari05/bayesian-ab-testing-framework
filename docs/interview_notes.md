# Interview notes

Not for a recruiter. This is the night-before file: the eight things I should be
able to say cleanly, in my own words, with the numbers this project actually
produced.

Rule for all of it: **say the plain-English version first, then the technical
one.** Leading with the formula signals memorisation. Leading with the meaning
and then producing the formula on request signals understanding.

---

## 1. What a p-value is — and the trap

**The definition.** A p-value is the probability of seeing a result at least as
extreme as the one I observed, *assuming the null hypothesis is true*. In my
project: if two variants genuinely convert at the same rate, how often would pure
luck produce a gap this big or bigger?

**The trap — the reversed conditional.** A p-value is

> P(data this extreme **|** no real effect)

and people read it as

> P(no real effect **|** data this extreme)

Those are different quantities, and swapping the two sides of a conditional is
the single most common error in applied statistics. p = 0.03 does **not** mean
"3% chance there's no effect" and 1 − p is **not** "97% chance B wins".

**Why it can't mean that.** The p-value is computed by *assuming* the null is
true. It cannot then turn around and tell you how likely that assumption was —
it never had the information. Getting P(hypothesis | data) requires a prior and
Bayes' rule, which is exactly what `src/bayesian.py` does.

**The analogy I'd use.** P(speaks English | is British) is very high.
P(is British | speaks English) is very low. Same two facts, reversed
conditional, wildly different answer.

**One more thing worth saying.** p < 0.05 is a convention, not a discovery. When
nothing is going on, 5% of experiments clear that bar by definition — my A/A run
measured 4.80% against a nominal 5%. That is not a flaw being worked around;
that *is* alpha.

---

## 2. Confidence interval vs credible interval

| | Confidence (frequentist) | Credible (Bayesian) |
|---|---|---|
| Statement about | the **procedure** | the **parameter** |
| Reading | "95% of intervals built this way contain the truth" | "given this data, 95% probability the truth is in here" |
| Needs a prior | no | yes |

**Frequentist view:** the true rate is a fixed unknown number. It is not random,
so no probability statement attaches to it. Once I have my interval, the truth is
either inside or outside. The 95% is a track record of the *method* across
hypothetical repetitions, not a property of this interval.

**Bayesian view:** the parameter is treated as uncertain and given a
distribution, so a direct probability statement is licensed — which is what
everyone wants and what people wrongly read off a confidence interval.

**The punchline I want to land.** In my own output these came out at

- 95% credible:   [−0.582pp, +1.726pp]
- 95% confidence: [−0.578pp, +1.721pp]

Nearly identical. **That coincidence is precisely why the misinterpretation
survives** — with a uniform prior and a decent sample size the numbers agree, so
people who read the wrong meaning off the right number are almost never punished
for it. It stops being true with small samples, informative priors, or anything
more complex than a proportion.

---

## 3. Why peeking inflates the error rate

**The intuition.** One test at 5% is one chance to be fooled. Fourteen looks with
the freedom to stop at any of them is fourteen chances, and I only need noise to
cross the line **once** — because stopping is irreversible, later data never gets
to talk me out of it.

**My numbers:** 4.80% at one look → **21.53%** at fourteen daily looks. Same
data, same z-test, same alpha. The only change is how many times someone was
allowed to look and stop.

**The diagnostic that makes this credible.** Someone will ask whether one of the
looks is just broken — day 1 has only ~10 expected conversions per arm, right
where the normal approximation strains. So I measured each look *in isolation*:
they range 4.57%–5.24%, and day 1 is **4.70%**. Every individual test is
correctly calibrated, and the policy built from them still errs four times as
often. That proves it's multiplicity, not a broken test.

**Why it isn't as bad as naive multiple-comparison maths predicts.** 14
*independent* tests would give 1 − 0.95¹⁴ ≈ 51%. I got 21.53%, because interim
looks are heavily **correlated** — the day-14 test shares 13/14 of its data with
day 13. They're mostly re-reading the same noise. This is also exactly why
Bonferroni over-corrects: the union bound assumes independence.

**The visceral version — recanting.** Of the runs that stopped early on a "win",
**79.70% were no longer significant by day 14.** They were never findings; they
were noise caught mid-wander and frozen by the decision to stop. And the failure
is self-concealing: a team that stops early ships it and never learns otherwise,
because the experiment that would have corrected them is the one they cancelled.

---

## 4. Why Bayesian doesn't fix peeking — and the counterargument

**What I measured**, on the same A/A data:

| Rule | One look | Daily | Inflation |
|---|---|---|---|
| Frequentist p < 0.05 | 4.65% | 20.95% | 4.5× |
| P(B>A) > 0.95 or < 0.05 | 9.05% | 37.80% | 4.2× |
| Expected loss < 0.0005 | 32.10% | 65.90% | 2.1× |

All three inflate. Repeatedly examining accumulating noise doesn't care which
philosophy produced the number being examined.

**Two honesty notes I should volunteer before I'm asked.** The P(B>A) rule fires
above 0.95 *or* below 0.05 — that's two one-sided 5% tests, a **10%-level rule**,
so its 9.05% single-look rate is correct behaviour, not a defect. And the
expected-loss threshold of 0.05pp is loose at n=2,800: it works out to roughly
|z| > 0.98, and P(|Z| > 0.98) = 32.5%, essentially the 32.10% I observed.
Volunteering these shows I know what I measured.

**The counterargument, which is genuinely correct.** A Bayesian would say error
rate under repeated sampling is a *frequentist* criterion, and that by the
**likelihood principle** the stopping rule never enters the likelihood, so it
cannot affect the posterior. That's right. P(B>A) = 0.96 on day 3 of a peeked
experiment is a valid posterior statement, and nothing I measured contradicts it.

**Why it doesn't rescue the practice.** A business that ships on P(B>A) > 0.95
after daily looks will be wrong 38% of the time on features that do nothing. That
frequency determines whether next year's roadmap is built on real effects — and
it remains a frequency whether or not I'm a frequentist. **Bayesian methods
change what the number means; they don't change how often a threshold-based
policy misfires.** The fix is the boundary, not the philosophy.

Being able to argue both sides of this is the strongest single thing in the
project. If I can only say one, say the last sentence.

---

## 5. Expected loss vs P(B>A) as a decision rule

**Expected loss** = E[max(p_A − p_B, 0)] for shipping B: in the possible worlds
where A is actually better, how much conversion rate do I give up? Averaged over
how likely each world is. Units are conversion-rate points.

**Why it beats a probability threshold.** P(B>A) tells me the probability I'm
wrong. It says nothing about *how* wrong. Those come apart constantly:

- B wins with probability 0.90; in the 10% where it loses, it loses by 0.02pp.
  Expected loss ≈ 0.00002. **Ship it** — the downside is nothing.
- B wins with probability 0.96; in the 4% where it loses, it loses by 3pp.
  Expected loss ≈ 0.0012. **Wait** — that tail is expensive.

A 95% threshold ships the second and blocks the first, which is backwards.
Expected loss folds probability and magnitude into one number, in units the
business actually reasons about.

**The threshold means something concrete.** 0.0005 = 0.05 percentage points =
"I accept being wrong by at most 0.05pp on average." That's a business
tolerance, and it can be set from economics: if switching costs a week of
engineering, demand a bigger edge than if it's a config flag.

**Worth noting:** this needs no null hypothesis, no significance, no
pre-registered sample size. In my single-experiment run, P(B>A) = 83.5% (a
probability rule says "not yet") while expected loss of shipping B was 0.051pp —
right at the edge of the 0.05pp tolerance. Two rules, different answers, and the
loss-based one is denominated in the thing that matters.

---

## 6. Sizing a test, and why halving the MDE quadruples n

**The formula:**

```
n = (z_α/2 + z_β)² · (p₁(1−p₁) + p₂(1−p₂)) / (p₂ − p₁)²
```

Read it as: *(how confident do I need to be)² × (how noisy is the metric) ÷ (how
big is the effect I care about)²*.

**The punchline is the denominator.** Effect size is **squared**. Halving the MDE
divides the denominator by 4, so n goes up ~4×. This is the single fact that
explains why real experiments run for weeks: teams want to detect small effects,
and small effects are quadratically expensive.

**How I'd actually run the conversation.** Sample size isn't a statistics
question, it's a negotiation between four things: baseline rate, MDE, alpha, and
power. Three are usually fixed by convention or business need, so the real
question is "what's the smallest effect worth detecting?" — and that's a product
question, not a statistical one. My `detectable_mde()` inverts the formula for
exactly this: given the traffic I actually have, what's the smallest effect I
could see? That's usually the more honest framing.

**Note on variance, since an interviewer may probe it.** My sample-size and power
functions use **unpooled** variance while the z-test uses **pooled**. That's
deliberate: a test operates under the null where both arms share a rate, so it
pools; a power or interval calculation is about a world where they genuinely
differ, so it doesn't. It's documented in the README's Design notes.

---

## 7. Why 2,800 users gave only 13.9% power

**Setup:** 5.0% baseline, 0.5pp absolute lift (so 5.5%), 2,800 users per arm.
Measured power **13.87%**; theory predicts 13.37%.

**Why it's so low.** The effect is tiny relative to the noise. The standard error
of the difference at that sample size is about 0.58pp, and I'm trying to detect
0.5pp — the effect is smaller than one standard error. For 80% power I'd need
**31,231 users per arm**, which is 11.2× the traffic, or 157 days at 200
users/variant/day.

**Why this is the most important number in the project.** An experiment with 14%
power that returns "not significant" has learned **nothing**. It would have
missed a real effect six times out of seven. But it gets reported as "no
difference" and the feature gets killed.

**Under-powering is more common and more expensive than false positives**, and it
is much less discussed. Everyone worries about p-hacking; far fewer people check
whether their test could have detected the effect in the first place.

**The trap to avoid:** absolute vs relative lift. 5.0% → 5.5% is **0.5
percentage points absolute** but a **10% relative** improvement. Confusing them
changes n by orders of magnitude — a 0.5% *relative* lift is 5.0% → 5.025%,
twenty times smaller, needing ~400× the sample. My API names the parameter
`lift_pp` specifically to make this impossible to get wrong silently.

---

## 8. What I'd build next, and why

**CUPED first** (Controlled-experiment Using Pre-Existing Data). Use each user's
*pre-experiment* behaviour as a covariate and regress it out of the outcome. It
doesn't change the expected effect — it removes variance that has nothing to do
with the treatment.

**Why it's the highest-ROI addition:** typically **30–50% variance reduction**,
and since n scales with variance, that's the same as getting 30–50% more traffic
for free. Compare that to everything else on the list: it's the only change that
makes underpowered experiments — the actual problem, per §7 — meaningfully less
underpowered. Nothing else on the roadmap moves that needle.

**Then, in order:**

2. **O'Brien–Fleming spending functions.** My Pocock boundary spends alpha evenly
   across looks, so the final analysis is tested at 0.0052 instead of 0.05 and
   power drops from 41% to 27%. O'BF spends almost nothing early and nearly the
   whole budget at the end, keeping the final test close to unadjusted while
   still letting a genuinely huge effect stop early. It's the industry standard
   and it fixes a weakness I measured and documented.
3. **Multi-armed bandits**, with the honest caveat: they minimise *regret*, not
   estimation error, and give biased effect estimates. Right for optimisation,
   wrong for inference — and knowing which problem you have is the point.
4. **Continuous / revenue metrics.** Heavy tails break the normal approximation
   that everything here rests on; this would need bootstrapping or a trimmed
   estimator.

**If asked "what's wrong with your project?"** — it's all synthetic. No bots, no
assignment bugs, no cross-device users, no seasonality. That's a deliberate
trade: synthetic data is the only way to get a ground truth to grade against, and
without a ground truth none of these error rates could be computed at all. But it
does mean I've validated the *statistics*, not a production pipeline.

---

## Numbers to have cold

| Quantity | Value |
|---|---|
| A/A false positive rate, one look | **4.80%** (nominal 5%) |
| False positive rate, 14 daily looks | **21.53%** (4.3× nominal) |
| Early "wins" no longer significant by day 14 | **79.70%** |
| Bonferroni α/14 error rate | 2.19% (over-corrected) |
| Calibrated Pocock α\* | **0.008807** → 4.89% out-of-sample |
| Power at 2,800/arm, 0.5pp lift | **13.87%** (theory 13.37%) |
| Sample size for 80% power | **31,231/arm** (11.2× the traffic) |
| Bayesian P(B>A) rule, one look → daily | 9.05% → **37.80%** |
| Day-1 marginal error rate (the diagnostic) | 4.70% — not anomalous |
| Tests in the suite | 193, incl. executing doctests |
