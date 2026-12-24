# Methodology communication

**Read this when:** you are writing a methodology section, explaining a p-value or a test, or two tests disagree.

## Methodology Communication — Explaining Your Tests Honestly

Methodology write-ups for causal-impact analyses routinely make the same handful of mistakes:
they mis-state what the BSTS p-value actually is, they skip identification assumptions entirely,
they treat "passes placebo" and "passes permutation" as two rungs of the same ladder, and they
respond to a failing test by spec-shopping. This section is the antidote. It's what you should
say — and what you should avoid saying — when you write a methodology section, a client deck,
or an internal teaching note.

### The `tfcausalimpact` p-value is NOT what you think

The single most common error in methodology write-ups is describing the BSTS p-value as:

```
p = (1/N) × #{posterior samples where effect ≤ 0}         ← WRONG
```

That formula is wrong in three independent ways. The actual formula in `tfcausalimpact`
(source: `causalimpact/inferences.py`, function `compute_p_value`) is:

```python
sim_sum = tf.reduce_sum(simulated_ys, axis=1)         # post-period sum per sim
signal  = min(
    np.sum(sim_sum > post_data_sum),                   # upper-tail count
    np.sum(sim_sum < post_data_sum),                   # lower-tail count
)
return signal / (len(simulated_ys) + 1)
```

In math:

```
p = min( #{sim_sum_i > obs_sum},  #{sim_sum_i < obs_sum} )  /  (N + 1)
```

Three things matter:

1. **It is the smaller tail, not doubled.** `min(upper_tail, lower_tail)` picks whichever side of
   the simulations the data fell on and reports that side only. Under a correct model with no
   effect, `p < 0.05` therefore happens about 10% of the time, not 5%. For a two-sided reading,
   double it.
2. **It can be exactly 0.** The denominator is `N + 1` but the numerator has no `+1`, so when no
   simulation passes the observed sum the result is `0 / (N + 1)`. Report that as
   `p < 1/(N + 1)`, not as zero. (The `(count + 1) / (N + 1)` correction [Phipson & Smyth, 2010]
   is the one `compute_permutation_pvalue` uses; the library does not.)
3. **The compared quantity is the post-period sum, not the "effect"**. It counts simulated
   counterfactual post-period sums against the actual observed post-period sum, not samples
   of a derived "effect ≤ 0" quantity.

**Read it as a model-based predictive p-value**: how unusual is the observed post-period sum among
the sums the fitted model simulates? The post-period data are not used to fit the model. How well
calibrated the number is depends on the model, so check it with the pre-period placebo test.

**When to prefer HMC over VI**: `tfcausalimpact` supports both variational inference (VI, fast)
and Hamiltonian Monte Carlo (HMC, slower but better-calibrated). VI is known to
**underestimate posterior variance** [Blei, Kucukelbir & McAuliffe, 2017], which makes CIs too
narrow and posterior predictive p-values smaller than they should be. When the headline number
matters, prefer HMC. When iterating on spec exploration, VI is fine — just don't cite a VI
p-value in a client deck without an HMC re-run.

**The simpler Bayesian alternative** — the quantity most write-ups *wish* they were describing
— is the posterior probability of direction:

```
p_d = max( Pr(effect > 0 | y),  Pr(effect < 0 | y) )
```

Because `ci.p_value` is already the smaller tail share, `p_d` is about `1 - ci.p_value`.
[Makowski et al., 2019] formalise it as a Bayesian index of effect existence. Report it as
*"Probability that the effect is positive: 87%"* (check the sign of the effect first) rather than
forcing a p-value word onto a Bayesian quantity.

### Identification assumptions: state them, or you're not doing causal inference

Any methodology write-up that does not enumerate its identification assumptions is not a
causal-inference document — it's a prediction document with a misleading label. The minimum set
for a BSTS causal-impact analysis:

1. **Sharp intervention.** The treatment effect is zero outside `[real_start, real_end]` and
   present on every day inside it. No anticipation, no carryover.
2. **No interference (SUTVA in time).** The pre-period contains no residual effects from
   earlier campaigns. Any mask you apply is assumed to cover all such past effects.
3. **Covariate exogeneity.** Your covariates are not themselves caused by the treatment, or by
   anything that also causes the outcome. This is the "bad controls" problem in the
   Angrist-Pischke sense — conditioning on a post-treatment variable biases the effect estimate.
4. **Pre-period regime stationarity.** The data-generating process for the earliest pre-period
   is exchangeable with the data-generating process for the latest pre-period. Any permutation
   or rolling test assumes this; seasonality + trend in real retail data often break it.
5. **Mask non-informativeness.** If you mask high-variance periods (Nov-Dec, Black Friday), you
   assume the mask removes dates at random with respect to the residual structure. **The zero-fill bug is a concrete violation of
   this** — masked dates silently
   re-injected as 0 revenue, teach BSTS a spurious "winter ↔ 0" relationship. See "The
   Data-Prep Zero-Injection Trap" section above for the case study. If you're doing anything
   more sophisticated than "drop the rows", verify the mask actually reached the model input
   ([date_mask_trap.md](date_mask_trap.md)).
6. **Randomization-test exchangeability.** Any permutation / date-shuffled placebo test
   additionally requires that fake training windows are exchangeable with the real training
   window. In a rolling-origin sweep this is usually violated — training window length is a
   confounder — and the test becomes conservative rather than calibrated. More on this below.

**Rule:** a methodology section that doesn't list these in one place (or an explicit subset) is
a methodology section you shouldn't ship.

### Three tests, three different questions — not three rungs of a ladder

The four commonly-used validation checks in BSTS causal-impact work answer different questions
under different validity assumptions. They are not interchangeable. A write-up that frames them
as "primary test X + fallback tests Y, Z" is smuggling an implicit judgment about which test
"really counts". Don't do that.

| Test | Asks | Validity hinges on |
|---|---|---|
| **Model p-value** (posterior predictive) | Under the model's own posterior predictive distribution, is the observed post-period sum unusual? | Model + prior correctness; NOT a frequentist Type-I rate |
| **Rolling placebo** (in-time, recent) | Would this model have falsely detected an effect on a recent no-treatment window near the real date? | Recent pre-period being a representative replicate of post-period (no anticipation, no recent regime shift) |
| **Date-shuffled randomization** (Monte-Carlo in-time placebo) | Across random fake treatment dates drawn from the full pre-period, how unusual is the observed effect magnitude? | Exchangeability of the response across time *and* training-window length not confounding the null — both typically violated for retail time series |
| **Specification grid** (partial SCA) | Across many defensible modelling specifications on the same real data, do we agree on sign and magnitude? | Defensible specs were enumerated *before* seeing the result; see [Simonsohn, Simmons & Nelson, 2020] |

Three things to keep straight when teaching these to a stakeholder:

- **Model p-value is Bayesian.** Don't write it as `Pr(effect ≤ 0 | model, data)` — that's
  neither what the code computes nor what you want. Use the formula above or just call it
  "posterior probability of direction".
- **"Rolling placebo" is not the same as "rolling-origin cross-validation"**. [Hyndman &
  Athanasopoulos, 2021] treats rolling-origin CV as the standard for *forecast accuracy
  evaluation*, not for placebo significance. Calling your placebo test a "backtest" borrows a
  name from forecasting that doesn't carry the same inferential guarantees.
- **"Permutation test" is a misnomer** for what most BSTS pipelines do. The canonical
  permutation test [Fisher, 1935; Imbens & Rubin, 2015, ch.5] exchanges treatment-vs-control
  *labels across units* assuming exchangeability under the sharp null. A date-shuffled test on
  a single time series exchanges *fake treatment dates across time within one unit* — closer
  in spirit to the in-time placebo of [Abadie, Diamond & Hainmueller, 2010] / [Eggers, Tuñón
  & Dafoe, 2024]. Rename it "date-shuffled randomization test" in client-facing write-ups.
- **Specification grid ≠ specification curve analysis**. A full [Simonsohn, Simmons & Nelson,
  2020] SCA is a three-step procedure: enumerate specs, display the curve, compute a
  bootstrap-based **joint inference test** across the curve. Most projects (this one included)
  implement steps 1 and 2 + per-spec permutation tests on the top specs — which is closer to a
  [Steegen, Tuerlinckx, Gelman & Vanpaemel, 2016] multiverse-of-modelling than a canonical
  spec curve. Don't claim "Simonsohn-validated" unless you've run the joint test.

### Diagnose, don't demote

When model-p passes but a placebo test fails, the dominant reaction in practitioner workflows
is to spec-shop: run the SCA grid, find the spec that passes all the tests, promote it to the
headline, "demote" the original canonical. **This is the failure mode [Simonsohn, Simmons &
Nelson, 2020] and [Gelman & Loken, 2013] (the "garden of forking paths") were explicitly
designed to surface.** Post-hoc selection on a test statistic is mild p-hacking whether you
mean it that way or not.

The honest response is:

1. **Diagnose the failure** before reacting. Two cheap follow-ups, each ~50 fake-window fits
   (cheap on Cloud Run using the existing placebo handler — do NOT write a new handler):

   - **Training-length-matched permutation** — for a failing date-shuffled test, re-run with
     fake training windows constrained to match the real fit's training length (e.g.
     `fake_start - pre_start ≥ 600 days`). Training-window length is a first-order confounder
     for single-unit time-series randomization: short-window placebos are noisier and inflate
     the null distribution. If the p improves substantially after matching, training length
     was driving the original FAIL and the canonical was *partly* a low-power artefact. If p
     barely moves, the model really does produce large effects on no-treatment dates and you
     have a level-shift problem, not a "permutation-fragile" hand-wave. In practice the
     post-match p usually lands somewhere in between — partial artefact, partial residual.
   - **Mask-off rolling placebo** — for a passing rolling backtest with a masked pre-period
     (`mask_nov_jan`, `mask_bf_jan`, `post_xmas_trimmed`), re-run the same placebo grid with
     the mask turned off. If `rank` stays identical (±0.02), the theoretical mask-interaction
     bias that reviewers worry about is empirically zero in your data. If it moves a lot, the
     mask is carrying load in the placebo distribution and your rolling-backtest story has a
     hidden dependency — surface it.

   **Neither diagnostic tries to rescue a failing test.** They tell you *why* the test failed
   (or *whether* it would have failed without a suspected confound), which is a different
   question from "does the effect survive?". Answer that with the spec grid.
2. **Decompose placebo failure into bias and variance.** Bin placebos by training-window
   length (e.g. <1 yr, 1–1.5 yr, 1.5–2 yr) and report mean and SD of fake effects per bin.
   - High bias, low variance → real model over-confidence (the failure is genuine)
   - Low bias, high variance → estimator variance; the test has no power (the failure is a
     low-power artefact, not over-confidence)
   - High bias, high variance → regime non-stationarity; the pre-period is not exchangeable
   - Low bias, low variance → the model is fine; the failure is MC noise in the p-value
3. **For low-power studies, prefer Type-S / Type-M error over Type-I.** [Gelman & Carlin,
   2014] argue convincingly that for single-unit, short-window interventions, the relevant
   errors are wrong sign (Type-S) and wrong magnitude (Type-M), not false positive. A
   "statistically significant" effect in a low-power regime is likely to have both problems.
4. **Report the multi-method ensemble as a range, not a point.** If RDiT says +4%, BSTS
   HMC says +7%, and Prophet says +9%, your headline is "+4% to +9% with a median
   around +7%" — not "+7% per BSTS". The dispersion is itself information.
5. **Be explicit about which spec is doing the heavy lifting.** If the headline depends on
   selecting the lowest-p spec from a large grid, call that out. "Best spec in a
   pre-registered grid" is defensible; "best spec we could find" is not.

### Worked example: Diagnose, don't demote on a real canonical spec

The protocol above is abstract; here is its shape on one canonical spec with a masked, two-year
pre-period and a four-week intervention window.

**The four tests disagreed:**

| Test | Result | What it says |
|---|---|---|
| Model posterior predictive p | very small | "Very strong" (subject to the calibration caveats above) |
| Rolling-placebo backtest | high rank | Pass |
| Date-shuffled randomization (full range) | large p | Fail |
| Specification grid | every valid spec positive | Robust across alternatives |

Three tests pass, one fails. The temptation is to either spec-shop to a spec that passes all
four, or demote the date-shuffled test as "low power" without evidence. Both are shortcuts.
Instead, run the two cheap diagnostics:

**Diagnostic 1 — Training-length-matched permutation.** Re-run the date-shuffled test with fake
fit lengths constrained to match the real training window. Here the p-value fell but still did not
pass: training length explained part of the failure, not all of it.

**Diagnostic 2 — Mask-off rolling placebo.** Re-run the rolling backtest with `mask_mode=None`
to test whether a masked pre-period biases the rolling-placebo distribution in a favourable
direction. Here the rank did not move, so that concern did not apply to this data.

**Bias-vs-variance decomposition of the date-shuffled placebos.** Binned by training-window
length, the spread of fake effects shrank as training length grew, while the mean stayed near zero.
That is *low bias, high variance*, not a level shift.

**The resolution:** lead the client-facing story with the **spec grid robustness**. The rolling
placebo is supporting evidence. The date-shuffled test is an honest limitation that the matched
diagnostic partly explains but does not remove. All three appear in the methodology footnote.

**The anti-pattern would have been:** (a) spec-shop to a spec that passes date-shuffled, or
(b) drop the date-shuffled test from the methodology because "it's known to be low power". Both
hide information the client should see.

### Run the cheap diagnostic before you rewrite the story

When a reviewer raises a theoretical concern about a methodology choice ("the mask introduces
bias", "the training length is confounding the null"), do not rewrite the client-facing framing
around it yet. First run the cheapest diagnostic that would directly test the claim.

1. **Pick the single strongest claim** the reviewer raised. Don't run a sweep.
2. **Change exactly one factor** between the diagnostic and the real test.
3. **Reuse your existing placebo runner** with a different list of windows (regular intervals,
   rolling origins, training-length-matched shuffles, mask off) rather than writing a new one.
4. **Put the diagnostic number and the real number in one row of the same table**, so the reader can
   judge whether the concern matters at the effect size you care about.

Either the diagnostic confirms the concern and the framing has to change, or it does not and you can
show the reviewer the number.

### Common implementation gotchas for the placebo rank

The abstract protocols above assume you're computing the placebo rank correctly. Two
implementation gotchas that commonly cause incorrect numbers even when the methodology is sound:

**1. Signed vs absolute comparison.** The canonical placebo rank is:

```python
rank = sum(1 for p in placebos if p < real_effect) / (len(placebos) + 1)  # signed
```

Some pipelines accidentally compute:

```python
rank = sum(1 for p in placebos if abs(p) < abs(real_effect)) / (len(placebos) + 1)  # WRONG
```

The signed version counts placebos that are below the real effect in the natural ordering. The
absolute version counts placebos that are smaller *in magnitude* than the real effect — which
is a different quantity and can disagree materially when the post-fix placebo distribution is
near-zero symmetric (median close to zero, roughly balanced positive/negative tails). The two
conventions can move the rank by ~0.05–0.10. Pick **signed** and use it everywhere —
particularly when reporting the median:

- **Signed median**: `np.median(placebos)` — what `compute_placebo_rank` uses
- **Absolute median**: `np.median(np.abs(placebos))` — a *different* summary of the same
  distribution, which can be several times larger

If you accidentally show one number in the rank computation and the other in the accompanying
median annotation, expert readers will spot the inconsistency and lose trust in the whole
methodology section. Match conventions across every number in the deliverable.

**2. Degenerate log-target specs on short masked pre-periods.** If your SCA grid mixes
`target=revenue` and `target=log1p(revenue)` variants, expect log-target specs on short masked
pre-periods (e.g. `mask_nov_jan` with a 2-year pre-period) to occasionally collapse: the
counterfactual fit becomes nearly identity on the masked training data, and the effect
estimate lands near zero. These are not "winners with tight CIs" — they're
degenerate specifications where the model couldn't find anything to fit.

**Filter before downstream placebo/backtest runs:**

```python
# In submission code, before writing the spec list to GCS
valid_specs = [s for s in specs if abs(s["effect"]) >= min_abs_eff]
```

Set `min_abs_eff` far below any effect that would matter on your revenue scale. Apply at the
submission boundary so the original SCA run remains complete for diagnostic purposes; document
the filtered-out specs with a one-line "degenerate log-target on masked pre-period" in the
methodology footnote rather than silently dropping them.

### When single tests disagree, lead with spec curve robustness

When the four tests give genuinely conflicting signals — model-p tight, rolling placebo PASS,
date-shuffled randomization FAIL, spec grid robust — **do not** promote any single test to
"primary" and the rest to "fallback". Single tests share single-spec failure modes: the
canonical model-p depends on the model being calibrated, the rolling
placebo inherits recent-pre-period assumptions, the date-shuffled test inherits exchangeability
and training-length assumptions.

**The spec grid doesn't share these failure modes**. A well-designed grid varies covariate
sets, mask modes, target transforms, training lengths, and model families independently. If the
effect survives 200+ alternative specifications with consistent sign and bounded magnitude
range, that's a harder argument to dismiss than any single p-value — it's robust to each
individual failure mode by construction.

**Framing for the client-facing document:**

> "The +$X effect is primarily supported by its robustness across [N] alternative
> specifications (the spec grid): [direction consistency], with the top [10] per mode
> clustering at [range] and model p < [cutoff]. It is further supported by a rolling-placebo
> backtest (rank [rank], empirical p [p]) on the canonical spec. Under a date-shuffled
> randomization test with training-window length matched to the real fit, the p-value is
> [diagnostic p] — which is a known edge case for 2-year pre-periods on volatile retail
> revenue (see methodology footnote)."

This framing:

1. Makes the spec grid the primary validation signal
2. Keeps the other tests as supporting evidence, not competing narratives
3. Discloses the one failing test with empirical context (the diagnostic number)
4. Doesn't hide anything or promote any single spec

**Caveat**: this framing only works when the spec grid is **large enough** (≥100 specs),
**methodologically diverse** (multiple covariate sets, multiple mask modes, multiple model
families), and **computed on clean data** (post-fix). Don't use it to paper over a genuinely
weak effect — a grid that mostly disagrees directionally or has enormous magnitude spread is
itself evidence against the effect, not for it.

### Language that won't survive contact with a client stats reviewer

Client-facing deliverables should avoid terms that suggest more precision than the methods
can deliver. Quick swap list:

| Don't say | Do say |
|---|---|
| "Model p-value of 0.005" | "Posterior probability of a positive effect: 99.5%" — or explicitly "Bayesian posterior predictive p-value" |
| "The effect is statistically significant (p < 0.05)" | "The posterior concentrates 99.5% of its mass on a positive effect" — or if you really want a p-value word, "one-sided Bayesian tail probability of 0.005" |
| "Passes permutation" | "Passes date-shuffled randomization at the 0.10 threshold" (+ state whether training length was matched) |
| "Spec curve analysis validates the effect" | "Specification grid robustness sweep (not a full Simonsohn 2020 SCA — joint inference not yet implemented)" |
| "48 of 50 placebos below the real" | "Rolling placebo empirical p-value ≈ 0.04" (give both; clients understand p-values) |
| "The canonical spec is permutation-fragile" | "The canonical spec fails the date-shuffled randomization test; the multi-method ensemble is the stronger summary" |
| "Lead with the best spec" | "We report a multi-method ensemble because a single point estimate understates uncertainty" |
| "Median placebo effect: [median of \|placebo\|]" | "Median placebo effect (signed): [value]. Do not mix it with the median of \|placebo\|, a different quantity." |
| "Spec curve analysis validates the effect" | "[N]-spec robustness grid: [n] valid specs, [k] with a positive effect" (give the counts, not just the word "validates") |
| "The placebo test was low-powered so we dropped it" | "The placebo test was low-powered and the training-length-matched diagnostic shows [quantitative result]; we keep it in the methodology with empirical context rather than drop it" |

### When in doubt: the multi-method ensemble is the honest summary

The strongest defence against every failure mode in this section is the combination of two
robustness checks:

1. **The spec grid** (this is primary when it's available; see "When single tests disagree"
   above): robustness across 100+ defensible specifications that vary covariate sets, mask
   modes, target transforms, training lengths, and model families.
2. **The multi-method cross-check** — RDiT + BSTS (VI + HMC) + Prophet + (optionally) CausalPy,
   on at least two pre-period variants, plus a per-method placebo calibration check.

When both agree (spec grid robust AND methods converge directionally with bounded magnitude
spread), the conclusion is as robust as BSTS methodology currently allows. When the spec grid
is robust but the methods disagree, report the disagreement *as the dispersion* — "+4% to +9%
with a median around +7%" — rather than picking a favourite. When the spec grid itself
disagrees directionally, that's evidence against the effect, not for it.

The current skill's Step 4 already mandates dual-method analysis; extend this to **at least
one design-based method** (RDiT) when the model-based methods (BSTS, Prophet, CausalPy)
agree too tightly for comfort. Design-based methods fail differently from model-based methods,
and that's exactly what you want as a cross-check. And whenever possible, pair the multi-method
ensemble with a pre-registered spec grid — the two failure modes are largely orthogonal, and
their combination is harder to dismiss than either on its own.
