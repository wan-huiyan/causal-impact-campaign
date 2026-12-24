# Interpretation and claim framing (Step 6)

**Read this when:** validation is done and you are deciding what you may claim, and how to say it.

Every `p` threshold here means the two-sided `min(1, 2 * ci.p_value)` for `tfcausalimpact`.

## Step 6: Interpret Honestly

### The pre-period length question

More data is NOT always better. Longer pre-periods can hurt if:
- The website/tracking changed (structural break)
- The sessions→revenue relationship shifted (non-stationarity)
- COVID/post-COVID regime changes apply
- The client can't provide accurate campaign flags further back

The binding constraint is often **campaign calendar completeness** — the client may not have
reliable records of which promotions ran 2+ years ago. Flags like `winter_sale_flag` are only
useful if accurate.

**But too SHORT is worse than too long.** Trimming the pre-period to exclude holiday variance can
leave so little data that BSTS with 6 covariates overfits it: a model p near zero, while a pre-period
placebo test finds "effects" at dates where nothing happened. A longer pre-period is worth trying;
run the placebo test again to see whether it helped.

**Minimum pre-period guidelines for BSTS:**
- ≥ 100 days with 6+ covariates (the regression component needs data to estimate coefficients)
- ≥ 60 days with 2-3 covariates
- ≥ 3× nseasons as absolute floor (Kalman filter diffuse initialization) [Durbin & Koopman, 2012]
- If trimming to exclude holiday variance, verify the remaining pre-period is sufficient
- Always run the pre-period placebo test to verify calibration

Note: Brodersen et al. [2015] state no minimum pre-period; the CausalImpact R package enforces
only a floor of 3 time points. The ITS literature recommends a minimum of 8 observations for
segmented OLS [Penfold & Zhang, 2013], but BSTS with its Bayesian priors has different (and
generally lower) minimum data requirements. Lopez Bernal et al. [2017] argue there are "no
fixed limits" and recommend case-by-case power simulation. Our thresholds above are practitioner
guidelines supported by the effective-sample-size argument; nothing in this repo tests them.

### Framing for clients

**When significant (p < 0.10):**
> "The campaign generated an estimated $X in incremental revenue (95% CI: $Y to $Z),
> with a Z% probability this effect is genuine."

**When not significant but consistent:**
> "Our best estimate is that the campaign generated approximately $X in incremental revenue
> (+Y%). This finding is consistent across all model specifications and two independent
> analytical methods. The probability the effect is genuinely positive is approximately Z%.
> Due to the short campaign duration (N days), the statistical confidence interval is wide —
> we recommend running future campaigns for at least 2 weeks to enable more precise measurement."

**Never claim** statistical significance when you don't have it. Credibility with clients
comes from honesty, not from overselling.

### When the interval crosses zero (inconclusive ≠ null)

A credible/confidence interval that crosses zero but sits mostly positive is a **legitimate
finding**, not a failure: "probably positive, not yet conclusive." Report it as such.

- **Do NOT claim "no effect" from a zero-crossing interval.** Absence of significance is not
  evidence of absence [Altman & Bland 1995]. To assert the effect is *negligible* you need an
  **equivalence test (TOST)** against a smallest effect of interest, with adequate power
  [Lakens 2017] — a non-significant interval alone cannot support "it didn't work."
- **Lead with estimation, not the threshold** [Cumming 2014]: point estimate + interval +
  probability-of-direction ("~X% probability the lift > 0"), plus the spec grid's sign-consistency
  and median across specs.

**Cross-checks that strengthen an inconclusive-but-positive read (run alongside BSTS):**
- **ITS / segmented regression** — model a level change (β₂) and a slope change (β₃); the slope
  term directly captures a gradual adoption ramp [Lopez Bernal 2017; Wagner 2002]. Agreement with
  BSTS on sign + rough magnitude = convergent evidence. Caveat: ITS **extrapolates the pre-trend
  forward** (its own linearity assumption), so it is a cross-check, not a strictly-better
  replacement.
- **T₀ sensitivity** — re-run varying the *real* launch date ±2 weeks and report **all** dates;
  if the conclusion flips, the data can't answer it; if it holds, that's real robustness. This is
  **distinct** from the fake-T₀ pre-period placebo (a calibration check) [Abadie 2021].
- **Granularity discipline** — do not switch daily→weekly *after* seeing a daily result cross
  zero; that's fishing (a garden-of-forking-paths move — see "Diagnose, don't demote"). Weekly
  aggregation legitimately reduces autocorrelation but costs sample size (e.g. 84 days → 12 points)
  and day-of-week structure — pre-commit the granularity for a stated reason, or include weekly as
  one *pre-declared* spec inside the SCA grid. ("Diagnose, don't demote" is in
  [methodology_communication.md](methodology_communication.md#diagnose-dont-demote).)

### Recommendations to always include

1. **Longer campaigns** dramatically improve detectability (2+ weeks ideal)
2. **Geo holdouts** provide cleaner control groups for future measurement
3. **Coordinate campaign calendars** to avoid overlapping interventions
4. **Double down on the lever identified** — if the promo lifted CR, test other conversion barrier removers

## The Meta-Lesson: Subtract Before You Add

When a causal impact model doesn't achieve significance, most analysts' instinct is to add
more covariates. Try **removing** things first. The right-hand column is what each step is meant to
do, not a measured result:

| Action | Type | What it is for |
|---|---|---|
| Exclude high-variance periods from pre-period | Subtraction | Narrower intervals |
| Remove covariates you know the campaign moved (not every one that changed) | Subtraction | Less biased effect estimate |
| Remove covariates redundant with built-in model components | Subtraction | Cleaner model, less noise |
| Add better covariates (multi-modal holiday intensity) | Addition | Somewhat narrower intervals |
| Add exogenous signals (weather) | Addition | Slightly narrower intervals |

**Critical caveat: specification search.** If you test N specifications and report the one with
the lowest p-value, the result is exploratory, not confirmatory. A best spec far below the rest
of the sensitivity specs is an outlier, not the answer. Frame it as: "The primary specification
produces p=[primary]. An optimised specification achieves p=[best], but this should be treated as
exploratory." See the Claim Framing Guide below.

**Practical workflow:** When p > 0.10, try these in order:
1. Shorten the pre-period (exclude high-variance events)
2. Run the combined covariate audit. Leave out any covariate you know the campaign moved, however little it changed.
   For each other one that changed by 10% or more, ask why: keep it if it moved for another reason, report both
   estimates if nobody knows. Never drop one because the p-value improves
3. Check for redundancy with built-in model components (e.g., nseasons)
4. THEN add better covariates (intensity curves, weather, interactions)

**But:** Document every experiment. If the "best" spec is the only one that achieves significance,
it is exploratory. Lead with the Bayesian posterior probability across ALL specs, not the
cherry-picked p-value.

## Claim Framing Guide (from adversarial review)

A multi-agent review panel (Statistical Rigor Reviewer, Feasibility Analyst, Code Quality
Auditor, Devil's Advocate + Supreme Judge) identified this as the most critical lesson:

**The client doesn't need p < 0.05. They need to know whether to run the promo again.**

### What to lead with (in all deliverables)

```
"The promo generated a positive incremental revenue estimate across all [N]
specifications. The primary specification gives a [X]% probability that the
effect is positive. The promo moved conversion, not traffic."
```

**Masking is a data decision that can go badly wrong.** Dropping high-variance windows (e.g.
Nov-Jan for retail) can narrow intervals. An earlier version of this guide called it a
breakthrough, but the gains it quoted were computed on data where masked days had been turned
into zero sales, so they are removed. Use `scripts/prepare_model_data.py`, confirm that masked
days are missing (not 0) in the model input, then measure the gain on your own data.

**Masked specs can look too sure.** A masked pre-period keeps only the calm months, so the model
can produce low p-values for real and random intervention dates alike.

**Always cross-check masking against the empirical-null backtest RANK and the spec grid**
(and, optionally, a date-shuffled test on 50+ random dates). A divergence — low BSTS p but high
date-shuffled p — is a flag to *diagnose*. Check the prepared data first, then run the two cheap
diagnostics (training-length-matched permutation + mask-off rolling placebo — see "Diagnose, don't
demote" in [methodology_communication.md](methodology_communication.md#diagnose-dont-demote)) and report the spread of all three numbers.

**Where does the probability come from?** Use 1-p from your recommended spec.
If you have masked and unmasked variants, quote both: "[X]% with masking, [Y]% without."
Never let the headline probability come from an overconfident short pre-period (p≈0).

### What NOT to lead with

```
"The promo generated $X, statistically significant at p < 0.05."
(Unless this was the pre-registered primary specification)
```

### Scorecard framing

When showing validation scorecards across deliverables:
- **All deliverables must show the same primary p-value.** If the deck says "Pass" and the
  report says "Fail" for the same test, the client loses trust immediately.
- Show the primary (first-specified or pre-registered) p-value as the main result.
- If an optimised spec achieves a better p-value, show it separately labeled "Exploratory."
- The convergence of all specs on a positive direction IS the strongest evidence — foreground it.

### The specification search trap

| What you did | How to frame it |
|---|---|
| Pre-registered one spec, it was significant | Lead with it. This is confirmatory. |
| Tested N specs, all significant | Lead with the range. This is robust. |
| Tested N specs, best one is significant | **Lead with the range. Best spec is exploratory.** |
| Tested N specs, none significant | Lead with Bayesian posterior and direction consistency. |

### Synthetic data in charts

Never use `Math.random()` for client-facing charts without a clear "illustrative" label.
Always export `ci.inferences` during the analysis step and embed real model predictions.
A client who reloads the page and sees different numbers will question everything.
