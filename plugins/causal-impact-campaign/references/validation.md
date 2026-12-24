# Validation (Step 5)

**Read this when:** a model has been fitted and before you quote any effect or p-value from it.

## Step 5: Validate

### Rolling backtests

Slide a fake intervention window across the pre-period. At each position, fit the model on
everything before and predict the window. Compare predictions to actuals:

```python
HORIZON = promo_days  # same length as real intervention
STEP = 7              # slide by 1 week each time
MAX_WINDOWS = 12      # cap to keep runtime manageable
MIN_TRAIN = 56        # minimum pre-period for each backtest
```

Measure:
- **WAPE** (Weighted Absolute Percentage Error): sum(|actual - predicted|) / sum(|actual|)
- **95% Coverage**: fraction of actuals within the 95% credible interval
- **Placebo effect**: the estimated "effect" where none exists

### Placebo test (rolling backtest)

Compare the real intervention effect to the distribution of placebo effects from rolling backtests:

```python
placebo_rank = (placebo_effects < real_effect).mean()  # if effect is positive
```

If the real effect ranks above the 90th percentile of placebos, it's genuinely unusual.
If it sits in the middle (50-70th percentile), the model can't distinguish it from noise.

### Pre-period placebo test (MODEL CALIBRATION — CRITICAL)

**This is the single most diagnostic validation for BSTS.** This is an "in-time placebo test"
— the time series analogue of the in-space placebo tests established for synthetic control
methods [Abadie et al., 2010; Abadie et al., 2015]. Place fake treatment windows at regular
intervals through the pre-period where NO intervention occurred:

```python
# Place 4-day fake windows every 14 days through the pre-period
# Run the same BSTS spec at each window
# Count: what fraction detect two-sided p < 0.05?  For tfcausalimpact: min(1, 2 * ci.p_value) < 0.05
FPR = n_significant_placebos / n_total_windows
# Well-calibrated model: FPR ≈ 5% [Eggers et al., 2024]
# Miscalibrated: FPR >> 5% (model detects "effects" where none exist)
```

The 5% FPR threshold is the universal calibration standard: if tests use p < 0.05 as the
significance criterion, a well-calibrated null distribution should produce significant results
in exactly 5% of null runs [Eggers et al., 2024]. Permutation-based validation is endorsed
as a standard robustness requirement for observational causal inference [Athey & Imbens, 2017;
Linden, 2018].

**The failure this catches:** a spec can print `p=0.000` and still find "effects" at many dates where
nothing happened, typically on a short pre-period with many covariates. (A printed 0 means no
simulation passed the observed sum: report `p < 1/(N + 1)`.)

- **Do not assume another sampler or model class will be better calibrated.** Run the same placebo
  test on every method you intend to quote, on your own series, after the data checks. This repo has
  no measured false-positive rates to offer for HMC, Prophet or RDiT: rates printed here before could
  not be re-run and have been removed.
- When the naive false-positive rate is high for every method, do **not** abandon the result — shift
  the *headline* to the miscalibration-immune reads: the rolling-backtest **empirical-null RANK**, the
  **specification grid** (sign + magnitude across pre-registered specs), **direction consistency**,
  and **prob_positive**. Effect-size ranking is unaffected by the interval miscalibration that
  drives the false-positive rate [Abadie 2010; Young 2019]. A date-shuffled randomization test is an
  *optional* secondary cross-check, not a gate — on autocorrelated/masked series it often tests the
  wrong question (see ["Three tests, three different questions"](methodology_communication.md#three-tests-three-different-questions--not-three-rungs-of-a-ladder)
  and ["Diagnose, don't demote"](methodology_communication.md#diagnose-dont-demote)).

Published simulation evidence agrees on the short pre-period. Gils et al. [2022]
found that BSTS FDR inflates to ~10% with only 6 pre-period observations and recovers to
~5% (nominal) with ≥12 observations. The mechanism: short pre-periods with many covariates
produce an effective "events per variable" (EPV) ratio below the ~10 EPV threshold established
for regression models [Peduzzi et al., 1996; Babyak, 2004]. For state-space models specifically,
each state component (trend, seasonal, regression coefficients) consumes degrees of freedom
from the pre-period [Durbin & Koopman, 2012], so the effective parameter count includes s-1
seasonal states plus trend states plus covariate coefficients. With nseasons=14 and 6
covariates, the effective parameter count is ~21 against a 51-day pre-period — EPV ≈ 2.4.
Additionally, positive autocorrelation in daily data reduces the effective sample size:
N_eff = N / (1 + 2Σρ_t), which can reduce 51 nominal days to ~13 effective observations
at ρ ≈ 0.6 [Afyouni et al., 2019].

No universal minimum pre-period exists in the BSTS literature — Brodersen et al. [2015]
state no threshold, and the CausalImpact R package enforces only a floor of 3 time points.
Lopez Bernal et al. [2017] argue against universal minimums, recommending case-by-case power
simulation. Our ≥100-day guideline for 6+ covariates is a conservative practitioner threshold
supported by the Gils et al. simulation evidence and the EPV literature, but should always be
verified with a placebo test on the specific dataset.

> **For `tfcausalimpact`, every `p` threshold here means the two-sided `min(1, 2 * ci.p_value)`.**
> The library value is one tail only (see [Methodology communication](methodology_communication.md#the-tfcausalimpact-p-value-is-not-what-you-think)).
>
> **If FPR > 10%, the spec is miscalibrated. Do NOT use its p-values for significance claims.**
> Report the calibrated specs' results instead, even if their p-values are higher.

### Scorecard

| Check | Threshold | What It Means |
|---|---|---|
| Median backtest WAPE | ≤ 15% | Model predictions are accurate |
| Mean 95% coverage | ≥ 80% | Uncertainty bands are well-calibrated |
| Placebo rank | ≥ 90th %ile | Real effect is unusual vs noise |
| **Pre-period FPR** | **≤ 10%** | **Model p-values are calibrated (not inflated)** |
| All specs same direction | ≥ (N-1)/N | Result is robust to covariate choice |
| Primary two-sided p (BSTS) | ≤ 0.10 | Effect is statistically significant (model-based) |
| Date-shuffled p-value (optional) | ≤ 0.10 | Secondary cross-check; conservative on autocorrelated data — prefer the RANK + spec grid |

> **The empirical-null backtest RANK and the pre-period placebo FPR are both REQUIRED;
> a date-shuffled randomization test is an optional secondary cross-check.**
> - Backtest RANK (real effect vs an empirical null of rolling-window placebos): the
>   miscalibration-immune headline statistic — effect-size ranking is unaffected by systematic
>   interval under-coverage [Abadie 2010; Young 2019]. Lead with this (and the spec grid) when FPR
>   is high.
> - Pre-period placebo FPR: checks whether the model's NAIVE per-window p-values are calibrated.
>   Uses model p-values by design — that's what it's measuring. A high FPR ⇒ distrust a single
>   naive interval, NOT ⇒ the result is unreliable.
> - Do not trust a naive p-value until its placebo test has passed, and do not expect a switch of
>   model class to fix a failure: test the new one too. Read the RANK + spec grid.
> - Date-shuffled randomization shares the effect-size-ranking immunity in principle, but on
>   autocorrelated/masked series it can answer the wrong question (it can fail an effect that
>   the rolling-window rank passes). Prefer the
>   rolling-window RANK, which preserves temporal structure. See "Three tests, three different
>   questions" and "Diagnose, don't demote" in [methodology_communication.md](methodology_communication.md).

Passing all checks = strong result. Passing 4+ with consistent direction = defensible.
Failing the FPR check means the model's NAIVE p-values are inflated — stop quoting per-window
significance and lead with the calibrated reads (backtest RANK, spec grid, prob_positive). It does
NOT by itself invalidate a result whose RANK passes; **diagnose, don't demote** (see
[Methodology communication](methodology_communication.md#diagnose-dont-demote)) rather than spec-shopping for a passing spec.

### Watch for problematic backtest windows

Christmas/BF windows often show extreme WAPE (0% or 40%+) and massive placebo effects.
These inflate the placebo distribution, making the real effect look less unusual. Note this
in the findings — it's a feature of high-variance retail data, not a model failure.
