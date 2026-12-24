---
name: causal-impact-campaign
version: "2.6.4"
date: 2026-12-24
description: |
  Catches data-preparation mistakes that fake a campaign effect (masked days turned into zeros,
  covariates the campaign moved, wrong windows, stale or partial days), then measures the causal
  impact of a marketing campaign, promo, or intervention on a business metric (revenue, conversions,
  transactions) with Bayesian structural time series. Use whenever the user mentions "causal impact",
  "campaign uplift", "promo effect", "incrementality", "did the campaign work", "revenue lift from
  campaign", "measure uplift", "what was the true effect",
  "counterfactual analysis", "quasi-experiment", or wants to attribute a metric change to a specific
  intervention using time series data. Also trigger when working with GA4/BigQuery data and asked
  to measure the effect of a price change, delivery promo, ad campaign, or any time-bounded
  business action. Trigger on questions like "did the promotion actually increase revenue?",
  "how much additional revenue did the campaign generate?", "is the revenue change from the campaign
  or just seasonality?", "estimate the ROI of our marketing intervention", "the p-value is 0.12 —
  did it work?", "is my BSTS result overfit?", "what's the false positive rate of my model?",
  "how do I calibrate my causal impact model?", or "validate my permutation test results".
  Use even if the user names only one method.
  NOT for: A/B test design with randomized control groups, multi-touch attribution modeling,
  time series forecasting (Prophet/ARIMA), media mix modeling, or general analytics dashboards.
input: |
  - Daily time series data with a target metric (revenue, conversions, transactions)
  - An intervention date (campaign start) and optional end date
  - Covariate columns (sessions, organic_sessions, paid_sessions, etc.)
  - Data source: typically GA4/BigQuery table or CSV/DataFrame
output: |
  - Causal impact estimate with credible intervals and p-values from two methods (tfcausalimpact + CausalPy)
  - Validation results (placebo tests, pre-period fit, covariate sensitivity)
  - Client-ready findings document (Markdown)
  - Interactive HTML explorer with Plotly.js charts (optional)
  - All analysis artifacts saved to a timestamped output directory
error_handling: |
  - If pre-period data is less than 3x the intervention period, warn the user and proceed with caveats
  - If SNR < 0.2, set expectations early that statistical significance is unlikely
  - If tfcausalimpact or CausalPy fails to install/run, fall back to the other method and note the limitation
  - If methods disagree on direction, report both results honestly with interpretation guidance
  - If CausalPy hangs on macOS, apply cores=1 fix in sample_kwargs
  - If CausalPy fails with xarray "Dimension(s) 'draw', 'chain' do not exist", this is NOT a short-window bug — it is the v0.4+ `InferenceData` API mismatch. Apply the three wrapper fixes in references/environment_gotchas.md. With them, CausalPy works on 4-day windows. RDiT remains the strongest significance-test choice for very short campaigns on statistical-power grounds, but that is a separate method-selection point.
idempotency: |
  Re-running the analysis with the same data and parameters produces the same estimates
  (within MCMC sampling variance). Set random_seed=42 for reproducibility.
namespace: causal_impact
composable_with:
  - client-proposal-slide: Pass findings to create stakeholder-ready presentation
  - frontend-design: Build custom interactive dashboards from analysis results
  - gcp-pipeline-cost-analysis: Estimate cost of running analysis at scale
  - data-provenance-verifier: Verify external data files (weather, Trends CSVs) are genuine before running analysis. Auto-trigger when inheriting data/ directories with external datasets.
merged_skills:
  - permutation-validation: v1.1.0 merged into this skill (v2.0.0). Permutation methodology, code templates, and effect-size comparison are now in references/modelling.md and references/validation.md.
  - bsts-placebo-calibration: v1.0.0 merged into this skill (v2.0.0). Placebo test design, FPR interpretation, NaN handling, and FPR-gated ranking are now in references/validation.md and references/modelling.md.
---

# Causal Impact Campaign Analysis

Measure what a campaign, promo or other intervention did to a daily metric when there is no
randomised control group. Check the data preparation first: a mistake there can create an effect that
is not there, or hide one that is, and changing the sampler or adding a model that reads the same
data will not show it. Then run at least two methods, validate, and claim only what the checks
support.

## First: the data-preparation checks

Run all four on the data before you read any model result. A failed assert means stop and fix the
data. `df` is the raw daily table with a `date` column. Set these names first:

```python
# check: setup
import sys
import pandas as pd

sys.path.insert(0, SKILL_DIR + "/scripts")  # the folder that holds this SKILL.md
from prepare_model_data import prepare_model_data

raw = df.assign(date=pd.to_datetime(df["date"])).set_index("date").sort_index()
assert len(raw) and raw.index.is_unique, "need one row per day"
```

Also set `COVARIATES`, `BINARY_COVARIATES`, `PRE_START`, `INTERVENTION_START`, `INTERVENTION_END`,
`ANALYSIS_END` (last day you use), `PULLED_AT` (when the table was extracted), `FULL_AFTER_DAYS`
(days your source needs before a day is complete, at least 1) and `MASKED_DAYS` (every day you
dropped from the history; an empty list if none).

Run the checks first on the raw covariates. Whenever you add or change one (Step 3), put it in `df`
and in `COVARIATES`, then run all four again: that also rebuilds `data`, which the model runs read.

### 1. Stale or partial days

A feed that stopped early is filled forward as a flat line, and a half-loaded last day looks like a
drop. Run this on the raw table, because preparation hides both.

```python
# check: stale or partial days
assert pd.Timestamp(ANALYSIS_END) <= pd.Timestamp(PULLED_AT).normalize() - pd.Timedelta(days=FULL_AFTER_DAYS), \
    "the last day may still be filling up: end the analysis earlier or pull again"
window = raw.reindex(pd.date_range(INTERVENTION_START, ANALYSIS_END))[["revenue", *COVARIATES]]
assert len(window) and window.notna().all().all(), \
    f"missing values from the campaign start onwards:\n{window[window.isna().any(axis=1)]}"
print("zero-revenue days (explain each one):", [str(d.date()) for d in raw.index[raw["revenue"] == 0]])
print(window.tail(7))  # compare with the same weekdays a week earlier
```

### 2. Masked days must stay missing, not zero

The trap: you drop November to January, a later step rebuilds a daily index and fills sales with `0`,
and the model learns that those months sell nothing. Use `scripts/prepare_model_data.py` (a day
absent from the input keeps a missing target; `missing_day_means_zero=True` only when an absent row
really means nothing was sold), then check what the model is given:

```python
# check: masked days
data = prepare_model_data(df, "date", "revenue", COVARIATES, BINARY_COVARIATES)
if len(MASKED_DAYS):
    masked = pd.DatetimeIndex(MASKED_DAYS)
    assert masked.isin(data.index).any(), "no masked day is inside the data's date range: check the dates"
    filled = data.reindex(masked)["revenue"].notna().sum()
    assert filled == 0, f"{filled} masked days reach the model with a value"
    print("masked days per year:", masked.year.value_counts().sort_index().to_dict())
else:
    print("no days listed as dropped: the mask was not checked")
```

- Run it on the frame that reaches the model. In your own pipeline, check after its last step.
- A regression (CausalPy, scikit-learn) needs the missing days dropped:
  `data.dropna(subset=["revenue"])`.
- HMC agreeing with VI does not clear this: both train on the same data.
- How it happens, how large it gets and four ways to fix it:
  [date_mask_trap.md](references/date_mask_trap.md).

### 3. Covariates the campaign itself moved

**A covariate must not be affected by the intervention.** If the campaign drove paid traffic,
`paid_sessions` absorbs the effect and the estimate is biased toward zero. Compare the campaign with
the **last 7 days** of the pre-period, not the whole pre-period:

```python
# check: covariates the campaign moved
week_before = raw.loc[pd.Timestamp(INTERVENTION_START) - pd.Timedelta(days=7):
                      pd.Timestamp(INTERVENTION_START) - pd.Timedelta(days=1)]
campaign = raw.loc[INTERVENTION_START:INTERVENTION_END]
assert len(week_before) == 7 and len(campaign), "days are missing: nothing to compare"
for col in COVARIATES:
    print(f"{col}: {campaign[col].mean() / week_before[col].mean() - 1:+.0%}")
```

- If you know the campaign moved a covariate, leave it out, whatever these percentages say. They only
  find covariates to ask about: on synthetic data with paid traffic up 8%, the 10% line missed most cases.
- A change of 10% or more needs investigating: run the model with and without that covariate. If
  removing it raises the estimate by more than a fifth of its size (ignore the sign: from -6.7% to -0.2% is
  a rise), the answer depends on why it moved.
  - **You know the campaign moved it** (its ads bought the traffic): it absorbs the effect. Leave it out: take it, and
    anything computed from it, out of `COVARIATES` and run the four checks again.
  - **It moved for another reason:** keep it. Leaving it out credits the campaign with those sales.
  - **You do not know:** the numbers cannot tell you, both cases look the same. Ask whoever runs the ads,
    and until then report both estimates as a range. On synthetic data with a plain regression, where the
    campaign did nothing, following the 20% rule gave +7.2% and keeping the covariate +0.1% when paid
    traffic rose for another reason, but -0.2% and -6.7% when the campaign bought the traffic.
- If ads or a teaser may have run before the start date, compare with the week before *those* began. The
  code above uses the week before the campaign, which would already hold the extra traffic.
- Calendar and weather covariates are safe whatever they show. Never use a treatment flag as a
  covariate.
- Brand search is driven by the campaign: use category-level search instead. When the campaign is a
  sale, zero the sale flags during the campaign, not in the history.
- The full audit (correlation and safety together) and the covariate recipes:
  [data_and_covariates.md](references/data_and_covariates.md).

### 4. Windows

```python
# check: windows
assert pd.Timestamp(INTERVENTION_START) <= pd.Timestamp(INTERVENTION_END) <= pd.Timestamp(ANALYSIS_END)
history = data.loc[PRE_START:pd.Timestamp(INTERVENTION_START) - pd.Timedelta(days=1), "revenue"]
campaign_days = (pd.Timestamp(INTERVENTION_END) - pd.Timestamp(INTERVENTION_START)).days + 1
assert history.count(), "no training days before the campaign"
print(f"{history.count()} training days ({history.isna().sum()} missing or masked), "
      f"{campaign_days} campaign days, {len(COVARIATES)} covariates")
if history.count() < 3 * campaign_days:
    print("WARNING: pre-period under 3x the campaign: say so in the findings")
```

- **Minimum pre-period for BSTS:** at least 100 days with 6 or more covariates, 60 with 2 or 3, and
  never under 3 times `nseasons`. Too short a history can overfit and report p=0.000.
- **Exclusions cover every year.** With two years of history, starting after one Christmas leaves the
  other in. Label them with years.
- **Teasers and announcements:** end the pre-period before the first one.
- **Structural breaks** (a site or tracking change): a longer history then hurts. Start after it.

## When this applies

- Measuring revenue or conversion uplift from a campaign, promo or intervention
- Time series data (typically daily) with a clear start date, and optionally an end date
- Data from GA4, BigQuery or similar web analytics
- There is NO randomised control group (if there is, use A/B testing instead)

**Not for:** A/B test design with randomized control groups, multi-touch attribution modeling, time
series forecasting (Prophet/ARIMA), media mix modeling, or general analytics dashboards.

## Order of work

Read the reference when you reach its step, not before.

| Step | Do | Read |
|---|---|---|
| 1. Understand the intervention | The questions below, and the signal-to-noise estimate | — |
| Data checks | The four checks above, before any model result | [date_mask_trap.md](references/date_mask_trap.md) if any day was dropped |
| 2. Explore the data | Date ranges, weekly cycle, paid against organic, what changed: traffic, conversion or basket | [data_and_covariates.md](references/data_and_covariates.md) |
| 3. Engineer covariates | Recipes, then the covariate audit, then the four checks again | [data_and_covariates.md](references/data_and_covariates.md), [code_templates.md](references/code_templates.md) |
| 4. Run the methods | BSTS and CausalPy, RDiT and conformal intervals, sensitivity specs, specification curve, permutation | [modelling.md](references/modelling.md), [environment_gotchas.md](references/environment_gotchas.md) |
| 5. Validate | Backtests, placebo false-positive rate, scorecard | [validation.md](references/validation.md) |
| 6. Interpret | What you may claim and how to word it | [interpretation_and_framing.md](references/interpretation_and_framing.md) |
| 6b. Extend (optional) | Which lever moved, channel split, persistence, weather, Prophet | [extension_analyses.md](references/extension_analyses.md) |
| 7. Document | Findings document | [deliverables.md](references/deliverables.md) |
| 8. Deliverables (optional) | Deck, report, notebook, interactive explorer | [deliverables.md](references/deliverables.md) |
| Before it goes out | Read the pitfalls against your own work | [pitfalls.md](references/pitfalls.md) |
| Methodology section, or two tests disagree | What each test asks, what to say | [methodology_communication.md](references/methodology_communication.md) |

Also: [benchmarks_and_methods.md](references/benchmarks_and_methods.md) (covariate strength, short
campaigns, start dates, leave-one-out), [cloud_run.md](references/cloud_run.md) (many fits; it prices
the missing runs before submitting), [bibliography.md](references/bibliography.md) (sources) and
[eval_research_notes.md](references/eval_research_notes.md) (only when changing the eval suite).

The analysis is safe to re-run with the same data and parameters: set `random_seed=42` (estimates
still move within sampling variance). Requires Python >= 3.9 with tfcausalimpact and CausalPy.
Compatible with Python v3.9 through v3.12 and pandas v1.5+ and v2.x DataFrames. Keep all output
artifacts in a timestamped directory (the `causal_impact` namespace).

## Step 1: Understand the Intervention

Before touching data, establish these facts:

| Question | Why It Matters |
|---|---|
| What was the campaign? | Determines which metrics to target and which covariates are safe |
| When did it start and end? | Defines analysis windows |
| What channels did it run on? | Determines if paid_sessions is safe as a control |
| Were other campaigns running? | Concurrent interventions confound the analysis |
| Was it site-wide or geo-targeted? | Geo-targeting enables stronger designs (synthetic control, geo lift) |
| How long was it? | Campaigns < 1 week are very hard to detect statistically |

**Critical early assessment — signal-to-noise ratio:**
```
SNR = expected_daily_effect / daily_revenue_std_dev
```
- SNR > 0.5: Good chance of statistical significance
- SNR 0.2–0.5: Possible but will need strong covariates
- SNR < 0.2: Very unlikely to achieve p < 0.10 — set expectations early

If the campaign is very short (< 7 days) and the target metric is volatile, warn the user upfront
that statistical significance may not be achievable, but consistent direction across methods
still provides useful evidence.

## Steps 2 and 3: explore, then choose covariates

Details and recipes: [data_and_covariates.md](references/data_and_covariates.md).

**Traffic or conversion?** Compare the campaign with the week before. If sessions barely moved but
revenue jumped, the campaign lifted conversion or basket size, and sessions-based covariates are
safe controls, unless you know the campaign bought some of the traffic: the total hides a small amount, so
leave paid sessions out. If sessions jumped too, treat them as suspect.

```python
week_before = raw.loc[pd.Timestamp(INTERVENTION_START) - pd.Timedelta(days=7):
                      pd.Timestamp(INTERVENTION_START) - pd.Timedelta(days=1)]
campaign = raw.loc[INTERVENTION_START:INTERVENTION_END]
for name, part in (("week before", week_before), ("campaign", campaign)):
    print(f"{name}: revenue={part['revenue'].mean():.0f}, sessions={part['sessions'].mean():.0f}")
```

- Split `sessions` into `paid_sessions` and `organic_sessions`; organic is usually the safest control.
- Encode day of week as sine and cosine. BSTS with `nseasons=7` already has it; BSTS with
  `nseasons=14`, CausalPy and other models without built-in seasonality need the covariate.
- Use a continuous holiday intensity, not a yes/no sale flag: a flag cannot say that Black Friday is
  several times an ordinary sale day.
- Drop covariates that are constant in the pre-period or more than half missing.

## Step 4: gates on modelling

Details and code: [modelling.md](references/modelling.md).

- **At least two methods with different inference engines** (tfcausalimpact and CausalPy). Campaign of
  14 days or more: BSTS leads. Under 14 days: RDiT leads for significance, BSTS gives the
  counterfactual. Check direction across all of them.
- **Run tfcausalimpact and CausalPy in separate environments or scripts**: their numpy requirements
  have clashed ([environment_gotchas.md](references/environment_gotchas.md)). On macOS CausalPy needs
  `"cores": 1` in `sample_kwargs`.
- **VI is not repeatable:** small p differences between single runs are noise. Use HMC, or average 5
  or more VI runs, for the headline number
  ([why](references/modelling.md#vi-stochasticity-warning)).
- **Methods disagree:** report both. Use the median for consensus and flag the outlier
  ([consensus](references/modelling.md#consensus-and-outlier-detection)).
- **No made-up p-values:** CausalPy and conformal intervals produce none. Report `None` or "N/A"
  ([output type](references/modelling.md#unified-output-type)).
- **Permutation test:** compare absolute **effect sizes**, never p-values; keep a zone around the real
  date out; use `scripts/permutation_pvalue.py`, which counts both tails and adds 1
  ([the method](references/modelling.md#specification-curve-analysis-sca--full-robustness-sweep)):

```python
from permutation_pvalue import compute_permutation_pvalue
p = compute_permutation_pvalue(real_effect, shuffle_effects)
```

The two core runs (tfcausalimpact first, CausalPy in its own script):

```python
from causalimpact import CausalImpact

MODEL_ARGS = {"nseasons": 14, "standardize": True, "fit_method": "vi"}  # also run nseasons=7
pre_period = [PRE_START, str((pd.Timestamp(INTERVENTION_START) - pd.Timedelta(days=1)).date())]
post_period = [INTERVENTION_START, INTERVENTION_END]
ci = CausalImpact(data[["revenue", *COVARIATES]], pre_period, post_period, model_args=MODEL_ARGS)
print(ci.summary())
print(f"p-value (one tail): {ci.p_value:.4f}, two-sided: {min(1, 2 * ci.p_value):.4f}")
```

```python
import causalpy as cp

result = cp.InterruptedTimeSeries(
    # t is the trend (calendar days: `data` has one row per day). Start at PRE_START, stop when the
    # campaign does; a regression cannot take the missing days.
    data.assign(t=range(len(data))).loc[PRE_START:INTERVENTION_END].dropna(subset=["revenue"]),
    treatment_time=pd.Timestamp(INTERVENTION_START),
    formula="revenue ~ 1 + t + " + " + ".join(COVARIATES),
    model=cp.pymc_models.LinearRegression(
        sample_kwargs={"random_seed": 42, "chains": 4, "draws": 2000, "tune": 1000, "cores": 1}
    ),
)
result.summary()
```

Then rerun with several covariate sets (all, organic only, organic plus calendar, paid and organic
split). Your answer above holds in every set: a covariate the campaign moved is in none of them, and
one you decided to keep is in all of them. Vary the others. The same direction in every one is evidence;
report the range, not the best.

## Step 5: gates on validation

Details, code and the scorecard: [validation.md](references/validation.md). Run these before you quote
any result.

- **`tfcausalimpact`'s `ci.p_value` is one tail and can be exactly 0.** Compare
  `min(1, 2 * ci.p_value)` with any threshold and report 0 as `p < 1/(N + 1)`, `N` = simulations
  ([what the number is](references/methodology_communication.md#the-tfcausalimpact-p-value-is-not-what-you-think)).
- **Pre-period placebo (calibration):** place fake windows where nothing happened and count how many
  look significant. **A false-positive rate above 10% means do not use that spec's p-values for
  significance claims** ([how](references/validation.md#pre-period-placebo-test-model-calibration--critical)):

```python
FPR = n_significant_placebos / n_total_windows  # significant: min(1, 2 * ci.p_value) < 0.05
```

- **Rolling backtest rank:** where the real effect sits among placebo effects; 90th percentile or
  higher passes. The rank and the false-positive rate are both required.
- A date-shuffled test is an optional cross-check, not a gate.
- **Masked specs can look too sure**: check them against the backtest rank and the specification grid
  ([claim framing](references/interpretation_and_framing.md#claim-framing-guide-from-adversarial-review)).
- **A failing test is diagnosed, not demoted**: do not shop for a spec that passes
  ([diagnose, don't demote](references/methodology_communication.md#diagnose-dont-demote)).

**Scorecard.** Put it in the findings, pass or fail:

| Check | Threshold |
|---|---|
| Median backtest WAPE | ≤ 15% |
| Mean 95% coverage | ≥ 80% |
| Placebo rank (signed: placebo effects below the real one) | ≥ 90th percentile |
| Pre-period false-positive rate | ≤ 10% |
| Specs with the same direction | at least all but one |
| Primary two-sided p (BSTS) | ≤ 0.10 |
| Date-shuffled p (optional) | ≤ 0.10 |

A failed false-positive check means the model's p-values are inflated: stop quoting them and lead
with the backtest rank, the specification grid and the direction. It does not by itself sink a result
whose rank passes.

## Step 6: rules that stop a wrong claim

Wording and client framing: [interpretation_and_framing.md](references/interpretation_and_framing.md).

- **Never claim statistical significance you do not have** (two-sided p above 0.10)
  ([framing](references/interpretation_and_framing.md#framing-for-clients)).
- **An interval that crosses zero is not "no effect"**; that claim needs an equivalence test
  ([inconclusive is not null](references/interpretation_and_framing.md#when-the-interval-crosses-zero-inconclusive--null)).
- **Specification search:** the best of N specs is exploratory. Lead with the range across all of
  them, and never turn the best p into "1 - p probability"
  ([the trap](references/interpretation_and_framing.md#the-specification-search-trap)).
- **"Probability the effect is positive"** is `1 - ci.p_value` only when the effect is positive. Check
  the sign, and take it from the recommended spec or the range of all specs
  ([why](references/pitfalls.md)).
- **A specification grid with consistent sign is not a joint significance test**
  ([what each test asks](references/methodology_communication.md#three-tests-three-different-questions--not-three-rungs-of-a-ladder)).
- **State the identification assumptions** in any methodology write-up
  ([the list](references/methodology_communication.md#identification-assumptions-state-them-or-youre-not-doing-causal-inference)).

Lead with the estimate, the range and the direction, not with a threshold:

> "The promo generated a positive incremental revenue estimate across all [N] specifications. The
> primary specification gives a [X]% probability that the effect is positive."

When it is not significant, say so, give the best estimate, and say what a longer campaign or a geo
holdout would settle next time.

**Identification assumptions** to write down, and to check:

1. The effect is zero outside the intervention window: no anticipation, no carryover.
2. The pre-period has no leftover effect from earlier campaigns.
3. No covariate is caused by the campaign, or by something that also causes the outcome.
4. The relationship in the early pre-period still holds in the late pre-period.
5. Masked days were removed for reasons unrelated to what the model is left to explain, and did reach
   the model as missing.
6. For any date-shuffled test, fake training windows are comparable with the real one. Rolling
   origins usually break this.

## Steps 7 and 8: gates on deliverables

Document structure and formats: [deliverables.md](references/deliverables.md).

- Every deliverable shows the same primary p-value; an optimised spec is labelled "Exploratory".
- Charts use real model predictions (`ci.inferences`), never random numbers without an "illustrative"
  label. Show masked periods on the charts.
- List the methods that did not work.

The findings document, in order: executive summary (effect, relative %, interval, p-value,
probability), data and analysis windows, methodology and covariates, results for every method and
spec, validation and scorecard, what you can and cannot claim, recommendations, files, technical
notes.

## When something fails

- tfcausalimpact does not converge, or one library will not install: continue with the other method
  and say so in the findings document.
- Importing `tfcausalimpact` on Python 3.12 gives `No module named 'distutils'`:
  `python3 -m pip install setuptools`.
- CausalPy multiprocessing `RuntimeError` on macOS: apply the `cores=1` fix.
- CausalPy xarray `Dimension(s) 'draw', 'chain' do not exist`: an API change, not a short-window bug
  ([environment_gotchas.md](references/environment_gotchas.md)).
- Both methods fail: report it plainly and check data quality and pre-period length.
