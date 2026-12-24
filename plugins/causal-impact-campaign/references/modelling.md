# Modelling (Step 4)

**Read this when:** you are about to fit a model, choose a method, run sensitivity or specification grids, or build
a pipeline that runs several methods.

## Step 4: Run Multi-Method Analysis

No single method is perfect for causal inference from observational time series. Each makes
different assumptions and has different blind spots. Running multiple methods and checking
whether they agree is far more convincing than any single p-value.

### Why each method and when to use it

| Method | What it does | When to use | Key limitation |
|---|---|---|---|
| **BSTS (tfcausalimpact)** | Decomposes time series into trend + seasonality + regression, projects counterfactual | Always — the primary analysis. Full decomposition with covariates | Struggles with short campaigns (<7 days) — daily variance overwhelms signal |
| **CausalPy (LinearRegression)** | Bayesian regression with exact MCMC inference (NUTS) | Always — robustness check with different inference engine. **Caution:** Earlier versions parsed a regression coefficient from CausalPy's summary table, which picked the wrong parameter and produced a large negative outlier. **Fixed:** now uses posterior predictions (observed − counterfactual). Always cross-check with BSTS and RDiT. | No time series structure (no trend/seasonal components) |
| **RDiT** | Local linear regression at the intervention boundary, bootstrap CIs | **Especially for short campaigns.** Compares only the days around the boundary | Ignores data far from cutoff; sensitive to bandwidth; no decomposition |
| **Conformal CIs** | Distribution-free prediction intervals from pre-period residual quantiles | Always — sanity check on Bayesian CIs. If 2x wider → model overconfident; if 2x narrower → model over-conservative | Can't compute probability of effect; sensitive to pre-period outliers |

**Decision tree for short vs long campaigns:**
```
Campaign duration >= 14 days?
  YES → BSTS is the lead method (enough post-data for significance)
         CausalPy + conformal as robustness checks
  NO  → RDiT is the lead method for significance claims
         BSTS provides the full counterfactual decomposition and narrative
         Conformal CIs provide distribution-free uncertainty bounds
         CausalPy confirms direction across inference engines
```

**Always document methods that didn't work** — transparency about what was tried and why it
failed is as valuable as positive results. Include in the findings doc's "What Worked and
What Didn't" section.

### Cloud Run Speed Estimates

Actual Cloud Run timings (including cold start overhead):
- **Fast methods** (BSTS VI, RDiT, Conformal): ~1-2 min per method
- **Moderate methods** (CausalPy Bayesian LR): ~3-5 min
- **Slow methods** (BSTS HMC): ~10-15 min

Total for all 6 methods in parallel: ~14 min (limited by HMC).

### BigQuery Dataset Location

If your BQ dataset is in a non-US region (e.g., **europe-west2**), BQ clients
must set `location="europe-west2"` explicitly — without it, queries fail with
"Dataset not found in location US". Discovery command:
```bash
bq show --format=prettyjson your-project-id:your_dataset | grep location
```

### VI Stochasticity Warning

Variational inference (`fit_method="vi"`) is non-deterministic even with a fixed `random_seed`.
Single-run p-values of the same spec move from run to run, by enough to cross a threshold.

**Practical implications:**
- **Screening** many specs: single VI runs are fine; rerun any spec you are about to quote
- **Definitive A/B comparisons** between covariate encodings: use HMC (`fit_method="hmc"`,
  deterministic given seed) or average 5+ VI runs
- Don't make spec recommendations based on small differences between single runs

### Consensus and Outlier Detection

When aggregating results across methods, use median (not mean) for consensus — it handles
outliers gracefully. Flag any method whose effect estimate disagrees in sign with the majority
or exceeds 3x the median magnitude. One method can return a large outlier of the opposite sign while the others agree. The median
keeps it from setting the consensus, but flag it in the report.

### Important: Dependency Conflict

tfcausalimpact and CausalPy have **incompatible numpy requirements**:
- tfcausalimpact: `numpy<2`, `pandas<=2.2`
- CausalPy: `numpy>=2`, `pandas>=3.0`

**You must run them in separate Python scripts.** Run tfcausalimpact first (with numpy<2),
then upgrade numpy and run CausalPy.

### Method 1: tfcausalimpact

```python
from causalimpact import CausalImpact

MODEL_ARGS = {
    "nseasons": 14,           # biweekly seasonality — RECOMMENDED default (captures payday cycles)
    "standardize": True,       # z-score normalisation
    "fit_method": "vi",        # variational inference (fast; HMC is more conservative but slower)
}
# NOTE: nseasons=14 (biweekly) is the recommended default: it captures fortnightly payday
# cycles (25th-3rd spending windows). Always test nseasons=7 alongside 14 and report both.
# nseasons=14 is a model configuration change, not data exclusion — more defensible than
# masking if challenged on specification search.

# Data must be a DataFrame with DatetimeIndex, target in first column
ci = CausalImpact(data[required_cols], pre_period, post_period, model_args=MODEL_ARGS)

# Key outputs
print(ci.summary())
print(ci.summary(output="report"))
print(f"p-value (one tail): {ci.p_value:.4f}, two-sided: {min(1, 2 * ci.p_value):.4f}")
ci.plot()
```

### Method 2: CausalPy

```python
import causalpy as cp

result = cp.InterruptedTimeSeries(
    # `data` from prepare_model_data, never the raw `df`: PRE_START to the campaign's end, missing days dropped
    data.assign(t=range(len(data))).loc[PRE_START:INTERVENTION_END].dropna(subset=["revenue"]),
    treatment_time=pd.Timestamp(INTERVENTION_START),
    formula="revenue ~ 1 + t + " + " + ".join(COVARIATES),  # the covariates you kept; CausalPy also needs sin_dow and cos_dow in the list
    model=cp.pymc_models.LinearRegression(
        sample_kwargs={
            "random_seed": 42,
            "chains": 4,
            "draws": 2000,
            "tune": 1000,
            "cores": 1,  # REQUIRED on macOS — multiprocessing fork issue
        }
    ),
)
result.summary()
result.plot()
```

CausalPy provides:
- Pre-intervention Bayesian R² (aim for >0.70)
- Model coefficients with HDI (helps understand which covariates drive predictions)
- Native `treatment_end_time` parameter for short-lived interventions

### CausalPy model selection guide

CausalPy offers several model classes. Here's what we learned from testing them:

| Model | When to use | Verdict |
|---|---|---|
| **`LinearRegression`** | Default for ITS with formula covariates | **Recommended.** Solid, fast, interpretable |
| **`LinearRegression` + `I(t**2)`** | When baseline has non-linear drift | Marginal improvement. Add if you suspect curvature |
| `WeightedSumFitter` | Synthetic control (weighting donor units) | **Not for ITS.** Much higher noise. Only use with panel data |
| `BayesianBasisExpansionTimeSeries` | Prophet-like (Fourier + changepoints) | Requires `pymc-marketing` dependency. Params: `n_order=3`, `n_changepoints_trend=10` |
| `StateSpaceTimeSeries` | Closest to tfcausalimpact's BSTS | Full state-space model with level/trend/seasonal. Params: `level_order=2`, `seasonal_length=7` for daily data. Slowest but most principled |

**Practical recommendation:** Start with `LinearRegression` (fast, good enough for most cases).
If the pre-period R² is below 0.65, try `StateSpaceTimeSeries` for better time dynamics.
`WeightedSumFitter` is only appropriate if you have proper donor units (comparable untreated
sites/regions), not for single-unit ITS.

**ScikitLearnAdaptor note:** The API changed in CausalPy 0.8 — `ScikitLearnAdaptor()` takes
no arguments. Check the current docs if you need sklearn models.

### Sensitivity analysis

Run both methods with multiple covariate bundles to check robustness.

The covariate decision holds in every set: take a covariate the campaign moved out of all of them, and add one you decided
to keep to all of them. The same goes for anything computed from it, such as `paid_share` from paid sessions. Vary only the
others. Otherwise half the sets undo the decision, and their agreement means nothing.

```python
SENSITIVITY_SPECS = {
    "full_model": COVARIATES,
    "organic_only": ["organic_sessions"],
    "organic_plus_calendar": ["organic_sessions", "sin_dow", "cos_dow", "payday_window_flag"],
    "organic_plus_xmas": ["organic_sessions", "sin_dow", "cos_dow", "xmas_intensity"],
    "paid_organic_split": ["organic_sessions", "paid_sessions", "sin_dow", "cos_dow"],  # only if paid sessions stay in
}
```

If all specs agree on direction, that's strong evidence even if individual p-values are above
conventional thresholds.

### Specification Curve Analysis (SCA) — full robustness sweep

For publication-quality robustness evidence, run an SCA that exhaustively tests all analytical
"forking paths." A curated bundle approach is better than full factorial:

**Infrastructure dimension (model structure):**
- Pre-period modes: full (no mask), full + mask BF/Xmas, full + mask Nov-Jan, post-holiday trimmed
- Note: masking and trimming are **mutually exclusive** (both solve holiday variance differently)
- Note: masking and seasonal decomposition enrichments (e.g., xmas_intensity_decomposed → bf_spike, bf_weekend, gift_shopping, mid_dec_baseline, boxing_day) are **also mutually exclusive** — the mask removes the exact dates where these Gaussian signals are non-zero, making them constant (all zeros) in the pre-period. Pick one: mask to remove holiday variance, OR decompose to model it.
- Seasonality: nseasons=7 (weekly) vs 14 (biweekly)

**Enrichment dimension (feature engineering choices):**
Organize into groups, test head-to-head within each group:
- **DoW encoding:** none vs sin/cos vs binary weekend vs day dummies
- **Calendar:** none vs Christmas intensity vs bank holidays vs full (xmas + bank holidays + payday)
- **Weather:** raw temp/precip vs interaction terms (cold_rain = max(0,-temp)×precip, precip×weekend, precip×sale_intensity)
- **External signals:** Google Trends category vs brand share vs none
- **Sale signals:** binary flag vs continuous intensity (z-score) vs both (all zeroed during treatment)
- **Transforms:** log(target) vs raw, interaction terms

**Notes for building the sweep** (things to try; none is a measured result):
- Try `sale_intensity` (continuous MAD z-score) against a binary `sale_type_flag`: it can weight a major sale more than a small promo
- Weather interactions are worth a test: `precip × sale_intensity` asks whether rain costs more on a sale day than on a quiet one
- Universal facts (bank holidays, paydays) should be auto-detected from dates, not gated behind manual configuration
- Forward stepwise bundles trace "what does each addition buy?"
- Leave-one-group-out bundles identify "which group matters most?"
- **Decompose composite covariates:** If a calendar signal has known sub-components (e.g., 6 Gaussian peaks for holiday intensity), offer them as separate columns so the model's spike-and-slab prior can weight each independently
- **Head-to-head bundles must test genuinely different signals.** If two options produce >80% overlapping columns (e.g., "holiday_flag" and "bank_holidays" are near-duplicates), replace one with a distinct signal (e.g., payday proximity)
- **Date masking invalidates pre-resolved dates.** When masking removes early dates (e.g., Jan 1-5), any pre-period start date resolved before masking must be clamped to the actual data range after `prep_df` reindexes
- **If short post-holiday pre-periods make up most of the low-p specs, do not read that as support.** Removing high-variance periods narrows the interval whether or not the effect is there. Check those specs with the placebo and permutation tests.

**SCA validation — permutation tests on top specs:**
- Run 30+ permutation shuffles on the top 5 specs per pre-period mode = ~600 parallel tasks
- **CRITICAL: Compare EFFECT SIZES, not p-values.** Count shuffles where `|abs_eff| >= real |abs_eff|`.
  Comparing p-values is confounded by model p-value inflation (shuffled runs also get low p-values).
  Effect-size comparison is immune to this miscalibration.
- This follows the established methodology in the causal inference literature:
  - **Abadie et al. (2010, 2021)**: Synthetic control permutation uses the post/pre MSPE *ratio*
    (an effect-size statistic), not model p-values [JASA 2010; JEL 2021]
  - **Linden (2018)**: ITS permutation compares the *magnitude* of trend changes across
    pseudo-treatments [J Eval Clin Pract, PMID 29460383]
  - **Young (2019)**: Model p-values inflate under misspecification; randomization inference
    using effect estimates is robust [QJE 134(2)]
  - **Fisher (1935)**: Any test statistic is valid for permutation, but effect-size statistics
    are power-optimal for magnitude alternatives
- The mechanism: a model p-value = effect / estimated_uncertainty. When uncertainty is
  systematically underestimated, the p-value is distorted at every permuted
  date equally, so comparing p-values inherits the model's FPR. Effect-size comparison
  is unaffected because the distortion cancels in the relative ranking.
- Any spec with permutation-p > 0.10 should be flagged as potentially spurious
- Include both log_target and raw_target variants per mode (log stabilizes variance, fairer effect-size comparison)
- **Check the data before reading a masked spec.** Masked days must reach the model as missing,
  not as zero — see [the date-mask trap](date_mask_trap.md). An unexpectedly low model p with
  a high permutation p on a masked spec is a reason to look at the prepared data first.

**Permutation code template:**

```python
def generate_random_dates(df, real_date, post_days, n=50, min_pre=180, seed=42):
    """Generate random intervention dates, excluding zone around real treatment."""
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(df['date'])
    earliest = dates.min() + pd.Timedelta(days=min_pre)
    latest = dates.max() - pd.Timedelta(days=post_days)
    exclusion = (dates >= real_date - pd.Timedelta(days=2*post_days)) & \
                (dates <= real_date + pd.Timedelta(days=2*post_days))
    candidates = dates[(dates >= earliest) & (dates <= latest) & ~exclusion]
    return sorted(rng.choice(candidates, size=min(n, len(candidates)), replace=False))

# Two-sided p-value on effect SIZE. Tested code: scripts/permutation_pvalue.py
# (put that folder on sys.path, or copy the file next to your analysis).
from permutation_pvalue import compute_permutation_pvalue
```

**If you have an earlier copy of this function, re-run its p-values.** It compared signed shuffle
effects with `abs(real_effect)`, so it counted one tail only. On simulated no-effect data it gave
p ≤ 0.05 in 10.5% of runs; the current function gives 5.2% (`proof/permutation-tails/` in the repo).

**Permutation pitfalls:**
- Too many covariates (7+) overfit → use 3-5 orthogonal covariates
- Pre-BF revenue spikes should NOT be masked — they teach the model that spikes can occur naturally
- NaN from BSTS: apply `raw.replace('NaN', 'null')` before JSON parsing. `gsutil -m cat`
  silently drops NaN-containing objects in streaming decode

**SCA output should include:**
1. Spec curve chart: bars sorted by p-value (acceptable if permutation-validated), CI whiskers, colored by significance
2. Indicator matrix: binary grid showing which choices produced each bar
3. Dimension impact analysis: per-group average p improvement when included vs excluded
4. Pre-period mode breakdown: how many specs per mode reach significance (expect short pre-period to dominate — document why)
5. Summary: median effect, IQR, % significant, % positive direction
6. Permutation p-value column in detail table for top 50 specs

## Multi-Method Pipeline Gotchas (v1.4.0)

When building an app or unified pipeline that runs multiple CI methods:

### Unified output type

```python
@dataclass
class CiOut:
    abs_eff: float
    abs_low: float
    abs_up: float
    rel_eff: float
    p: float | None  # None for methods without p-values
```

Methods that produce real p-values: `tfcausalimpact` (BSTS), `run_rdit` (bootstrap).
Methods that do NOT: `CausalPy` (Bayesian posterior, not frequentist), conformal CIs
(distribution-free intervals, no p-value concept).

### RDiT bandwidth sensitivity

Always test RDiT at multiple bandwidths (e.g., 7, 14, 21, 28 days) and show the effect and
interval for each. A result that is "significant" at only one bandwidth is fragile. An effect that
keeps its sign and size while the interval narrows as the bandwidth widens is a better sign.

### Sensitivity spec generation

When auto-generating specs for sensitivity testing, categorise covariates by type:
- **Session covariates:** organic_sessions, paid_sessions
- **Calendar flags:** holiday_flag, payday_window_flag, is_weekend, kcp_period_flag
- **Seasonality:** sin_dow, cos_dow, fourier terms, xmas_intensity
Apply the covariate decision first (see Sensitivity analysis above): no set holds a covariate the campaign moved,
and every set holds one you decided to keep.
Then generate: minimal (1 session covariate), calendar-only, seasonality-only,
calendar+seasonality, full, kitchen-sink, and without-paid only when nobody knows why paid sessions moved. Test across 2+ pre-period
start dates. Report the FULL range and median, not just the best result.
