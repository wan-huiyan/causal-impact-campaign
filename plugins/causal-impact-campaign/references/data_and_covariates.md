# Data exploration and covariates (Steps 2 and 3)

**Read this when:** you have passed the data-preparation checks in [SKILL.md](../SKILL.md) and are exploring the
data or choosing covariates.

## Step 2: Explore the Data

### Check date ranges and available metrics

```python
from google.cloud import bigquery
client = bigquery.Client(project=PROJECT_ID)

# What's in the features table?
df = client.query(f"SELECT * FROM `{TABLE}` ORDER BY date LIMIT 5").to_dataframe()
print(f"Columns: {list(df.columns)}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
```

### Key explorations before modelling

1. **Revenue by day of week** — is there a strong weekly cycle?
2. **Paid vs organic split** — what share of sessions/revenue is paid?
3. **Holiday/seasonal patterns** — how extreme are BF/Christmas spikes?
4. **Around the intervention** — what changed? Traffic? Conversion? AOV?
5. **Correlation matrix** — which covariates correlate with the target?

### The "traffic vs conversion" diagnostic

The traffic-vs-conversion diagnostic is critical for covariate safety. Compare the intervention period to the week before:

```python
# If sessions barely changed but revenue jumped → promo lifted conversion/AOV
# This means sessions-based covariates are SAFE controls, unless you know the campaign bought
# some of the traffic: the total hides a small amount, so leave paid sessions out
promo = df[(df['date'] >= INTERVENTION_START) & (df['date'] <= INTERVENTION_END)]
pre_week = df[(df['date'] >= INTERVENTION_START - pd.Timedelta(days=7)) & (df['date'] < INTERVENTION_START)]
print(f"Pre-week: revenue={pre_week['revenue'].mean():.0f}, sessions={pre_week['sessions'].mean():.0f}")
print(f"Promo:    revenue={promo['revenue'].mean():.0f}, sessions={promo['sessions'].mean():.0f}")
```

## Step 3: Engineer Covariates

Covariate engineering is where most of the analytical value is added. Better covariates = tighter counterfactual
= narrower credible intervals = better chance of detecting the effect.

### The Covariate Safety Rule

**A covariate must NOT be affected by the intervention.** If the campaign drove paid traffic,
`paid_sessions` absorbs the effect and your estimate will be biased toward zero.

Safe controls for most campaign types:
- `organic_sessions` — organic demand is rarely affected by a delivery/price promo
- Calendar variables — day-of-week, holidays, payday cycles
- Weather (if available)

> **If you know the campaign moved a covariate, leave it out, whatever the percentages say.** They only find
> covariates to ask about. **Always test with and without the other suspect ones.** If removing a covariate raises the
> effect estimate by more than a fifth of its size (ignore the sign: from -6.7% to -0.2% is a rise), either the campaign moved it and it absorbs the effect, or
> it moved for another reason and removing it credits the campaign with sales it did not make. The
> numbers look the same. Leave it out only when you know the campaign moved it. Keep it when you know
> it moved for another reason. If nobody knows, report both estimates as a range. A contaminated `paid_sessions` covariate can turn a clear effect into
> an inconclusive one, and a wrongly dropped one can make a lift out of nothing.

### Covariate Engineering Recipes

#### 1. Split aggregate metrics
Don't use `sessions` as a single covariate. Split into `paid_sessions` and `organic_sessions`:
- Both are more informative than the aggregate (each correlates with revenue nearly as well as the total)
- Allows you to check if the intervention affected one channel but not the other

#### 2. Cyclical day-of-week encoding
Binary `is_weekend` misses that Sunday revenue differs from Saturday, and Tuesday is the
weakest day. Use sin/cos encoding to capture the full weekly cycle:

```python
df['sin_dow'] = np.sin(2 * np.pi * df['date'].dt.dayofweek / 7)
df['cos_dow'] = np.cos(2 * np.pi * df['date'].dt.dayofweek / 7)
```

> **Important — nseasons determines whether DoW covariates are needed:**
> - `nseasons=7`: captures day-of-week seasonality internally → DoW covariates are **redundant**
> - `nseasons=14` (recommended): captures biweekly patterns (payday cycles) but NOT 7-day weekly
>   patterns → explicit DoW covariate is **needed** (sin_dow or is_weekend)
>
> When using CausalPy or other models without built-in seasonality, always include DoW covariates.
>
> **Data requirements scale with nseasons.** The seasonal state vector has dimension s-1
> [Harvey, 1989], and the Kalman filter's exact diffuse initialization consumes d ≈ s
> observations before the likelihood can even be evaluated [Koopman, 1997; Durbin & Koopman, 2012].
> Practical minimum: at least 2 complete cycles of the seasonal period to distinguish seasonality
> from noise [Hyndman & Kostenko, 2007]. This means nseasons=7 needs ≥14 pre-period days
> (absolute minimum), while nseasons=14 needs ≥28. For reliable estimation under noisy data,
> use 3-5× nseasons (i.e., 42-70 days for nseasons=14).

#### 3. Holiday intensity (not binary flags)
Holiday intensity encoding is one of the most important lessons. Binary flags like `winter_sale_flag` treat all
sale days equally, but Black Friday revenue can be 5x a regular sale day. The model
sees a massive unexplained residual, which inflates variance estimates and widens ALL
credible intervals — including for your promo period.

Use a continuous Gaussian bell curve peaking at Black Friday (~27 days before Christmas):

```python
def christmas_proximity(date_series):
    """Multi-modal retail holiday intensity. Components:
    1. Black Friday sharp spike (~27 days before Christmas)
    2. BF weekend/Cyber Monday
    3. Pre-BF ramp (~35 days before)
    4. Gift shopping peak (~7 days before Christmas)
    5. Mid-December elevated baseline
    6. Boxing Day / winter sale
    """
    result = pd.Series(0.0, index=date_series.index)
    for year in date_series.dt.year.unique():
        xmas = pd.Timestamp(f"{year}-12-25")
        for idx in date_series.index:
            d = (xmas - date_series.loc[idx]).days
            intensity = 0.0
            if 20 <= d <= 35: intensity += np.exp(-0.5 * ((d - 27) / 3) ** 2)       # BF spike
            if 22 <= d <= 28: intensity += 0.6 * np.exp(-0.5 * ((d - 25) / 2) ** 2)  # BF weekend
            if 28 <= d <= 42: intensity += 0.4 * np.exp(-0.5 * ((d - 33) / 5) ** 2)  # Pre-BF ramp
            if 0 <= d <= 15: intensity += 0.7 * np.exp(-0.5 * ((d - 7) / 4) ** 2)    # Gift shopping
            if 10 <= d <= 22: intensity += 0.3                                         # Mid-Dec baseline
            if -10 <= d < 0: intensity += 0.3 * np.exp(-0.5 * ((d + 2) / 3) ** 2)    # Boxing Day
            result.loc[idx] = max(result.loc[idx], min(intensity, 1.0))
    return result
```

This multi-peak version tracks seasonal retail revenue much better than a single Gaussian.

#### 4. Interaction terms
Combine factors that amplify each other:
```python
df['payday_x_weekend'] = df['payday_window_flag'] * df['is_weekend']
```

#### 5. Paid share as media intensity signal
```python
df['paid_share'] = df['paid_sessions'] / (df['paid_sessions'] + df['organic_sessions'])
```
Low standalone correlation (~0.14) but can be useful in combination. A negative coefficient
often means organic visitors convert better (higher revenue per organic session).

### Recommended covariate audit

> **Combined audit:** Each covariate gets a single recommendation based on both its predictive
> value (correlation with revenue) and its intervention safety (did it change during the promo?).
> `YES` = include. `CAUTION` = test with and without. `SKIP` = don't include.
>
> **Critical:** The baseline for contamination must be the **last 7 days of the pre-period**,
> not the full pre-period mean. Using the full pre-period mean will flag *every* covariate as
> contaminated because the promo naturally lifts all correlated metrics. The last-week baseline
> controls for seasonality and isolates whether the covariate changed *independently* of the
> general uplift. Calendar-based covariates (holidays, weekends, paydays) are always safe
> regardless of their % change — they're deterministic. Treatment indicators (treatment_flag,
> intervention_flag) must be excluded entirely — they define the treatment, not predict it.

```python
# Combined covariate audit: checks BOTH correlation AND intervention safety
pre_all = df[df['date'] < INTERVENTION_START]
pre_week = df[(df['date'] >= INTERVENTION_START - pd.Timedelta(days=7)) & (df['date'] < INTERVENTION_START)]
promo = df[(df['date'] >= INTERVENTION_START) & (df['date'] <= INTERVENTION_END)]

CALENDAR_COVS = ['holiday_flag', 'payday_window_flag', 'kcp_period_flag',
                 'winter_sale_flag', 'is_weekend', 'payday_x_weekend', 'xmas_intensity']
EXOGENOUS_COVS = ['temp_avg', 'precipitation_mm']

for col in COVARIATES:
    corr = pre_all[col].corr(pre_all[TARGET])
    pre_val = pre_week[col].mean()
    promo_val = promo[col].mean()
    change = (promo_val / pre_val - 1) if pre_val != 0 else float('nan')

    if col in CALENDAR_COVS:
        safety = "SAFE (calendar)"
    elif col in EXOGENOUS_COVS:
        safety = "SAFE (exogenous)"
    elif abs(change) < 0.10:
        safety = "SAFE (<10% change, unless you know the campaign moved it)"
    else:
        safety = f"INVESTIGATE ({change:+.0%} change)"

    include = "YES" if corr > 0.05 and "SAFE" in safety else "CAUTION" if "INVESTIGATE" in safety else "SKIP"

    print(f"{col:30s}  r={corr:+.3f}  promo_change={change:+.1%}  {safety:25s}  → {include}")
```

Drop covariates that are constant in the pre-period, have >50% missing, or that receive
a `SKIP` recommendation. Drop any covariate you know the campaign moved, even one marked `YES`. Sale
flags are the exception: set them to zero during the campaign and keep them in the history. Test `CAUTION`
covariates by running the model with and without them, then ask why they moved (see the box above).
