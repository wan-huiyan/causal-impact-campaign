# Code Templates for Causal Impact Campaign Analysis

**Read this when:** you want copyable code for loading data, fitting, validating or building the explorer.

## Table of Contents
1. [Data Loading (BigQuery + GA4)](#1-data-loading)
2. [Covariate Engineering](#2-covariate-engineering)
3. [tfcausalimpact Analysis](#3-tfcausalimpact)
4. [CausalPy Analysis](#4-causalpy)
5. [Validation Suite](#5-validation-suite)
6. [Sensitivity Analysis](#6-sensitivity-analysis)
7. [Scorecard](#7-scorecard)
8. [Findings Document Template](#8-findings-template)
9. [Interactive HTML Explorer](#9-interactive-html-explorer)

---

## 1. Data Loading

```python
from google.cloud import bigquery
import pandas as pd
import numpy as np

PROJECT_ID = "your-project"
client = bigquery.Client(project=PROJECT_ID)

# Load features + calendar
query = """
SELECT t.*, c.* EXCEPT(date)
FROM `{project}.{dataset}.features` t
LEFT JOIN `{project}.{dataset}.dim_calendar` c ON t.date = c.date
ORDER BY t.date
"""
df = client.query(query.format(project=PROJECT_ID, dataset=DATASET)).to_dataframe()
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)
```

### Calendar Table SQL (BigQuery)

```sql
CREATE OR REPLACE TABLE `project.dataset.dim_calendar` AS
WITH date_spine AS (
  SELECT day AS date
  FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2024-01-01', DATE '2026-12-31')) AS day
),
holiday_logic AS (
  SELECT date,
    EXTRACT(YEAR FROM date) AS year,
    -- Easter Sunday (anonymous Gregorian algorithm)
    DATE_ADD(DATE(EXTRACT(YEAR FROM date), 3, 22),
      INTERVAL (MOD(19 * MOD(EXTRACT(YEAR FROM date), 19) + 24, 30)
        + MOD(2 * MOD(EXTRACT(YEAR FROM date), 4) + 4 * MOD(EXTRACT(YEAR FROM date), 7)
        + 6 * MOD(19 * MOD(EXTRACT(YEAR FROM date), 19) + 24, 30) + 5, 7)) DAY
    ) AS easter_sunday,
    -- Black Friday
    DATE_ADD(DATE(EXTRACT(YEAR FROM date), 11, 1), INTERVAL (
      CASE WHEN EXTRACT(DAYOFWEEK FROM DATE(EXTRACT(YEAR FROM date), 11, 1)) <= 5
        THEN 5 - EXTRACT(DAYOFWEEK FROM DATE(EXTRACT(YEAR FROM date), 11, 1)) + 21
        ELSE 5 - EXTRACT(DAYOFWEEK FROM DATE(EXTRACT(YEAR FROM date), 11, 1)) + 28
      END) DAY) AS black_friday
  FROM date_spine
)
SELECT
  date,
  EXTRACT(DAYOFWEEK FROM date) AS day_of_week,
  CASE WHEN EXTRACT(DAYOFWEEK FROM date) IN (1, 7) THEN 1 ELSE 0 END AS is_weekend,
  CASE WHEN EXTRACT(DAY FROM date) IN (25,26,27,28,29,30,31,1,2,3) THEN 1 ELSE 0 END AS payday_window_flag,
  -- Add holiday_name, kcp_period_flag, etc. per client
FROM holiday_logic
```

### GA4 Features Table SQL

```sql
CREATE OR REPLACE TABLE `project.dataset.features` AS
WITH base AS (
  SELECT
    PARSE_DATE('%Y%m%d', event_date) AS date,
    event_name,
    CONCAT(user_pseudo_id,
      CAST((SELECT value.int_value FROM UNNEST(event_params) WHERE key = 'ga_session_id') AS STRING)
    ) AS session_id,
    ecommerce.transaction_id,
    ecommerce.purchase_revenue,
    -- Session traffic source (last click)
    LOWER(IF(session_traffic_source_last_click.google_ads_campaign.account_name IS NOT NULL,
      'google', session_traffic_source_last_click.manual_campaign.source)) AS traffic_source,
    LOWER(IF(session_traffic_source_last_click.google_ads_campaign.account_name IS NOT NULL,
      'cpc', session_traffic_source_last_click.manual_campaign.medium)) AS traffic_medium
  FROM `project.analytics_XXXXXXX.events_*`
  WHERE _TABLE_SUFFIX BETWEEN '{start}' AND '{end}'
    AND privacy_info.analytics_storage = 'Yes'
    AND event_name IN ('purchase', 'session_start')
),
enriched AS (
  SELECT *,
    CASE
      WHEN REGEXP_CONTAINS(LOWER(COALESCE(traffic_medium, '')), 'paid|cpc|ppc|display') THEN 'paid'
      ELSE 'organic'
    END AS channel_group
  FROM base
)
SELECT
  date,
  ROUND(SUM(CASE WHEN event_name = 'purchase' THEN COALESCE(purchase_revenue, 0) ELSE 0 END), 2) AS revenue,
  COUNT(DISTINCT CASE WHEN event_name = 'purchase' THEN transaction_id END) AS transactions,
  COUNT(DISTINCT session_id) AS sessions,
  COUNT(DISTINCT CASE WHEN channel_group = 'paid' THEN session_id END) AS paid_sessions,
  COUNT(DISTINCT CASE WHEN channel_group = 'organic' THEN session_id END) AS organic_sessions,
  SUM(CASE WHEN event_name = 'purchase' AND channel_group = 'paid' THEN COALESCE(purchase_revenue, 0) ELSE 0 END) AS paid_revenue,
  SUM(CASE WHEN event_name = 'purchase' AND channel_group = 'organic' THEN COALESCE(purchase_revenue, 0) ELSE 0 END) AS organic_revenue
FROM enriched
GROUP BY 1
```

---

## 2. Covariate Engineering

```python
# Cyclical day-of-week
df['dow'] = df['date'].dt.dayofweek
df['sin_dow'] = np.sin(2 * np.pi * df['dow'] / 7)
df['cos_dow'] = np.cos(2 * np.pi * df['dow'] / 7)

# Christmas intensity (continuous Gaussian bell)
def christmas_proximity(dates):
    result = pd.Series(0.0, index=dates if isinstance(dates, pd.DatetimeIndex) else dates.index)
    bf_peak = 27
    for year in (dates.year if isinstance(dates, pd.DatetimeIndex) else dates.dt.year).unique():
        xmas = pd.Timestamp(f"{year}-12-25")
        for idx in (dates if isinstance(dates, pd.DatetimeIndex) else dates):
            d = (xmas - idx).days
            if 0 <= d <= 45:
                sigma = 12 if d >= bf_peak else 8
                result.loc[idx] = max(result.loc[idx], np.exp(-0.5 * ((d - bf_peak) / sigma) ** 2))
            elif -10 <= d < 0:
                result.loc[idx] = max(result.loc[idx], np.exp(-0.5 * ((-d) / 4) ** 2) * 0.5)
    return result

df['xmas_intensity'] = christmas_proximity(df['date'])

# Holiday flag
df['holiday_flag'] = (df['holiday_name'].notna()).astype(int)

# Paid share ratio
df['paid_share'] = df['paid_sessions'] / (df['paid_sessions'] + df['organic_sessions'])

# Interaction
df['payday_x_weekend'] = df['payday_window_flag'] * df['is_weekend']
```

### Data preparation function

The code is in `scripts/prepare_model_data.py` (tested). Put that folder on `sys.path`, or copy the
file next to your analysis.

```python
from prepare_model_data import prepare_model_data

data = prepare_model_data(df, "date", "revenue", COVARIATES, BINARY_COVARIATES)
assert data.loc[MASKED_DAYS, "revenue"].isna().all()  # masked days must be missing, not 0
```

A day that is absent from `df` keeps a **missing** target; covariates are interpolated. Pass
`missing_day_means_zero=True` only when an absent row really means nothing was sold. An earlier
version of this function always wrote 0, which turns masked days into fake zero-revenue days
(see `proof/date-mask/` in the repo): re-check any masked result produced with it.

For a regression (CausalPy, scikit-learn), drop the missing days first:
`data.dropna(subset=["revenue"])`.

---

## 3. tfcausalimpact

```python
# Requires: pip install tfcausalimpact (numpy<2)
import tensorflow as tf
np.random.seed(42)
tf.random.set_seed(42)
from causalimpact import CausalImpact

MODEL_ARGS = {"nseasons": 7, "standardize": True, "fit_method": "vi"}

ci = CausalImpact(data[required_cols], pre_period, promo_window, model_args=MODEL_ARGS)

# Extract key metrics
s = ci.summary_data
print(f"Cumulative effect: ${s.loc['abs_effect', 'cumulative']:,.0f}")
print(f"95% CI: [${s.loc['abs_effect_lower', 'cumulative']:,.0f}, ${s.loc['abs_effect_upper', 'cumulative']:,.0f}]")
print(f"Relative effect: {s.loc['rel_effect', 'average']:.1%}")
print(f"p-value (one tail): {ci.p_value:.4f}, two-sided: {min(1, 2 * ci.p_value):.4f}")
```

---

## 4. CausalPy

```python
# Requires: pip install causalpy (numpy>=2)
# MUST run in a separate script from tfcausalimpact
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
            "cores": 1,  # REQUIRED on macOS
        }
    ),
)
result.summary()
fig, axes = result.plot()
```

---

## 5. Validation Suite

```python
def extract_metrics(ci, label):
    s = ci.summary_data
    return {
        "label": label,
        "abs_effect_cum": float(s.loc["abs_effect", "cumulative"]),
        "rel_effect": float(s.loc["rel_effect", "average"]),
        "p_value": float(ci.p_value),
    }

def backtest_metrics(ci, actual_post):
    inf = ci.inferences.loc[actual_post.index]
    pred = inf["post_preds_means"].astype(float)
    lower, upper = inf["post_preds_lower"].astype(float), inf["post_preds_upper"].astype(float)
    err = actual_post.astype(float) - pred
    return {
        "wape": float(np.abs(err).sum() / actual_post.abs().sum()) if actual_post.abs().sum() else np.nan,
        "rmse": float(np.sqrt(np.mean(err**2))),
        "coverage_95": float(((actual_post >= lower) & (actual_post <= upper)).mean()),
    }

# Rolling backtests
HORIZON = promo_days
candidates = []
ps = pre_dates[-1] - pd.Timedelta(days=HORIZON)
while ps >= pre_dates[0] + pd.Timedelta(days=MIN_TRAIN) and len(candidates) < MAX_WINDOWS:
    candidates.append(ps)
    ps -= pd.Timedelta(days=STEP)

for ps in candidates:
    pe = ps + pd.Timedelta(days=HORIZON - 1)
    bt_pre = [data.index.min().strftime("%Y-%m-%d"), (ps - pd.Timedelta(days=1)).strftime("%Y-%m-%d")]
    bt_post = [ps.strftime("%Y-%m-%d"), pe.strftime("%Y-%m-%d")]
    ci = CausalImpact(data[cols], bt_pre, bt_post, model_args=MODEL_ARGS)
    # ... extract metrics ...

# Placebo test
placebo_rank = (placebo_effects < real_effect).mean()
```

---

## 6. Sensitivity Analysis

The covariate decision holds in every set: take a covariate the campaign moved out of all of them, and add one you decided
to keep to all of them. The same goes for anything computed from it, such as `paid_share` from paid sessions. Vary only the
others. Otherwise half the sets undo the decision, and their agreement means nothing.

```python
SENSITIVITY_SPECS = {
    "full_model": COVARIATES,
    "organic_only": ["organic_sessions"],
    "organic_plus_calendar": ["organic_sessions", "sin_dow", "cos_dow", "payday_window_flag", "holiday_flag"],
    "organic_plus_xmas": ["organic_sessions", "sin_dow", "cos_dow", "xmas_intensity", "kcp_period_flag"],
    # the next two only if paid sessions stay in. For the last one, give prepare_model_data COVARIATES + ["paid_share"]
    # and leave COVARIATES itself as it is, or the column is in there twice
    "paid_organic_split": ["organic_sessions", "paid_sessions", "sin_dow", "cos_dow"],
    "kitchen_sink": COVARIATES + ["paid_share"],
}

for name, covars in SENSITIVITY_SPECS.items():
    ci = CausalImpact(data[[TARGET] + covars], pre_period, promo_window, model_args=MODEL_ARGS)
    row = extract_metrics(ci, name)
```

---

## 7. Scorecard

```python
scorecard = {
    "Median backtest WAPE <= 15%": (bt_ok["wape"].median() <= 0.15, f"{bt_ok['wape'].median():.2%}"),
    "Mean 95% coverage >= 80%": (bt_ok["coverage_95"].mean() >= 0.80, f"{bt_ok['coverage_95'].mean():.2%}"),
    "Placebo rank >= 90th %ile": (placebo_rank >= 0.90, f"{placebo_rank:.0%}"),
    "All specs same direction": (pos_share >= (n_ok-1)/n_ok, f"{pos_share:.0%}"),
    "two-sided p <= 0.10": (min(1, 2 * ci.p_value) <= 0.10, f"{min(1, 2 * ci.p_value):.3f}"),
}
```

---

## 8. Findings Template

See [deliverables.md](deliverables.md), Step 7, for the document structure. The findings markdown should include:
- Executive summary with headline table
- Data sources and windows
- Methodology (accessible to non-technical)
- Results from both methods
- Validation scorecard
- Honest interpretation
- Client narrative paragraph
- Recommendations
- File reference
- Technical notes (deps, auth, config)

---

## 9. Interactive HTML Explorer

### Export counterfactual data for embedding

```python
# After running CausalImpact — export daily predictions for the interactive chart
inf = ci.inferences
export_df = pd.DataFrame({
    'date': inf.index.strftime('%Y-%m-%d'),
    'observed': inf['response'].round(0).astype(int),
    'predicted': inf['preds'].round(0).astype(int),
    'ci_lower': inf['preds_lower'].round(0).astype(int),
    'ci_upper': inf['preds_upper'].round(0).astype(int)
})
# Filter to ~2 weeks before intervention through end of post-period
mask = (export_df['date'] >= PRE_CHART_START) & (export_df['date'] <= POST_END)
export_df[mask].to_csv('counterfactual_data.csv', index=False)

# Convert to JSON for embedding in HTML
import json
chart_data = {
    'dates': export_df[mask]['date'].tolist(),
    'observed': export_df[mask]['observed'].tolist(),
    'predicted': export_df[mask]['predicted'].tolist(),
    'ciUpper': export_df[mask]['ci_upper'].tolist(),
    'ciLower': export_df[mask]['ci_lower'].tolist()
}
print(json.dumps(chart_data, indent=2))
```

### Build the spec data object

```python
# After running all sensitivity specs — build JSON for the spec selector
import json

spec_data = {}
for name, result in sensitivity_results.items():
    s = result['ci'].summary_data
    spec_data[name] = {
        'name': result['label'],
        'effect': int(s.loc['abs_effect', 'cumulative']),
        'daily': int(s.loc['abs_effect', 'average']),
        'relative': round(s.loc['rel_effect', 'average'] * 100, 1),
        'pval': round(min(1, 2 * result['ci'].p_value), 3),  # two-sided
        # p_value is the smaller tail, so the sign of the effect says which side it is
        'probPos': round(100 * (1 - result['ci'].p_value if s.loc['abs_effect', 'cumulative'] > 0
                                else result['ci'].p_value), 1),
        'ciLow': int(s.loc['abs_effect_lower', 'cumulative']),
        'ciHigh': int(s.loc['abs_effect_upper', 'cumulative']),
        'sig': min(1, 2 * result['ci'].p_value) < 0.05,
        'sigLabel': f"p = {min(1, 2 * result['ci'].p_value):.3f}",
        'preStart': result.get('pre_start', 'Oct 2024'),
        'note': result.get('note', '')
    }

print(json.dumps(spec_data, indent=2))
```

### Interactive HTML structure

The interactive explorer is a single self-contained HTML file with 5 sections:

```
client_interactive.html
├── <head>
│   ├── Google Fonts (Fraunces + DM Sans) — CDN
│   ├── Plotly.js v2.35+ — CDN
│   └── <style> — CSS design system (reuse from static report)
├── <body>
│   ├── Hero (headline metrics + spec dropdown selector)
│   ├── Section 1: Counterfactual chart (Plotly div, zoom/hover/pan)
│   ├── Section 2: Method comparison (4 clickable cards + horizontal bar chart with CI error bars)
│   ├── Section 3: Effect decomposition (CR/Txns/Rev/AOV cards with animated probability bars)
│   ├── Section 4: Channel & Persistence (tabbed: persistence bars + channel bars)
│   ├── Section 5: Validation scorecard (table with pass/borderline/fail)
│   └── Footer
└── <script>
    ├── const DATA = { specs: {...}, methods: {...}, timeseries: {...} }
    ├── updateSpec() — triggered by dropdown change, updates all metrics
    ├── renderCounterfactualChart() — Plotly time series with CI band
    ├── selectMethod(key) — highlights card, updates bar chart
    ├── renderMethodChart() — horizontal bars with error bars + zero line
    ├── renderPersistenceChart() — bar chart: during vs after promo
    ├── renderChannelChart() — bar chart: paid vs organic uplift
    ├── switchTab(tab) — toggles persistence/channel views
    └── IntersectionObserver — scroll-triggered fade-in animations
```

**Key Plotly.js patterns:**

```javascript
// Counterfactual chart with CI band
const traces = [
  // CI band (filled area)
  {
    x: dates.concat([...dates].reverse()),
    y: ciUpper.concat([...ciLower].reverse()),
    fill: 'toself',
    fillcolor: 'rgba(26, 95, 122, 0.08)',
    line: { color: 'transparent' },
    name: '95% CI',
    hoverinfo: 'skip'
  },
  // Predicted (dashed)
  {
    x: dates, y: predicted,
    mode: 'lines',
    line: { color: '#1a5f7a', width: 2, dash: 'dash' },
    name: 'Counterfactual',
    hovertemplate: '%{x}<br>Predicted: $%{y:,.0f}<extra></extra>'
  },
  // Observed (solid)
  {
    x: dates, y: observed,
    mode: 'lines+markers',
    line: { color: '#0a1628', width: 2.5 },
    name: 'Observed',
    hovertemplate: '%{x}<br>Observed: $%{y:,.0f}<extra></extra>'
  }
];

// Method comparison (horizontal bar with error bars)
const methodTrace = {
  x: effectValues,
  y: methodNames,
  type: 'bar',
  orientation: 'h',
  marker: { color: colors },
  error_x: {
    type: 'data',
    symmetric: false,
    array: errorHigh,   // ciHigh - effect
    arrayminus: errorLow // effect - ciLow
  }
};
// Add zero-effect line as a shape
```

**Spec selector pattern:**

```javascript
// Dropdown triggers metric updates with fade animation
document.getElementById('specSelect').addEventListener('change', () => {
  const spec = DATA.specs[this.value];
  document.getElementById('heroUplift').innerHTML = '$' + Math.round(spec.effect / 1000) + 'K';
  document.getElementById('metricRelative').textContent = '+' + spec.relative + '%';
  // ... update all metric cards
  // Animate
  document.querySelectorAll('.metric-card .value').forEach(el => {
    el.style.opacity = '0.3';
    setTimeout(() => el.style.opacity = '1', 50);
  });
});
```

**Design system (CSS variables to reuse from static report):**

```css
:root {
  --ink: #0a1628;          /* dark navy */
  --ink-light: #3a4a6b;
  --ink-muted: #7a8ba8;
  --surface: #f6f4f0;      /* warm beige background */
  --paper: #fdfcfa;        /* card background */
  --accent: #1a5f7a;       /* teal */
  --accent-deep: #0e3d52;
  --highlight: #d4a853;    /* gold */
  --positive: #2d8a6e;     /* green (pass) */
  --caution: #c27a3a;      /* orange (borderline) */
  --negative: #b54a4a;     /* red (fail) */
  --font-display: 'Fraunces', Georgia, serif;
  --font-body: 'DM Sans', -apple-system, sans-serif;
}
```
