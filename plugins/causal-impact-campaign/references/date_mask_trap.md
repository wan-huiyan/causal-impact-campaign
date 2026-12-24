# The date-mask trap: case study and verification recipe

**Read this when:** you drop, mask or filter any days out of the history, or you inherit a pipeline that does.

## The Data-Prep Zero-Injection Trap (Case Study + Verification Recipe)

**Context:** A "mask" step in a causal impact pipeline is supposed to remove high-variance periods
(Christmas, Black Friday) from the model fit so credible intervals aren't inflated. If the mask
is implemented naively, it may silently fail in a way that LOOKS correct but distorts every
downstream method.

**The bug class (generalisable):**

```python
# Step 1: "Mask" function correctly drops rows
def apply_date_mask(df, d_col, mask_mode):
    if mask_mode == "mask_nov_jan":
        in_mask = ((df[d_col].dt.month == 11) |
                   (df[d_col].dt.month == 12) |
                   ((df[d_col].dt.month == 1) & (df[d_col].dt.day <= 5)))
        return df[~in_mask].reset_index(drop=True)   # ← crops as expected

# Step 2: prep_df rebuilds a continuous index and fills the gaps
def prep_df(df, d_col, y_col, x_cols, ...):
    d = df.set_index(d_col).sort_index()
    idx = pd.date_range(d.index.min(), d.index.max(), freq="D")
    d = d.reindex(idx)                               # ← REINSERTS MASKED DATES AS NaN
    d[y_col] = d[y_col].fillna(0)                    # ← REVENUE = 0 for masked days
    d[x_num] = (d[x_num]
                  .interpolate(method="linear", ...)
                  .bfill().ffill().fillna(0))        # ← COVARIATES INTERPOLATED
    return d

# Step 3: All methods dispatch from the same prepped dataframe
d = prep_df(df, ...)       # zero-injected here
run_bsts(d, ...)           # sees 66 days/year of fake $0 + interpolated covariates
run_prophet(d, ...)        # same
run_causalpy(d, ...)       # same
```

**What the model actually sees** (illustrative numbers):

```
2024-10-31   sales=5,020   trend=30.3   ← last real day
2024-11-01   sales=    0   trend=30.6   ← reinserted: sales=0, trend interpolated
2024-12-25   sales=    0   trend=48.1   ← still 0 in the training data
2025-01-05   sales=    0   trend=51.6   ← last masked day
2025-01-06   sales=5,110   trend=51.9   ← real again
```

**How large can it be?** On synthetic data with no campaign effect, masking November to January and
zero-filling the gap gave a median estimated lift of about +30% in a plain regression; leaving the
days missing gave 0%. Script and output: `proof/date-mask/` in this repo.

**Fixed in the template.** `scripts/prepare_model_data.py` now leaves a day that is absent from the
input with a missing target. Pass `missing_day_means_zero=True` only if an absent row really means
nothing was sold. An earlier version of the template in [code_templates.md](code_templates.md) zero-filled
by default: re-check results produced with it.

**Consequences:**

1. **Spurious covariate→target learning.** The model learns "when Fourier/Trends indicate Nov-Dec,
   revenue is 0." This is a fake signal that biases the counterfactual for EVERY post-treatment
   prediction.
2. **Inflated pre-period posterior variance.** The model sees revenue swing from its normal level to
   0 and back twice per year, widening credible intervals dramatically.
3. **Permutation test amplification.** Shuffled placebo treatments inherit the distorted fit, so
   fake dates can show effects several times larger than the real one.
4. **False positive rate inflation.** False-positive rates measured on zero-filled data say
   nothing about masking itself. Re-measure after the fix.

**Which methods are affected?**

The bug is at the **data-prep layer**, so every method that consumes the prepped dataframe is
affected, regardless of its internal architecture:

| Method | Affected? | What we know |
|---|---|---|
| Plain regression on covariates | **YES** | Shown on synthetic data: a fake lift of about +30% |
| BSTS (tfcausalimpact, variational) | **YES** — differently | Shown on synthetic data: the estimate moved little but the interval became many times wider, so a modest real effect would likely be missed (inferred from the width; no planted effect was run) |
| CausalPy LR (Bayesian regression) | **Expected** — not tested here | A linear fit, like the plain regression |
| Prophet | **Expected** — not tested here | Fits the zeros as real observations |
| Conformal VI | **Expected** — not tested here | BSTS backbone plus residual quantiles |
| **RDiT local linear** | **NO** (if bandwidth doesn't overlap mask) | Uses only a narrow window around the treatment date |

**RDiT is the only bug-independent baseline** when its bandwidth window doesn't overlap any masked
period. If your regression-type models (plain regression, CausalPy) agree on a large uplift while
RDiT finds almost none, check the prepared data: those models may share the same zero-filled input.

**The "HMC confirms VI" trap:** switching between variational inference and HMC sampling does NOT
fix this bug. Both samplers train on the same zero-injected dataframe. Apparent "independent
confirmation" via HMC is not independent at all — it only rules out sampler stochasticity, not
data-prep bugs.

**Verification recipe — always run this before trusting a mask mode:**

```python
# 1. Create synthetic data matching your pre-period window
import pandas as pd, numpy as np
dates = pd.date_range("2024-01-01", "2026-02-28", freq="D")
df = pd.DataFrame({
    "date": dates,
    "revenue": 10000 + 2000*np.sin(2*np.pi*np.arange(len(dates))/365),
    "trend":   50    + 20  *np.sin(2*np.pi*np.arange(len(dates))/365),
})

# 2. Apply your mask
masked = apply_date_mask(df, "date", "mask_nov_jan")
print(f"After apply_date_mask: {len(masked)} rows")   # should be ~66*years less

# 3. Apply prep_df
prepped = prep_df(masked, d_col="date", y_col="revenue", x_cols=["trend"])
print(f"After prep_df:         {len(prepped)} rows")  # if SAME as original = BUG

# 4. Inspect what the model actually receives
print(prepped.loc["2024-10-30":"2025-01-08"])
# If you see Nov-Dec rows with revenue=0 and interpolated covariates, the mask is
# not actually masking — it's zero-injecting. FIX REQUIRED.
```

**If you find this bug in your pipeline:**

- **Option A (what the template does):** Change `d[y_col] = d[y_col].fillna(0)` to leave NaN.
  tfcausalimpact 0.0.19 accepted a missing target in our synthetic test. A regression needs those rows dropped.
- **Option B (clean):** Segmented BSTS fit — split the pre-period into contiguous chunks, fit a
  separate BSTS per chunk, then combine counterfactuals for the post-period. Statistically clean
  but a significant refactor.
- **Option C (simplest):** Deprecate the mask mode entirely. Use only contiguous pre-period
  windows (e.g., "post-Xmas trimmed": Jan 6 → treatment date). This sidesteps the problem.
- **Option D (stopgap):** Rename the mode to `fill_nov_jan_zero` so the behaviour matches the
  name, and document prominently that it is not equivalent to removing those days.

**Client-communication rule:** never say "we masked Christmas out" if your implementation uses
the zero-injection pattern. The accurate description is "we excluded the Nov-Jan period from the
treatment comparison" — and if you know the implementation is affected, add a caveat or footnote.

**Meta-lesson:** When a function is named `mask_X` / `filter_X` / `drop_X` and is used upstream
of a model fit, ALWAYS trace the full pipeline through to where the model receives the data.
Check for: (a) reindex operations that reinsert removed dates, (b) fillna / interpolate calls
that populate gaps, (c) any continuous-frequency assumptions (daily, weekly) that force gap-filling.
A "mask" in the data-prep sense often becomes a "fill" at the model-input sense. Describe
mask behaviour by what the MODEL sees, not by what the intermediate dataframe looks like.
