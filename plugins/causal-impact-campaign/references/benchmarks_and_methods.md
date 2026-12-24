# Reference: Benchmarks, Method Selection, and Sensitivity

**Read this when:** you are choosing covariates, methods or a pre-period start date (Steps 3 to 5).

- **Covariate benchmarks:** organic_sessions is usually the safest control; paid_sessions requires a contamination check
- **Short campaigns:** RDiT is the lead method for campaigns under 14 days; also show conformal CIs
- **Pre-period sensitivity:** test a post-Christmas start (Jan 6) against the full history
- **Masking vs truncating:** check that masked days reach the model as missing; always verify temporal scope
- **Leave-one-out:** More covariates is not always better; test by dropping each one
- **Many fits:** [cloud_run.md](cloud_run.md) runs them on Cloud Run Jobs

## Covariate Correlation Benchmarks

What one daily retail series looked like. Always compute correlations on your own data.

| Covariate | Correlation with revenue | Notes |
|---|---|---|
| paid_sessions | Strong | Check intervention safety |
| organic_sessions | Strong | Usually the safest control |
| xmas_intensity | Strong | Multi-modal v2 (BF spike + gift shopping + Boxing Day) |
| kcp_period_flag | Moderate | Key consumption period |
| payday_window_flag | Weak | 25th-3rd spending window |
| holiday_flag | Weak | Named public holidays |
| paid_share | Weak | Media intensity ratio |
| payday_x_weekend | Weak | Interaction term |
| sin_dow / cos_dow | Near zero | Low standalone but captures weekly cycle |
| winter_sale_flag | Near zero | Binary flag inadequate for retail peaks |

## Method Selection for Short Campaigns

| Method | Behaviour on short campaigns |
|---|---|
| **BSTS (tfcausalimpact)** | Daily variance can drown out short effects |
| **CausalPy (PyMC)** | Useful check on direction; same significance challenge |
| **RDiT** | Local boundary comparison avoids global variance |
| **Conformal CI** | Distribution-free, no model specification |

**Key insight:** For campaigns under 14 days, RDiT should be the lead method.

**Conformal intervals** should always be run alongside Bayesian CIs. Use:
`np.quantile(np.abs(residuals), 0.95)`.

**Fourier seasonality (k=1..4):** Requires 2+ full annual cycles. Don't add unless pre-period
spans 2+ years.

## Pre-period Start Date Sensitivity

Run the same spec from several start dates and compare interval width and estimate: full history,
after Christmas (Jan 6), after the winter sale, and spring onward. A later start often narrows the
interval.

**Warning:** Very short pre-periods (< 60 days) produce overconfident results.

### Advanced: Masking high-variance periods

Compare no mask, a narrow mask (Black Friday to Jan 5, every year) and a wide mask (Nov-Jan, every
year). Before reading any result, confirm that masked days reach the model as **missing**, not zero
(`scripts/prepare_model_data.py`). Figures that used to appear here were computed on zero-filled
data and have been removed.

**Temporal scope verification:** Always count how many seasonal instances exist and verify
ALL are handled. Label specs precisely: "masks Christmas [year] + [year] (both years)."

```python
# Verify temporal scope
for event_name, month_start, month_end in [('Christmas/winter', 11, 1)]:
    instances = []
    for year in df.index.year.unique():
        mask = (df.index >= f'{year}-{month_start:02d}-01') & (df.index <= f'{year+1}-{month_end:02d}-31')
        if mask.any():
            instances.append(year)
    print(f"{event_name}: {len(instances)} instances in data ({instances})")
```

## Leave-One-Out Covariate Sensitivity

Drop one covariate at a time and record the estimate and p-value. A covariate whose removal
improves the fit is noise; one whose removal collapses the result is carrying the model.

**Key insight:** More covariates is not always better. With nseasons=7, day-of-week terms are
redundant.

## Cloud Run for Batch BSTS Runs

See [cloud_run.md](cloud_run.md). Pass the spec key and data location to each task.
