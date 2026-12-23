# Key techniques explored

What was tried on a daily retail series. Figures are left out: the data and scripts are not in this
repo. Treat each row as something to test on your own data.

## What helped

| Technique | What it does |
|---|---|
| Covariate safety audit | Checks both correlation and whether the campaign could have moved the covariate |
| Trimming or masking high-variance periods | Can narrow intervals. Masked days must reach the model as missing, not zero (see [proof/date-mask](../proof/date-mask/)) |
| Multi-peak holiday intensity curve | Fits seasonal peaks better than a binary flag |
| RDiT (regression discontinuity in time) | Local boundary comparison for campaigns under 7 days |
| Conformal prediction intervals | Distribution-free intervals from pre-period residuals |
| Effect decomposition | Separate runs on sub-metrics show which one moved |
| Weather covariates | Outside the campaign's control |
| Rolling-placebo backtest | Fake windows on the recent pre-period |
| Specification grid | Sign and range across many defensible specs |
| Training-length-matched date-shuffled test | Separates a training-length effect from model behaviour |

## What did not help

| Technique | Lesson |
|---|---|
| Fourier annual seasonality | Needs 2 or more full annual cycles |
| sin/cos day-of-week terms with nseasons=7 | Redundant: the model already has a weekly cycle |
| CausalPy WeightedSumFitter | Wrong model class for single-unit interrupted time series |
| Brand search as a covariate | The campaign drives it |
| Comparing p-values in permutation tests | Inherits the model's inflation: compare effect sizes, on both tails |
| Long full pre-period | Structural breaks and regime changes get in |
| Masking with zero-filled days | The model learns that masked seasons sell nothing |
| Log target on short masked pre-periods | Can collapse to an effect near zero; filter those specs out |
| Rewriting the client story on a reviewer's theory | Run the cheap diagnostic first |
