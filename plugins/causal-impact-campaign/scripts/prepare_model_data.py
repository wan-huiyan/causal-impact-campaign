"""Turn a daily table into model input. Needs pandas."""
import pandas as pd


def prepare_model_data(df, date_col, target_col, covariates, binary_covariates=None,
                       missing_day_means_zero=False):
    """Index by day and fill the gaps in the covariates.

    A day that is absent from `df` (a date mask, a tracking outage) keeps a missing
    target. Pass missing_day_means_zero=True only when an absent row really means
    nothing was sold that day: on masked days it feeds the model fake zeros.
    """
    binary_covariates = binary_covariates or []
    data = df.copy()
    data[date_col] = pd.to_datetime(data[date_col])
    data = data.sort_values(date_col).set_index(date_col)
    keep = [target_col] + [c for c in covariates if c in data.columns]
    data = data[keep].apply(pd.to_numeric, errors="coerce")
    full_idx = pd.date_range(data.index.min(), data.index.max(), freq="D")
    absent = ~full_idx.isin(data.index)
    data = data.reindex(full_idx)
    if missing_day_means_zero:
        data.loc[absent, target_col] = 0
    continuous = [c for c in covariates if c not in binary_covariates and c in data.columns]
    binary = [c for c in covariates if c in binary_covariates and c in data.columns]
    if continuous:
        data[continuous] = data[continuous].interpolate(method="linear", limit_direction="both").bfill().ffill().fillna(0)
    if binary:
        data[binary] = data[binary].fillna(0).clip(0, 1).round().astype(int)
    return data
