# Reference: Environment & Dependency Gotchas

**Read this when:** installing or running the libraries, or when a model run errors.

- **numpy conflict:** tfcausalimpact (numpy<2) and CausalPy (numpy>=2) cannot coexist. Run in separate scripts.
- **CausalPy macOS:** Requires `cores=1` in sample_kwargs (multiprocessing fork issue).
- **CausalPy short windows:** the xarray `Dimension(s) 'draw', 'chain' do not exist` error is the v0.4+ `InferenceData` change, not the window length. The three fixes are below.
- **Weather API:** Open-Meteo, free, no key. Use `curl -sk` for corporate SSL proxies.
- **Python version:** Always use `python3 -m pip install` to avoid version mismatch.

## numpy version conflict (tfcausalimpact vs CausalPy)

These two packages **cannot coexist** in the same Python environment:

| Package | numpy | pandas | Notes |
|---|---|---|---|
| `tfcausalimpact` | < 2.0 | <= 2.2 | TensorFlow 2.16 needs numpy 1.x |
| `CausalPy` | >= 2.0 | >= 3.0 | PyMC/PyTensor needs numpy 2.x |

These pins move: `tfcausalimpact` 0.0.19 ran with numpy 2.4 and pandas 2.2 in December 2026. Check
what `pip` resolves before relying on the table.

**Workflow:** Run tfcausalimpact first (numpy<2), then `pip install "numpy>=2"`, then run
CausalPy in a separate script. Never import both in the same process.

## CausalPy on macOS

Requires `cores=1` in `sample_kwargs` — the default multiprocessing fork causes
`RuntimeError: An attempt has been made to start a new process before the current
process has finished its bootstrapping phase`. Fix:

```python
model=cp.pymc_models.LinearRegression(
    sample_kwargs={"random_seed": 42, "chains": 4, "draws": 2000, "tune": 1000, "cores": 1}
)
```

## CausalPy short treatment windows (< 7 days) — MISDIAGNOSIS, NOT A REAL BUG

**Status:** The "Dimension(s) 'draw', 'chain' do not exist" failure was misdiagnosed
in earlier versions of this skill. The actual cause is the v0.4+ `InferenceData`
API change, not the treatment window length. A 4-day intervention runs with a fixed wrapper.

**What to do instead:** make three changes in your wrapper:

1. unwrap the `InferenceData` object that CausalPy v0.4+ returns;
2. z-score covariates with the pre-period mean and standard deviation only;
3. stop the post window at its upper bound.

**Note (independent):** RDiT is still the strongest *significance-test* choice for
short campaigns (≤ 5 days) because the local-linear bandwidth narrows to roughly
the campaign duration, making it less sensitive to far-from-cutoff seasonality.
That's a method-selection point about statistical power, not a CausalPy bug.

## Weather data: Open-Meteo API

Best free source for daily weather covariates. No API key needed.

```bash
curl -sk "https://archive-api.open-meteo.com/v1/archive?latitude=YOUR_LAT&longitude=YOUR_LON&start_date=2024-10-01&end_date=2026-03-15&daily=temperature_2m_mean,precipitation_sum&timezone=YOUR_TIMEZONE"
```

For recent days not yet in the archive, backfill from the forecast API:
`https://api.open-meteo.com/v1/forecast` (same parameters).

**SSL note:** Corporate proxies may block the API. Use `curl -sk` to bypass.

## Python 3.12: `No module named 'distutils'`

In a new Python 3.12 environment, importing `tfcausalimpact` 0.0.19 (with
`tensorflow-probability` 0.25.0) failed with this error until `setuptools` was installed
(December 2026):

```bash
python3 -m pip install setuptools
```

## Python version mismatch

`pip3 install` may install to a different Python version's site-packages. Always use:
```bash
python3 -m pip install <package>
```
Verify with `python3 -m pip show <package> | grep Location`.
