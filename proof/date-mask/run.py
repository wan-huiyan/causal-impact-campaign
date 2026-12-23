#!/usr/bin/env python3
"""Show how a date mask can fake a campaign effect, and that keeping the days missing fixes it.

All data here is synthetic. The true campaign effect is set by this script, so we know the answer.

    python3 run.py > output.txt    # regression, 200 datasets (numpy, pandas); also writes chart.svg
    python3 run.py --bsts          # also tfcausalimpact (pip install tfcausalimpact)

Both write data.csv (dataset 1). --bsts writes output-bsts.txt.
"""
import argparse
import datetime as dt
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "plugins/causal-impact-campaign/scripts"))
from prepare_model_data import prepare_model_data  # noqa: E402

START, CAMPAIGN_START, CAMPAIGN_END = "2024-01-01", "2026-03-02", "2026-03-15"
MASKED_MONTHS = (11, 12, 1)  # November to January, before the campaign


def synthetic_sales(seed, lift=0.0):
    """Daily visits and sales. Sales are 5 x visits plus noise, times (1 + lift) during the campaign."""
    rng = random.Random(seed)
    rows = []
    for date in pd.date_range(START, CAMPAIGN_END, freq="D"):
        weekly = (1.00, 0.95, 0.95, 1.00, 1.05, 1.20, 1.15)[date.dayofweek]
        holiday = 1.5 if date.month in (11, 12) else 1.0
        visits = 1000 * weekly * holiday * (1 + rng.gauss(0, 0.08))
        sales = 5 * visits + rng.gauss(0, 300)
        if date >= pd.Timestamp(CAMPAIGN_START):
            sales *= 1 + lift
        rows.append((date, round(visits), round(sales)))
    return pd.DataFrame(rows, columns=["date", "visits", "sales"])


def apply_mask(df):
    """Drop the masked months before the campaign. This is the step that looks correct."""
    before = df["date"] < pd.Timestamp(CAMPAIGN_START)
    return df[~(before & df["date"].dt.month.isin(MASKED_MONTHS))]


PREPS = {
    "no mask": lambda df: prepare_model_data(df, "date", "sales", ["visits"]),
    "mask, days zero-filled": lambda df: prepare_model_data(
        apply_mask(df), "date", "sales", ["visits"], missing_day_means_zero=True),
    "mask, days left missing": lambda df: prepare_model_data(apply_mask(df), "date", "sales", ["visits"]),
}


def regression_effect(data):
    """Fit sales on visits and day of week before the campaign, predict it, compare. Returns (lift, predicted)."""
    x = np.column_stack([np.ones(len(data)), data["visits"]] + [data.index.dayofweek == d for d in range(1, 7)])
    x = x.astype(float)
    y = data["sales"].to_numpy(dtype=float)
    pre = np.asarray(data.index < CAMPAIGN_START) & ~np.isnan(y)
    post = np.asarray(data.index >= CAMPAIGN_START)
    coef = np.linalg.lstsq(x[pre], y[pre], rcond=None)[0]
    predicted = x[post] @ coef
    return y[post].sum() / predicted.sum() - 1, predicted


def regression_report(n_datasets=200):
    print("SYNTHETIC DATA. Regression of sales on visits and day of week.")
    print(f"{n_datasets} datasets per row, seeds 1 to {n_datasets}. Campaign: {CAMPAIGN_START} to {CAMPAIGN_END}.")
    print(f"numpy {np.__version__}, pandas {pd.__version__}")
    for lift in (0.0, 0.10):
        print(f"\nTrue campaign effect: {lift:+.0%}")
        print(f"  {'data preparation':<26}{'median estimate':>16}{'lowest':>9}{'highest':>9}")
        for name, prep in PREPS.items():
            got = [regression_effect(prep(synthetic_sales(s, lift)))[0] for s in range(1, n_datasets + 1)]
            print(f"  {name:<26}{np.median(got):>+16.1%}{min(got):>+9.1%}{max(got):>+9.1%}")


def write_chart(path, n_datasets=200):
    """Top: what the model is given. Bottom: the estimated effect of a campaign that did nothing."""
    blue, orange, ink, muted, grid = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
    data = PREPS["mask, days zero-filled"](synthetic_sales(1))
    peak = data["sales"].max()
    days = len(data)
    px = lambda i: 70 + 660 * i / (days - 1)
    py = lambda v: 220 - 140 * v / peak
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="430" viewBox="0 0 760 430" '
           'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
           'aria-label="Zero-filled masked months make a campaign that did nothing look like a large lift">',
           '<rect width="760" height="430" fill="#ffffff"/>']

    def text(x, y, words, size=13, fill=muted, anchor="start", weight=400):
        out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>')

    text(20, 28, "Synthetic data: a date mask plus zero-filling fakes a campaign effect", 17, ink, weight=600)
    text(20, 52, "Daily sales as the model receives them (dataset 1). Orange: masked days, written back as 0.")
    out.append(f'<line x1="70" x2="730" y1="220" y2="220" stroke="{grid}"/>')
    text(62, 224, "0", 11, anchor="end")
    text(62, py(peak) + 4, f"{peak:,.0f}", 11, anchor="end")
    masked = apply_mask(synthetic_sales(1))["date"]
    present = data.index.isin(masked)
    for colour, keep in ((blue, present), (orange, ~present)):
        path_d, pen_down = [], False
        for i, (value, wanted) in enumerate(zip(data["sales"], keep)):
            if wanted:
                path_d.append(f'{"L" if pen_down else "M"}{px(i):.1f},{py(value):.1f}')
            pen_down = bool(wanted)
        out.append(f'<path d="{"".join(path_d)}" fill="none" stroke="{colour}" '
                   f'stroke-width="{1.2 if colour == blue else 3}"/>')
    text(px(0), 238, f"{data.index[0]:%b %Y}", 11)
    for label in ("2025-01-01", "2026-01-01"):
        text(px(data.index.get_loc(pd.Timestamp(label))), 238, f"Jan {label[:4]}", 11, anchor="middle")
    start = px(data.index.get_loc(pd.Timestamp(CAMPAIGN_START)))
    out.append(f'<line x1="{start:.1f}" x2="{start:.1f}" y1="72" y2="220" stroke="{ink}" stroke-dasharray="3 3"/>')
    text(start - 4, 70, "campaign", 11, ink, "end")

    text(20, 272, f"Estimated campaign effect, median of {n_datasets} datasets. The true effect is 0%.", fill=ink,
         weight=600)
    medians = {name: float(np.median([regression_effect(prep(synthetic_sales(s)))[0]
                                      for s in range(1, n_datasets + 1)])) for name, prep in PREPS.items()}
    widest = max(medians.values())
    for row, (name, value) in enumerate(medians.items()):
        y = 292 + 38 * row
        width = max(2.0, 440 * max(value, 0) / widest)
        text(200, y + 16, name, anchor="end")
        out.append(f'<rect x="210" y="{y}" width="{width:.1f}" height="22" rx="3" '
                   f'fill="{orange if name == "mask, days zero-filled" else blue}"/>')
        text(218 + width, y + 16, f"{round(value * 100):+d}%" if round(value * 100) else "0%", 13, ink, weight=600)
    text(20, 415, "Regression of sales on visits and day of week. Script: proof/date-mask/run.py", 11)
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def bsts_report(seeds=(1, 2, 3)):
    import tensorflow as tf
    from causalimpact import CausalImpact
    from importlib.metadata import version

    lines = ["SYNTHETIC DATA. tfcausalimpact, variational inference, nseasons=7, one covariate (visits).",
             f"tfcausalimpact {version('tfcausalimpact')}, tensorflow {tf.__version__}. True campaign effect: +0%.",
             "Variational inference is not exactly repeatable: expect small differences on a rerun.", "",
             f"  {'seed':<6}{'data preparation':<26}{'estimate':>9}{'95% interval':>20}{'library p':>11}"]
    for seed in seeds:
        df = synthetic_sales(seed)
        for name, prep in PREPS.items():
            np.random.seed(seed)
            tf.random.set_seed(seed)
            data = prep(df)[["sales", "visits"]]
            first_day = data.index.min().strftime("%Y-%m-%d")  # a mask can drop the first days
            ci = CausalImpact(data, [first_day, "2026-03-01"], [CAMPAIGN_START, CAMPAIGN_END],
                              model_args={"nseasons": 7, "standardize": True, "fit_method": "vi"})
            s = ci.summary_data
            interval = f"{s.loc['rel_effect_lower', 'average']:+.1%} to {s.loc['rel_effect_upper', 'average']:+.1%}"
            lines.append(f"  {seed:<6}{name:<26}{s.loc['rel_effect', 'average']:>+9.1%}{interval:>20}{ci.p_value:>11.3f}")
            print(lines[-1], file=sys.stderr, flush=True)
            (HERE / "output-bsts.txt").write_text("\n".join(lines) + "\n")  # keep partial runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bsts", action="store_true", help="also run tfcausalimpact")
    args = parser.parse_args()
    synthetic_sales(1).to_csv(HERE / "data.csv", index=False, date_format="%Y-%m-%d")
    if args.bsts:
        bsts_report()
    else:
        regression_report()
        write_chart(HERE / "chart.svg")
