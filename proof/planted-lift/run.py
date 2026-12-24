#!/usr/bin/env python3
"""Plant a known campaign lift, run CausalImpact the plain way, then after the skill's checks.

All data here is synthetic. The script sets the true lift, so we know the right answer.
The series has two traps: November to January were dropped and written back as zero sales
(a masked period), and the campaign bought more paid traffic (a covariate the campaign moved).

    python3 run.py              # regression, 200 datasets a row: writes results.csv, output.txt (numpy, pandas)
    python3 run.py --bsts       # tfcausalimpact, fewer datasets: writes results-bsts.csv, output-bsts.txt
    python3 run.py --bsts --resume     # carry on after an interrupted run
    python3 run.py --bsts --summarise  # rebuild output-bsts.txt from the CSV, no model needed

--bsts also needs tfcausalimpact (see requirements.txt) and is slow.
"""
import argparse
import contextlib
import csv
import io
import multiprocessing
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parents[1] / "plugins/causal-impact-campaign"
sys.path.insert(0, str(PLUGIN / "scripts"))
from prepare_model_data import prepare_model_data  # noqa: E402

START, CAMPAIGN_START, CAMPAIGN_END = "2024-01-01", "2026-03-02", "2026-03-15"
MASKED_MONTHS = (11, 12, 1)  # November to January, before the campaign
COVARIATES = ["organic_sessions", "paid_sessions"]

# Each row: true lift, extra paid traffic during the campaign, days before the campaign that the
# extra traffic already started, and how many datasets tfcausalimpact gets (the regression gets
# REGRESSION_DATASETS of each). The tfcausalimpact counts are small because each fit is slow; the
# runs were stopped there for time. The settings of the first four rows were fixed before the first
# fit. The last three were added after a review asked where the checks do harm. OPTIONS says how
# they differ.
SCENARIOS = {
    "main": (0.10, 0.25, 0, 10),
    "paid moved only 8%": (0.10, 0.08, 0, 1),
    "ads started a week early": (0.10, 0.25, 7, 0),
    "campaign did nothing": (0.0, 0.25, 0, 0),
    "paid rose for another reason, campaign did nothing": (0.0, 0.25, 0, 0),
    "noise carries over from day to day": (0.10, 0.25, 0, 0),
    "sessions written back as zero too": (0.10, 0.25, 0, 0),
}
OPTIONS = {
    "paid rose for another reason, campaign did nothing": {"extra_paid_sells": True},
    "noise carries over from day to day": {"carry_over": 0.8},
    "sessions written back as zero too": {"zero_sessions": True},
}
REGRESSION_DATASETS = 200
# The zero-filled (plain) arms are fitted for the main scenario only: they cost two more fits a dataset.
# One thread per process: many single-threaded fits side by side finish sooner.
for name, value in (("TF_NUM_INTRAOP_THREADS", "1"), ("TF_NUM_INTEROP_THREADS", "1"),
                    ("OMP_NUM_THREADS", "1"), ("TF_CPP_MIN_LOG_LEVEL", "3")):
    os.environ.setdefault(name, value)


def synthetic_sales(seed, lift, paid_jump, early_days=0, extra_paid_sells=False, carry_over=0.0):
    """Daily sales, organic sessions and paid sessions.

    Without a campaign, sales are 5 x (organic + paid sessions) plus noise. The campaign adds
    `paid_jump` more paid sessions and lifts sales by `lift` in total: the extra traffic is part
    of the lift, not on top of it. With `extra_paid_sells` the extra sessions have another cause and
    bring their normal sales. `carry_over` is how much of a day's noise stays the next day; the
    noise keeps the same size.
    """
    rng = random.Random(seed)
    ads_start = pd.Timestamp(CAMPAIGN_START) - pd.Timedelta(days=early_days)
    rows, noise = [], 0.0
    for date in pd.date_range(START, CAMPAIGN_END, freq="D"):
        weekly = (1.00, 0.95, 0.95, 1.00, 1.05, 1.20, 1.15)[date.day_of_week]
        holiday = 1.5 if date.month in (11, 12) else 1.0
        organic = 700 * weekly * holiday * (1 + rng.gauss(0, 0.08))
        paid = 300 * holiday * (1 + rng.gauss(0, 0.15))
        extra = paid * paid_jump if date >= ads_start else 0.0
        noise = carry_over * noise + rng.gauss(0, 300) * (1 - carry_over ** 2) ** 0.5
        sales = 5 * (organic + paid + (extra if extra_paid_sells else 0.0)) + noise
        paid += extra
        if date >= pd.Timestamp(CAMPAIGN_START):
            sales *= 1 + lift
        rows.append((date, round(sales), round(organic), round(paid)))
    return pd.DataFrame(rows, columns=["date", "revenue", *COVARIATES])


def apply_mask(df):
    """Drop the masked months before the campaign. This is the step that looks correct."""
    before = df["date"] < pd.Timestamp(CAMPAIGN_START)
    return df[~(before & df["date"].dt.month.isin(MASKED_MONTHS))]


def zero_filled(df, zero_sessions=False):
    """The plain pipeline: the calendar is rebuilt and the dropped days get zero sales. Their sessions
    are filled in from the days around them, or are zero too with `zero_sessions`."""
    masked = apply_mask(df)
    table = prepare_model_data(masked, "date", "revenue", COVARIATES, missing_day_means_zero=True)
    if zero_sessions:
        table.loc[~table.index.isin(masked["date"]), COVARIATES] = 0
    return table


# ---------------------------------------------------------------- the skill's checks, as printed

def skill_blocks():
    """The `# check:` code blocks of SKILL.md, taken from the file."""
    text = (PLUGIN / "SKILL.md").read_text()
    return {block.split("\n", 1)[0].removeprefix("# check: "): block
            for block in re.findall(r"```python\n(# check: .*?)```", text, re.S)}


def check_names(df):
    """The names SKILL.md says to set, for the masked table `df`."""
    kept = set(df["date"])
    return {"SKILL_DIR": str(PLUGIN), "df": df, "COVARIATES": list(COVARIATES), "BINARY_COVARIATES": [],
            "PRE_START": START, "INTERVENTION_START": CAMPAIGN_START, "INTERVENTION_END": CAMPAIGN_END,
            "ANALYSIS_END": CAMPAIGN_END, "PULLED_AT": "2026-03-20", "FULL_AFTER_DAYS": 2,
            "MASKED_DAYS": [d for d in pd.date_range(START, CAMPAIGN_START) if d not in kept
                            and d < pd.Timestamp(CAMPAIGN_START)]}


def run_checks(df):
    """Run the four checks on a table. Returns their namespace; raises AssertionError on a failure."""
    blocks, names = skill_blocks(), check_names(df)
    with contextlib.redirect_stdout(io.StringIO()):
        for name in ("setup", "stale or partial days", "masked days",
                     "covariates the campaign moved", "windows"):
            exec(blocks[name], names)
    return names


def mask_check_stops(df):
    """True if the masked-days check fails on the plain pipeline's zero-filled table."""
    table = zero_filled(df).rename_axis("date").reset_index()
    names = check_names(apply_mask(df))  # MASKED_DAYS: the days that were dropped
    names["df"] = table
    blocks = skill_blocks()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(blocks["setup"], names)
            exec(blocks["masked days"], names)
    except AssertionError:
        return True
    return False


def moved_covariates(names):
    """Change from the week before to the campaign, from the check's own two tables."""
    before, during = names["week_before"], names["campaign"]
    return {c: during[c].mean() / before[c].mean() - 1 for c in names["COVARIATES"]}


def apply_covariate_rule(data, moved, estimate):
    """SKILL.md, check 3: a covariate that moved 10% or more is run with and without. If removing
    it raises the effect by more than 20%, leave it out. SKILL.md adds a condition that numbers cannot
    test: only if you know that the campaign moved it, and then whatever the percentages say. This code
    applies the 10% and 20% lines only, and assumes that a covariate they pick was moved by the campaign.
    `estimate(data, covariates)` returns the relative effect. Returns (covariates kept, effect with
    all of them, effect with those kept)."""
    with_all = estimate(data, list(COVARIATES))
    drop = []
    for col in COVARIATES:
        if abs(moved[col]) >= 0.10:
            without = estimate(data, [c for c in COVARIATES if c != col])
            if without - with_all > 0.20 * abs(with_all):
                drop.append(col)
    kept = [c for c in COVARIATES if c not in drop]
    return kept, with_all, estimate(data, kept) if drop else with_all


# ---------------------------------------------------------------- the two models

def regression(data, covariates, _seed):
    """Sales on the covariates and day of week before the campaign. Returns (effect, "", "")."""
    x = np.column_stack([np.ones(len(data))] + [data[c] for c in covariates]
                        + [data.index.day_of_week == d for d in range(1, 7)]).astype(float)
    y = data["revenue"].to_numpy(dtype=float)
    pre = np.asarray(data.index < CAMPAIGN_START) & ~np.isnan(y)
    post = np.asarray(data.index >= CAMPAIGN_START)
    coef = np.linalg.lstsq(x[pre], y[pre], rcond=None)[0]
    return float(y[post].sum() / (x[post] @ coef).sum() - 1), "", ""


def bsts(data, covariates, seed):
    """tfcausalimpact, as in proof/date-mask. Returns (effect, low, high)."""
    import tensorflow as tf
    from causalimpact import CausalImpact

    np.random.seed(seed)
    tf.random.set_seed(seed)
    first_day = data.index.min().strftime("%Y-%m-%d")
    day_before = str((pd.Timestamp(CAMPAIGN_START) - pd.Timedelta(days=1)).date())
    ci = CausalImpact(data[["revenue", *covariates]], [first_day, day_before],
                      [CAMPAIGN_START, CAMPAIGN_END],
                      model_args={"nseasons": 7, "standardize": True, "fit_method": "vi"})
    s = ci.summary_data
    return tuple(float(s.loc[row, "average"]) for row in ("rel_effect", "rel_effect_lower", "rel_effect_upper"))


MODELS = {"regression": regression, "bsts": bsts}


def one_dataset(job):
    """Every fit for one dataset. Returns one row."""
    model, scenario, seed = job
    lift, paid_jump, early_days, _ = SCENARIOS[scenario]
    options = dict(OPTIONS.get(scenario, {}))
    zero_sessions = options.pop("zero_sessions", False)
    df = synthetic_sales(seed, lift, paid_jump, early_days, **options)
    names = run_checks(apply_mask(df))  # raises if a check fails
    moved = moved_covariates(names)
    fits = {}

    def estimate(data, covariates, label="checked"):
        key = (label, tuple(covariates))
        if key not in fits:
            fits[key] = MODELS[model](data, covariates, seed)
        return fits[key][0]

    kept, _, _ = apply_covariate_rule(names["data"], moved, estimate)
    arms = {"mask_fixed_only": ("checked", tuple(COVARIATES)), "both_checks": ("checked", tuple(kept))}
    if scenario == "main" or model == "regression":
        plain = zero_filled(df, zero_sessions)
        estimate(plain, COVARIATES, "plain")
        estimate(plain, kept, "plain")
        arms.update(plain=("plain", tuple(COVARIATES)), covariate_fixed_only=("plain", tuple(kept)))
    row = {"scenario": scenario, "seed": seed, "true_lift": lift,
           "mask_check_stops": int(mask_check_stops(df)),
           "organic_moved": round(moved["organic_sessions"], 4), "paid_moved": round(moved["paid_sessions"], 4),
           "dropped": "+".join(c for c in COVARIATES if c not in kept)}
    for arm, _ in ARMS:
        for part, value in zip(("effect", "low", "high"), fits[arms[arm]] if arm in arms else ("",) * 3):
            row[f"{arm}_{part}"] = value if value == "" else round(value, 4)
    return row


# ---------------------------------------------------------------- the report

ARMS = (("plain", "plain run"), ("mask_fixed_only", "mask check only"),
        ("covariate_fixed_only", "covariate check only"), ("both_checks", "both checks"))


def summarise(rows, model, versions=""):
    """The text report. Intervals are printed for tfcausalimpact only."""
    title = {"regression": "Regression of sales on the covariates and day of week.",
             "bsts": "tfcausalimpact, variational inference, nseasons=7."}[model]
    lines = [f"SYNTHETIC DATA. {title}",
             "Effect = sales during the campaign against the model's counterfactual. 'Close' means within",
             "2.5 points of the true lift.", versions]
    for scenario, (lift, paid_jump, early_days, _) in SCENARIOS.items():
        got = [r for r in rows if r["scenario"] == scenario]
        if model == "bsts" and not SCENARIOS[scenario][3]:
            lines += [f"{scenario}: run with the regression only (output.txt)", ""]
            continue
        if not got:
            lines += [f"{scenario}: NOT RUN", ""]
            continue
        early = f", extra paid traffic from {early_days} days before" if early_days else ""
        lines.append(f"{scenario}: true lift {lift:+.0%}, paid sessions {paid_jump:+.0%}{early}, {len(got)} dataset{'s' if len(got) != 1 else ''}")
        intervals = model == "bsts"
        lines.append(f"  {'':<22}{'median':>8}{'middle half':>18}{'lowest':>9}{'highest':>9}{'close':>8}"
                     + (f"{'interval holds truth':>22}{'interval above 0':>18}" if intervals else ""))
        for arm, label in ARMS:
            if got[0][f"{arm}_effect"] == "":
                continue
            e = np.array([float(r[f"{arm}_effect"]) for r in got])
            q1, med, q3 = np.percentile(e, [25, 50, 75])
            line = (f"  {label:<22}{med:>+8.1%}{f'{q1:+.1%} to {q3:+.1%}':>18}{e.min():>+9.1%}{e.max():>+9.1%}"
                    f"{int((abs(e - lift) <= 0.025).sum()):>8}")
            if intervals:
                low = np.array([float(r[f"{arm}_low"]) for r in got])
                high = np.array([float(r[f"{arm}_high"]) for r in got])
                line += f"{int(((low <= lift) & (lift <= high)).sum()):>22}{int((low > 0).sum()):>18}"
            lines.append(line)
        dropped = [r["dropped"].split("+") for r in got]
        lines.append(f"  masked-days check stopped the zero-filled table: {sum(int(r['mask_check_stops']) for r in got)}"
                     f" of {len(got)}. Covariate rule left out paid_sessions in "
                     f"{sum('paid_sessions' in d for d in dropped)}, organic_sessions in "
                     f"{sum('organic_sessions' in d for d in dropped)}.")
        lines.append("")
    return "\n".join(lines)


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def regression_rows(datasets=REGRESSION_DATASETS):
    return [one_dataset(("regression", name, seed)) for name in SCENARIOS for seed in range(1, datasets + 1)]


def write_rows(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_bsts(jobs_at_once, resume):
    from importlib.metadata import version

    results, versions_file = HERE / "results-bsts.csv", HERE / "versions-bsts.txt"
    versions_file.write_text(f"tfcausalimpact {version('tfcausalimpact')}, tensorflow {version('tensorflow')}, "
                             f"numpy {np.__version__}, pandas {pd.__version__}.\n")
    done_rows = read_rows(results) if resume and results.exists() else []
    have = {(r["scenario"], int(r["seed"])) for r in done_rows}
    jobs = [("bsts", name, seed) for name, spec in SCENARIOS.items() for seed in range(1, spec[3] + 1)
            if (name, seed) not in have]
    with multiprocessing.get_context("spawn").Pool(jobs_at_once) as pool, \
            open(results, "a" if done_rows else "w", newline="") as handle:
        writer = None
        for done, row in enumerate(pool.imap(one_dataset, jobs), 1):
            if not writer:
                writer = csv.DictWriter(handle, fieldnames=list(row), lineterminator="\n")
                if not done_rows:
                    writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(f"{done}/{len(jobs)} {row['scenario']} seed {row['seed']}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bsts", action="store_true", help="fit tfcausalimpact instead of the regression")
    parser.add_argument("--summarise", action="store_true", help="with --bsts: rebuild the text from the CSV")
    parser.add_argument("--resume", action="store_true", help="with --bsts: skip datasets already in the CSV")
    parser.add_argument("--jobs", type=int, default=2, help="with --bsts: datasets fitted at once")
    args = parser.parse_args()
    if not args.bsts:
        write_rows(HERE / "results.csv", regression_rows())
        text = summarise(read_rows(HERE / "results.csv"), "regression",
                         f"numpy {np.__version__}, pandas {pd.__version__}.\n")
        (HERE / "output.txt").write_text(text)
        print(text)
        return
    if not args.summarise:
        run_bsts(args.jobs, args.resume)
    rows = read_rows(HERE / "results-bsts.csv")
    if not rows:
        raise SystemExit("results-bsts.csv has no rows: nothing to report")
    text = summarise(rows, "bsts", (HERE / "versions-bsts.txt").read_text())
    (HERE / "output-bsts.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
