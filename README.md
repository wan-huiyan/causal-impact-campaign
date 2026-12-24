# Causal Impact Campaign

[![GitHub release](https://img.shields.io/github/v/release/wan-huiyan/causal-impact-campaign)](https://github.com/wan-huiyan/causal-impact-campaign/releases) [![license](https://img.shields.io/github/license/wan-huiyan/causal-impact-campaign)](LICENSE) [![Claude Code](https://img.shields.io/badge/Claude_Code-skill-orange)](https://claude.com/claude-code)

**Before you say a campaign worked, check that your data preparation did not create the effect.**

A [Claude Code](https://claude.com/claude-code) skill for analysts who measure a promotion on daily
data with no control group. It catches data-preparation mistakes that change the answer, then runs
the analysis with its checks.

## Proof: a planted +10% lift, recovered with both checks

**Synthetic** daily sales, so the answer is known: the campaign lifts sales by 10%. The data has two
ordinary mistakes in it. November to January were dropped and written back as zero sales, while the
sessions on those days were filled in at normal levels. And the campaign bought 25% more paid traffic,
which the model reads as a covariate.

The data is easier than yours will be. Sales are 5 for each session plus random noise, with no trend
and nothing carried over from one day to the next, so read the best rows below as best cases.

`tfcausalimpact`, 10 datasets:

| What was fixed | Median estimate | Lowest to highest | Within 2.5 points of +10% | 95% interval above zero |
|---|---|---|---|---|
| Nothing (a plain run) | +2.5% | -6.1% to +7.3% | 0 of 10 | 0 of 10 |
| Masked days only | +2.1% | -2.0% to +5.4% | 0 of 10 | 1 of 10 |
| Paid sessions only | +11.6% | -0.6% to +18.3% | 5 of 10 | 0 of 10 |
| **Both, as the skill's checks say** | **+10.3%** | **+3.5% to +11.8%** | **9 of 10** | **9 of 10** |

The plain run's 95% interval did contain +10% in all 10, but only because it was so wide that it
contained zero too. In both tables, "Paid sessions only" leaves out what the rule dropped on the
repaired data: the rule was not run on the zero-filled data.

The same data with a plain regression, 200 datasets. A regression is fooled differently: the zero
days push it far up, and the paid traffic pulls it down.

| What was fixed | Median estimate | Middle half | Within 2.5 points of +10% |
|---|---|---|---|
| Nothing (a plain run) | +33.8% | +17.5% to +48.9% | 15 of 200 |
| Masked days only | +2.6% | +1.6% to +3.9% | 0 of 200 |
| Paid sessions only | +43.2% | +37.7% to +47.1% | 0 of 200 |
| **Both** | **+9.8%** | **+8.3% to +11.2%** | **142 of 200** |

**Where the checks fail or do harm** (both applied, regression, 200 datasets each):

| Case | True lift | Median estimate | Within 2.5 points | Why |
|---|---|---|---|---|
| Paid traffic rose only 8% | +10% | +8.6% | 113 of 200 | often under the 10% flag: paid was left out in only 65 |
| Ads started a week early, and the analyst did not know | +10% | +3.3% | 21 of 200 | the check compares with the week before, which already had the extra traffic |
| The campaign did nothing | 0% | -0.2% | 153 of 200 | right on average, but single datasets ran from -8.9% to +6.4% |
| The campaign did nothing, and paid traffic rose for another reason | 0% | **+7.2%** | 14 of 200 | leaving paid sessions out makes the lift up. With paid sessions kept in: +0.1%, 184 of 200 |
| Each day's noise carries over to the next | +10% | +9.6% | 75 of 200 | right on average, wider spread |

The fourth row is why the skill says to leave a covariate out **only when you know the campaign moved
it**. The numbers look the same either way: ask whoever runs the ads. If nobody knows, report both
estimates as a range.

If the dropped days get zero sessions as well as zero sales, that mistake does no damage here, and the plain
run reads +2.6% because of the paid traffic alone.

`tfcausalimpact` was run on one dataset of the first case and none of the others. It missed too:
+2.9%, 95% interval -0.5% to +6.5%.

The check code is taken from `SKILL.md` and run as printed. The rule for leaving a covariate out is
written in words there, so `run.py` codes the part that uses numbers (`apply_covariate_rule`: the 10% and 20%
lines). It does not code the part that needs a person: if you know the campaign bought the traffic, leave paid
sessions out every time, also in the 8% row, where the 10% line missed most cases. One script makes both tables:
[`proof/planted-lift/run.py`](proof/planted-lift/run.py), output in
[`output.txt`](proof/planted-lift/output.txt) and
[`output-bsts.txt`](proof/planted-lift/output-bsts.txt).

```bash
pip install numpy pandas
python3 proof/planted-lift/run.py          # the regression tables
pip install -r proof/planted-lift/requirements.txt
python3 proof/planted-lift/run.py --bsts   # tfcausalimpact; slow
```

## The trap: masked days become zero sales

![A campaign that did nothing shows a 30% lift when masked days are filled with zero sales](proof/date-mask/chart.svg)

You drop November to January from the history because it is too noisy. A later step rebuilds a
daily index, puts the dropped dates back and fills sales with `0`. The model now learns that those
months sell nothing, predicts too little for the campaign, and reports the gap as your effect.

On **synthetic** data, where we set the true effect ourselves (median of 200 datasets):

| Data preparation | True effect 0% | True effect +10% |
|---|---|---|
| No mask | -0.0% | +10.0% |
| Mask, days zero-filled | **+30.0%** | **+43.0%** |
| Mask, days left missing | +0.0% | +10.0% |

The model here is a plain regression on visits and day of week. **`tfcausalimpact` behaves
differently.** On three of the same datasets (true effect 0%), zero-filling moved its estimate only
to between -2.5% and +3.0%, but made the 95% interval about seven times wider (for dataset 1, -29%
to +36% instead of -5% to +4%). Judging by that width, a modest real effect would be missed; that
script plants no effect for this model. With the days left missing it matched the run with no mask. See [`output-bsts.txt`](proof/date-mask/output-bsts.txt).

Reproduce it: [`proof/date-mask/run.py`](proof/date-mask/run.py), output in
[`output.txt`](proof/date-mask/output.txt).

```bash
pip install numpy pandas
python3 proof/date-mask/run.py
```

**The fix** ships with the skill
([`prepare_model_data.py`](plugins/causal-impact-campaign/scripts/prepare_model_data.py)): a day
that is absent from the input stays missing. Then check what the model is given:

```python
data = prepare_model_data(df, "date", "revenue", covariates)
assert data.loc[masked_days, "revenue"].isna().all()
```

## Install

```bash
/plugin marketplace add wan-huiyan/causal-impact-campaign
/plugin install causal-impact-campaign@wan-huiyan-causal-impact-campaign
```

Or by hand:

```bash
git clone --depth 1 https://github.com/wan-huiyan/causal-impact-campaign.git /tmp/causal-impact-campaign
mkdir -p ~/.claude/skills && cp -R /tmp/causal-impact-campaign/plugins/causal-impact-campaign ~/.claude/skills/causal-impact-campaign
```

**Cursor** (2.4+): copy `plugins/causal-impact-campaign/SKILL.md` into
`.cursor/rules/causal-impact-campaign.mdc` with `alwaysApply: true`, and copy the `references/` and
`scripts/` folders next to it (`SKILL.md` links to both). Or run
`npx skills add wan-huiyan/causal-impact-campaign --global`.

Then ask: "Did the promo increase revenue?" It also triggers on "causal impact", "campaign uplift",
"measure uplift", "incrementality", "is my BSTS overfit" and "validate my permutation test".

## Other data-preparation traps the skill checks

The proofs above cover zero-filled masked days and a covariate the campaign moved. The other traps
here are not demonstrated in this repo.

- **A covariate the campaign moved.** Paid sessions, or searches for your brand, rise because of the
  campaign. The model credits them and the effect shrinks.
- **Sale flags left on during the campaign**, when the campaign is itself a sale.
- **A seasonal exclusion that covers one year only.** With two years of history, starting after one
  Christmas still leaves the other in.
- **Stale or partial days.** A feed that stopped early is filled forward as a flat line, and a
  half-loaded last day looks like a drop.

[SKILL.md](plugins/causal-impact-campaign/SKILL.md) opens with code you run before any model. It
stops on masked days that carry a value and on stale or partial days, and prints how far each
covariate moved and how many days each year of the mask covers. Judging those two, and switching off
sale flags, is up to you.

## Used an earlier version?

Re-run any permutation p-value (the old function counted one tail) and any masked result (the old
template zero-filled). Also re-check any result where you left a covariate out because the effect
rose by more than 20%: that is right only if the campaign moved it. Details in the
[CHANGELOG](CHANGELOG.md).

## The rest of the analysis

After the data checks, the skill guides two methods (`tfcausalimpact` and CausalPy), placebo and
permutation tests, a specification grid and an honest write-up: see the
[references](plugins/causal-impact-campaign/references), one for each step. Many fits can run on
[Cloud Run Jobs](plugins/causal-impact-campaign/references/cloud_run.md), and a rerun submits only
what is missing or out of date: [`proof/rerun/`](proof/rerun/output.txt) kills 7 of 30 tasks and the
rerun submits those 7 (list price $0.04 against $0.19 for all 30, at an assumed 2 minutes a task).
It ran on a local stand-in, not on Google Cloud. Related:
the data file check in
[observational-analysis-rigor](https://github.com/wan-huiyan/observational-analysis-rigor) compares external data files with their
source before you use them.

**Not for:** A/B tests with a randomised control group, multi-touch attribution, forecasting, media
mix modelling or general dashboards.

**Limits:** no randomised control group means the estimate rests on the covariates being unaffected
by the campaign. Campaigns shorter than a week are hard to detect. `tfcausalimpact` and CausalPy
have had clashing version requirements, so run them in separate environments.

## License

MIT
