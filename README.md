<h1 align="center"><img src="docs/readme/banner.svg" width="100%" alt="Causal Impact Campaign"/></h1>

<p align="center">
  <img src="docs/readme/how-it-works.svg" width="720" alt="A small film. A sprout in a pot looks at a chart of made-up sales with a 10 percent lift hidden after the day a campaign starts. A gauge shows what a plain run of the model says: plus 2.5 percent. Mistake one: November, December and January had been dropped and came back as zero sales. The sprout leaves them missing instead. Mistake two: paid visits went up 25 percent and took the credit. The sprout asks a cat who runs the ads whether the ads bought them. Yes, so they are left out of the model. With both fixed, the gauge goes up to plus 10.3 percent and the sprout puts on a flower."/>
  <br/><sub>Real results on made-up sales: the median of 10 datasets, easier than yours will be. <a href="#proof-a-planted-10-lift-recovered-with-both-checks">All the figures, and where the checks fail</a>.</sub>
</p>

<p align="center">
  <a href="https://github.com/wan-huiyan/causal-impact-campaign/releases"><img src="https://img.shields.io/github/v/release/wan-huiyan/causal-impact-campaign" alt="GitHub release"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/wan-huiyan/causal-impact-campaign" alt="license"/></a>
  <a href="https://github.com/wan-huiyan/causal-impact-campaign/commits"><img src="https://img.shields.io/github/last-commit/wan-huiyan/causal-impact-campaign" alt="last commit"/></a>
  <a href="https://claude.com/claude-code"><img src="https://img.shields.io/badge/Claude_Code-skill-orange" alt="Claude Code skill"/></a>
</p>

> **Before you say a campaign worked, check that your data preparation did not create the effect, or hide it.**

A [Claude Code](https://claude.com/claude-code) skill for analysts who measure a promotion on daily
data with no control group. It catches data-preparation mistakes that change the answer, then runs
the analysis with its checks.

## The trap: masked days become zero sales

Masked days are days you drop from the history on purpose, such as November to January because they are too noisy.

In the film the model is `tfcausalimpact`, and two mistakes together hid a real lift. A simpler model, a plain
regression, goes wrong the other way: the first mistake alone (dropped days that come back as zero sales) can
invent a lift. In the chart below the campaign did nothing, and the regression reports +30%:

<p align="center">
  <img src="proof/date-mask/chart.svg" width="760" alt="A campaign that did nothing shows a 30% lift when masked days are filled with zero sales"/>
</p>

It happens when a later step rebuilds a daily index, puts the dropped dates back and fills sales with `0`.
The model now learns that those months sell nothing, predicts too little for the campaign, and
reports the gap as your effect.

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

<details>
<summary>Run it yourself: 2 commands</summary>

```bash
pip install numpy pandas
python3 proof/date-mask/run.py
```

</details>

**The fix** ships with the skill
([`prepare_model_data.py`](plugins/causal-impact-campaign/scripts/prepare_model_data.py)): a day
that is absent from the input stays missing. Then check what the model is given:

```python
data = prepare_model_data(df, "date", "revenue", covariates)
assert data.loc[masked_days, "revenue"].isna().all()
```

<img src="docs/readme/snail.svg" width="100%" alt=""/>

## Install

Run the two commands one at a time:

```bash
/plugin marketplace add wan-huiyan/causal-impact-campaign
```

```bash
/plugin install causal-impact-campaign@wan-huiyan-causal-impact-campaign
```

Then ask: "Did the promo increase revenue?" It also triggers on "causal impact", "campaign uplift",
"measure uplift", "incrementality", "is my BSTS overfit" and "validate my permutation test".

<details>
<summary>Install by hand, or use it in Cursor</summary>

By hand:

```bash
git clone --depth 1 https://github.com/wan-huiyan/causal-impact-campaign.git /tmp/causal-impact-campaign
mkdir -p ~/.claude/skills && cp -R /tmp/causal-impact-campaign/plugins/causal-impact-campaign ~/.claude/skills/causal-impact-campaign
```

**Cursor** (2.4+): copy `plugins/causal-impact-campaign/SKILL.md` into
`.cursor/rules/causal-impact-campaign.mdc` with `alwaysApply: true`, and copy the `references/` and
`scripts/` folders next to it (`SKILL.md` links to both). Or run
`npx skills add wan-huiyan/causal-impact-campaign --global`.

</details>

<img src="docs/readme/snail.svg" width="100%" alt=""/>

## Proof: a planted +10% lift, recovered with both checks

**Synthetic** daily sales, so the answer is known: the campaign lifts sales by 10%. The data has two
ordinary mistakes in it. November to January were dropped and written back as zero sales, while the
sessions on those days were filled in at normal levels. And the campaign bought 25% more paid traffic,
which the model reads as a covariate
(a series it uses to predict sales).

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
contained zero too. In both tables, the "Paid sessions only" row still has the zero days in it. The rule that
picks which covariates to leave out was not run on that data: the row uses what the rule picked on the repaired data.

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

<details>
<summary>Run it yourself: 4 commands</summary>

```bash
pip install numpy pandas
python3 proof/planted-lift/run.py          # the regression tables
pip install -r proof/planted-lift/requirements.txt
python3 proof/planted-lift/run.py --bsts   # tfcausalimpact; slow
```

</details>

<img src="docs/readme/snail.svg" width="100%" alt=""/>

## Other data-preparation traps the skill checks

The proofs above cover two traps: masked days filled with zero sales, and a covariate the campaign moved. There it
was paid sessions, but searches for your brand can rise because of the campaign too: the model credits them and the
effect shrinks. The traps below are not demonstrated in this repo.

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

<img src="docs/readme/snail.svg" width="100%" alt=""/>

## The rest of the analysis

After the data checks, the skill guides two methods (`tfcausalimpact` and CausalPy), placebo and
permutation tests, a specification grid and an honest write-up: see the
[references](plugins/causal-impact-campaign/references), one for each step.

Many fits can run on [Cloud Run Jobs](plugins/causal-impact-campaign/references/cloud_run.md), and a rerun
submits only what is missing or out of date: [`proof/rerun/`](proof/rerun/output.txt) kills 7 of 30 tasks and
the rerun submits those 7 (list price $0.04 against $0.19 for all 30, at an assumed 2 minutes a task).
It ran on a local stand-in, not on Google Cloud.

Related: the data file check in
[observational-analysis-rigor](https://github.com/wan-huiyan/observational-analysis-rigor) compares external data files with their
source before you use them.

## Limits

No randomised control group means the estimate rests on the covariates being unaffected
by the campaign. Campaigns shorter than a week are hard to detect. `tfcausalimpact` and CausalPy
have had clashing version requirements, so run them in separate environments.

**Not for:** A/B tests with a randomised control group, multi-touch attribution, forecasting, media
mix modelling or general dashboards.

## License

MIT
