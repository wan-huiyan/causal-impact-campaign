# Causal Impact Campaign

[![GitHub release](https://img.shields.io/github/v/release/wan-huiyan/causal-impact-campaign)](https://github.com/wan-huiyan/causal-impact-campaign/releases) [![license](https://img.shields.io/github/license/wan-huiyan/causal-impact-campaign)](LICENSE) [![Claude Code](https://img.shields.io/badge/Claude_Code-skill-orange)](https://claude.com/claude-code)

**Before you say a campaign worked, check that your data preparation did not create the effect.**

A [Claude Code](https://claude.com/claude-code) skill for analysts who measure a promotion on daily
data with no control group. It catches data-preparation mistakes that change the answer, then runs
the analysis with its checks.

![A campaign that did nothing shows a 30% lift when masked days are filled with zero sales](proof/date-mask/chart.svg)

## The trap: masked days become zero sales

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
to +36% instead of -5% to +4%). Judging by that width, a modest real effect would be missed; we
did not run a planted effect. With the days left missing it matched the run with no mask. See [`output-bsts.txt`](proof/date-mask/output-bsts.txt).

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

Only the zero-fill trap is demonstrated in this repo.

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
template zero-filled). Details in the [CHANGELOG](CHANGELOG.md).

## The rest of the analysis

After the data checks, the skill guides two methods (`tfcausalimpact` and CausalPy), placebo and
permutation tests, a specification grid and an honest write-up: see the
[references](plugins/causal-impact-campaign/references), one for each step. Many fits can run on
[Cloud Run Jobs](plugins/causal-impact-campaign/references/cloud_run.md). Related:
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
