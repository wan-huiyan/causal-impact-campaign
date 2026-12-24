# Changelog

## 2.6.4 (2026-12-24)

Fixed
- The comment on the `kitchen_sink` sensitivity set, new in 2.6.3, made you add `paid_share` to `COVARIATES`. The set adds it
  again, so the model got the column twice. The comment now says to pass it to `prepare_model_data` only.

## 2.6.3 (2026-12-24)

Fixed
- **2.6.2 left the old covariate rule in one file.** `references/interpretation_and_framing.md` still said
  "remove anything that changed >10% during intervention" as a step to try when p > 0.10. On synthetic data where
  paid traffic rose for another reason and the campaign did nothing, following it gives a median of +7.2%.
  It now asks the same question as every other file: why did the covariate move?
- The 10% and 20% lines could hide a covariate the campaign did move. If you know the campaign moved it, leave it
  out whatever the percentages say. The 20% line now says it is a fifth of the estimate's size, ignoring its sign.
- The sensitivity sets put a covariate back after you had left it out. The decision now holds in every set,
  and for anything computed from that covariate. The CausalPy samples use your covariate list instead of a fixed one.
- "Sessions barely moved, so they are safe" missed a small amount of traffic the campaign bought. It now says so.
- The README says what `run.py` does not code: knowing that the campaign bought the traffic.

## 2.6.2 (2026-12-24)

Removed
- The false-positive rates for four methods (41% to 55%) and the range of p-values between VI runs.
  Their data and script are not here, the two BSTS rates counted the library's one-tail value, and
  they may have been measured on zero-filled data.
- The old 1.5 README and its demo image, which called a one-tail p of 0.028 significant.
- Claims in the references that rested on the same old runs: which enrichments help most, how much
  weather narrows the interval, that only RDiT reached significance. They are now things to try.

Fixed
- **The covariate rule could make a lift out of nothing.** It said to leave a covariate out when removing
  it raises the effect by more than 20%. If paid traffic rose for a reason other than the campaign, that
  turned a campaign that did nothing into +7.2% (median of 200 synthetic datasets; +0.1% with it kept in).
  Now: leave it out only when you know the campaign moved it, keep it when it moved for another reason,
  and report both estimates when nobody knows.
- A suggested wording gave "p about 0.04" for 48 of 50 placebos below the real effect. With the +1
  correction it is about 0.06.
- `references/cloud_run.md`: rebuild the image after a change to a data file, not only to code.
- The bibliography said `tfcausalimpact` adds 1 to the count of extreme simulations. It does not, so
  its p-value can be 0.
- `MODEL_ARGS` used the key `standardize_data`, which `tfcausalimpact` ignores. The key is
  `standardize`. Results do not change, because the library standardizes by default.

Added
- Covariate check: ask whether ads or a teaser ran before the start date. In the proof below that case
  read +3.3% against a true +10%.
- `proof/planted-lift/`: a synthetic series with a known lift, a masked period and a covariate the
  campaign moved, with and without the skill's checks, including the five cases where they fail, do harm
  or are only right on average.
- `proof/rerun/`: kills, reruns and a changed input against the printed Cloud Run code, on a local
  stand-in.

## 2.6.1 (2026-12-24)

- The CausalPy examples in `references/` now take the prepared table, cut to the analysis window with missing days dropped, as in `SKILL.md`. They took the raw one, which skips the data checks. Not run at their printed settings.
- RDiT leads for campaigns under 14 days everywhere. One reference said 7.

## 2.6.0 (2026-12-24)

Changed
- `SKILL.md` and the plugin descriptions lead with four data-preparation checks: stale or partial
  days, masked days, covariates the campaign moved, and windows. Each is code you can run.
- `SKILL.md` is now the order of work, the checks and gates, and a table of which reference to read
  at which step. It was 14,600 words. Modelling, validation, interpretation and framing,
  methodology, deliverables, pitfalls and the date-mask case study moved whole into `references/`.
  [Where each old section went](docs/skill-2.6-section-map.md).

Added
- A check for stale and partial days, which the skill did not have.
- The Cloud Run submit step prints the list price of the missing runs before it uploads anything.
- Tests that run the printed checks on synthetic data and follow every link between the files.

Fixed
- The `CausalPy` example in `SKILL.md` now starts at the pre-period start, ends with the campaign and
  drops missing days.
- A note for `No module named 'distutils'` when importing `tfcausalimpact` on Python 3.12.
- The Cursor instructions copied only `SKILL.md`.
- The skill description was longer than the 1,536 characters Claude Code shows in its skill listing, so
  the end of the "NOT for" list was cut off. It now fits, with every trigger phrase kept.

## 2.5.0 (2026-12-23)

**Re-run any permutation p-value and any masked result produced with earlier versions.**

Fixed
- `compute_permutation_pvalue` compared signed shuffle effects with `abs(real_effect)`, so it
  counted one tail only. On simulated no-effect data it gave p <= 0.05 in 10.5% of runs; now 5.2%.
- The data-preparation template wrote 0 into masked days. Masked days now stay missing unless you
  pass `missing_day_means_zero=True`.
- The `tfcausalimpact` p-value was described as two-sided and never zero. It is the smaller tail,
  not doubled, and can be 0.
- The templates and scorecard compared that one-tail value with two-sided thresholds. They now
  double it.
- Masking advice that rested on zero-filled data is removed.
- The report template gave the probability of a positive effect as `1 - p` even when the effect was
  negative. It now follows the sign.
- A pointer to a CausalPy debugging section that did not exist is replaced by the three fixes.
- Install by `git clone` left `SKILL.md` one folder too deep.

Added
- `scripts/permutation_pvalue.py` and `scripts/prepare_model_data.py`, with tests.
- `proof/date-mask/`: synthetic data, script, output and chart for the zero-fill trap.
- `references/cloud_run.md`: running many fits on Cloud Run Jobs, submitting only what is missing.
  It replaces the separate `cloud-run-batch-experiment` skill.

Changed
- The README covers data-preparation traps only. Version history moved here.

## 2.4.0 (2026-06-17)

The date-shuffled randomization test is an optional secondary cross-check, not a required gate; the
headline statistic is the rolling-backtest empirical-null rank with the spec grid. New guidance for
intervals that cross zero: equivalence testing for "no effect" claims, estimation-first framing, and
interrupted time series, launch-date sensitivity and granularity cross-checks.

## 2.3.0 (2026-04-07)

New section "Methodology Communication": the `tfcausalimpact` p-value formula, identification
assumptions, "three tests, three different questions", "diagnose, don't demote", placebo-rank
gotchas and a client-language swap table.

## 2.2.0 (2026-04-07)

New section "Data-Prep Zero-Injection Trap".

## 2.1.0 (2026-04-02)

34 eval assertions and trigger keywords for merged content.

## 2.0.0 (2026-04-02)

Merged `permutation-validation` and `bsts-placebo-calibration` into this skill. If you still have
them installed separately, you can uninstall them.

## 1.6.0 (2026-03-25)

Specification curve analysis, note on variational-inference randomness, 9 methods.

## 1.0.0 (2026-03-15)

First release: dual-method analysis, covariate safety audit, client deliverables.
