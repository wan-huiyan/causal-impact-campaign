# Case study: the path from a first result to a reportable one

The order of work on one campaign analysis. One step in it turned out to be built on a bug; it is
marked.
It is a record of what was tried: the verdicts have not been re-run since the fixes, and the data is
not in this repo.

## The steps

| Step | What happened |
|---|---|
| First specification | Right direction, wide credible intervals |
| Start the pre-period after the high-variance season | Narrower intervals |
| Replace a binary sale flag with a holiday intensity curve | Better fit to seasonal peaks |
| Remove a contaminated covariate | The largest single change: it had been absorbing the effect |
| Mask the winter sale periods | **Built on a bug.** Masked days reached the model as zero sales, not as missing. The gains seen here are not evidence that masking works |
| Fix the data preparation | Masked days left missing. Every masked result had to be rerun |
| Rolling-placebo backtest | Passed |
| Date-shuffled randomization | Failed, and still failed after matching the training length |
| Specification grid | All valid specs agreed on direction |

The bug is reproduced on synthetic data in [proof/date-mask](../proof/date-mask/).

## What the client-facing summary led with

The specification grid, with the rolling-placebo backtest in support and the failed date-shuffled
test stated as a limitation. No single spec carried the headline.

## Subtract before you add

When a causal impact model is inconclusive, most analysts add covariates. Often the better moves
remove something: a contaminated covariate, a redundant one, or a stretch of pre-period that does
not resemble the campaign window. Check what the model is actually given after each removal.

## The specification search caveat

If you test many specifications and report only the one with the lowest p-value, the result is
exploratory, not confirmatory. A grid fixed in advance answers a different question: is the estimate
robust? Report sign and range across all of it.

## Lessons encoded in the skill

- Contaminated covariates silently absorb causal effects: run a safety audit.
- Two methods beat one.
- Never claim statistical significance you do not have.
- Masked days must reach the model as missing, not zero.
- When a placebo test fails, run the cheap diagnostics (training-length-matched, mask-off) before
  rewriting the client framing.
- Compare placebo ranks with signed effects, and say so.
- Filter degenerate log-target specs before permutation and backtest runs.
