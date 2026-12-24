# Key pitfalls

**Read this when:** you are reviewing an analysis, yours or somebody else's, before it goes out.

## Key Pitfalls to Avoid

1. **Using covariates affected by the intervention** — the #1 failure mode. Always check
   whether the campaign could have influenced each covariate.

2. **Binary flags for high-variance events** — use continuous intensity variables instead.
   A binary `sale_flag` can't explain why BF is 5x a normal sale day.

3. **Claiming significance when p > 0.10** — destroys credibility. Be honest about uncertainty.

3b. **Claiming significance from specification search** — if you tested N specs and only the
   "best" achieved p < 0.05, the result is exploratory. Bonferroni correction: multiply p by N.
   Lead with the Bayesian posterior across all specs instead. This was the #1 finding from
   adversarial review of the client deliverables.

4. **Too-long pre-periods with structural breaks** — if predictions get worse with more data,
   shorten the pre-period. Find the sweet spot.

5. **Ignoring the Christmas distortion** — for retail clients, BF/Christmas introduces extreme
   variance that inflates all credible intervals. Model it explicitly.

6. **Running only one method** — a single implementation might have bugs or assumptions that
   bias the result. Two independent methods with different inference engines is the gold standard.

7. **Forgetting the dependency conflict** — tfcausalimpact and CausalPy cannot coexist in the
   same Python environment. Always run in separate scripts.

8. **Including high-variance seasonal periods in the pre-period** — For retail series, the
   Christmas/Black Friday period can inflate credible intervals a lot. Test excluding it:
   start the pre-period after Jan 6 (post-Christmas). Always run a pre-period sensitivity test
   with multiple start dates to find the noise/data tradeoff.

9. **Fake p-values in multi-method pipelines** — When wrapping multiple methods (BSTS, CausalPy,
   RDiT, conformal) into a unified output dataclass, NEVER fill in placeholder p-values for
   methods that don't produce them. Common traps:
   - CausalPy linear regression: tempting to return `p=0.25` as a "neutral" constant
   - Conformal CIs: tempting to return `p=0.5 if CI_contains_zero else 0.05` (a binary hack)
   These appear alongside real BSTS p-values in comparison tables and mislead users. Return
   `p=None` and display "N/A" in the UI. If a method produces a Bayesian posterior, label it
   explicitly (e.g., "P(positive): 87%") rather than converting to a fake frequentist p-value.

10. **Probability range inflation via 1-p conversion** — When converting specification-searched
    p-values to "probability of positive effect" (1-p), the bias carries over. If you tested many
    specs and the best gave p=0.04, quoting "96% probability" smuggles the cherry-picked result
    into a Bayesian-sounding claim. Always derive the probability range from a SYSTEMATIC
    sensitivity rerun across all specs.

11. **Temporal scope gaps in seasonal exclusions** — When a spec claims to "exclude Christmas"
    or "mask winter sales," verify it covers ALL instances across the full date range. With 2+
    years of data, a Jan 6 start date only excludes the first Christmas. The second one is still
    in the training window. This is easy to miss in review.
    Always label exclusions with specific years: "masks Nov-Jan 2024 + 2025 (both years)."

12. **Internal reference docs drifting from deliverable framing** — After a review panel prompts
    reframing (e.g., from "significant" to "a probability range, exploratory"), update the
    internal reference document (ANALYSIS_FINDINGS.md exec summary, narrative sections) in the SAME
    commit as the deliverables. Auditors and new team members read the internal doc first. If it still
    leads with the old framing, the reframing looks cosmetic.

13. **Data-prep "mask" functions that silently fill instead of remove** — When your pipeline has an
    `apply_date_mask` step followed by a `prep_df` / `preprocess` step, the mask may not actually
    reach the model as a removal. A common latent bug: `apply_date_mask` drops rows correctly, then
    `prep_df` rebuilds a continuous daily index (`pd.date_range(min, max, freq="D")` + `reindex`) and
    fills the reinserted rows with `y = 0` and linear-interpolated covariates. The model then trains
    on 66 days/year of fake zero revenue with smoothly walking Fourier/Trends, learning a spurious
    "winter covariates ↔ $0 revenue" relationship. See [the date-mask trap](date_mask_trap.md) for the
    mechanism and verification pattern. ALWAYS trace the masked date
    path through the entire prep pipeline to the model-input layer before trusting the mask.
