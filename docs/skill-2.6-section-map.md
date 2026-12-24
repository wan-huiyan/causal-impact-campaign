# Where each section of the 2.5.0 SKILL.md went in 2.6.0

The long sections moved whole. `SKILL.md` repeats their gates as short lines that link back.
To see the old file: `git show aacea80:plugins/causal-impact-campaign/SKILL.md`.

Text changed on the way:

- Pointers such as "see below" became links to the file that now holds the section.
- Removed a pointer to the `bsts-placebo-calibration` skill, which was merged into this one in 2.0.0.
- Removed "Step 3b" from the masked-period chart note. There was no such step.
- "When This Applies", the pipeline diagram and the introduction were rewritten in `SKILL.md`.

| Old heading | Now in |
|---|---|
| Causal Impact Campaign Analysis | [SKILL.md](../plugins/causal-impact-campaign/SKILL.md): introduction rewritten; run notes under "Order of work"; "On error" under "When something fails" |
| When This Applies | [SKILL.md](../plugins/causal-impact-campaign/SKILL.md): "When this applies" |
| Overview of the Pipeline | [SKILL.md](../plugins/causal-impact-campaign/SKILL.md): "Order of work" table |
| Step 1: Understand the Intervention | [SKILL.md](../plugins/causal-impact-campaign/SKILL.md): kept whole |
| Step 2: Explore the Data | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| &nbsp;&nbsp;Check date ranges and available metrics | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| &nbsp;&nbsp;Key explorations before modelling | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| &nbsp;&nbsp;The "traffic vs conversion" diagnostic | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| Step 3: Engineer Covariates | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| &nbsp;&nbsp;The Covariate Safety Rule | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| &nbsp;&nbsp;Covariate Engineering Recipes | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| &nbsp;&nbsp;&nbsp;&nbsp;1. Split aggregate metrics | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| &nbsp;&nbsp;&nbsp;&nbsp;2. Cyclical day-of-week encoding | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| &nbsp;&nbsp;&nbsp;&nbsp;3. Holiday intensity (not binary flags) | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| &nbsp;&nbsp;&nbsp;&nbsp;4. Interaction terms | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| &nbsp;&nbsp;&nbsp;&nbsp;5. Paid share as media intensity signal | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| &nbsp;&nbsp;Recommended covariate audit | [data_and_covariates.md](../plugins/causal-impact-campaign/references/data_and_covariates.md) |
| Step 4: Run Multi-Method Analysis | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;Why each method and when to use it | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;Cloud Run Speed Estimates | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;BigQuery Dataset Location | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;VI Stochasticity Warning | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;Consensus and Outlier Detection | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;Important: Dependency Conflict | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;Method 1: tfcausalimpact | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;Method 2: CausalPy | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;CausalPy model selection guide | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;Sensitivity analysis | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;Specification Curve Analysis (SCA) — full robustness sweep | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| Step 5: Validate | [validation.md](../plugins/causal-impact-campaign/references/validation.md) |
| &nbsp;&nbsp;Rolling backtests | [validation.md](../plugins/causal-impact-campaign/references/validation.md) |
| &nbsp;&nbsp;Placebo test (rolling backtest) | [validation.md](../plugins/causal-impact-campaign/references/validation.md) |
| &nbsp;&nbsp;Pre-period placebo test (MODEL CALIBRATION — CRITICAL) | [validation.md](../plugins/causal-impact-campaign/references/validation.md) |
| &nbsp;&nbsp;Scorecard | [validation.md](../plugins/causal-impact-campaign/references/validation.md) |
| &nbsp;&nbsp;Watch for problematic backtest windows | [validation.md](../plugins/causal-impact-campaign/references/validation.md) |
| Step 6: Interpret Honestly | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| &nbsp;&nbsp;The pre-period length question | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| &nbsp;&nbsp;Framing for clients | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| &nbsp;&nbsp;When the interval crosses zero (inconclusive ≠ null) | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| &nbsp;&nbsp;Recommendations to always include | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| Step 6b: Extension Analyses | [extension_analyses.md](../plugins/causal-impact-campaign/references/extension_analyses.md): summary list at the top |
| Step 7: Document | [deliverables.md](../plugins/causal-impact-campaign/references/deliverables.md) |
| Step 8: Client Deliverables (optional) | [deliverables.md](../plugins/causal-impact-campaign/references/deliverables.md) |
| &nbsp;&nbsp;Slide Deck (recommended for presentations) | [deliverables.md](../plugins/causal-impact-campaign/references/deliverables.md) |
| &nbsp;&nbsp;Scrolling Report (recommended for async sharing) | [deliverables.md](../plugins/causal-impact-campaign/references/deliverables.md) |
| &nbsp;&nbsp;Jupyter Notebook (for internal DS team) | [deliverables.md](../plugins/causal-impact-campaign/references/deliverables.md) |
| &nbsp;&nbsp;Interactive Explorer (recommended for client self-service) | [deliverables.md](../plugins/causal-impact-campaign/references/deliverables.md) |
| &nbsp;&nbsp;When to use which | [deliverables.md](../plugins/causal-impact-campaign/references/deliverables.md) |
| &nbsp;&nbsp;Masked period visualization (critical for reports) | [deliverables.md](../plugins/causal-impact-campaign/references/deliverables.md) |
| The Meta-Lesson: Subtract Before You Add | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| Claim Framing Guide (from adversarial review) | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| &nbsp;&nbsp;What to lead with (in all deliverables) | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| &nbsp;&nbsp;What NOT to lead with | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| &nbsp;&nbsp;Scorecard framing | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| &nbsp;&nbsp;The specification search trap | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| &nbsp;&nbsp;Synthetic data in charts | [interpretation_and_framing.md](../plugins/causal-impact-campaign/references/interpretation_and_framing.md) |
| Key Pitfalls to Avoid | [pitfalls.md](../plugins/causal-impact-campaign/references/pitfalls.md) |
| The Data-Prep Zero-Injection Trap (Case Study + Verification Recipe) | [date_mask_trap.md](../plugins/causal-impact-campaign/references/date_mask_trap.md) |
| Multi-Method Pipeline Gotchas (v1.4.0) | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;Unified output type | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;RDiT bandwidth sensitivity | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| &nbsp;&nbsp;Sensitivity spec generation | [modelling.md](../plugins/causal-impact-campaign/references/modelling.md) |
| Methodology Communication — Explaining Your Tests Honestly | [methodology_communication.md](../plugins/causal-impact-campaign/references/methodology_communication.md) |
| &nbsp;&nbsp;The `tfcausalimpact` p-value is NOT what you think | [methodology_communication.md](../plugins/causal-impact-campaign/references/methodology_communication.md) |
| &nbsp;&nbsp;Identification assumptions: state them, or you're not doing causal inference | [methodology_communication.md](../plugins/causal-impact-campaign/references/methodology_communication.md) |
| &nbsp;&nbsp;Three tests, three different questions — not three rungs of a ladder | [methodology_communication.md](../plugins/causal-impact-campaign/references/methodology_communication.md) |
| &nbsp;&nbsp;Diagnose, don't demote | [methodology_communication.md](../plugins/causal-impact-campaign/references/methodology_communication.md) |
| &nbsp;&nbsp;Worked example: Diagnose, don't demote on a real canonical spec | [methodology_communication.md](../plugins/causal-impact-campaign/references/methodology_communication.md) |
| &nbsp;&nbsp;Run the cheap diagnostic before you rewrite the story | [methodology_communication.md](../plugins/causal-impact-campaign/references/methodology_communication.md) |
| &nbsp;&nbsp;Common implementation gotchas for the placebo rank | [methodology_communication.md](../plugins/causal-impact-campaign/references/methodology_communication.md) |
| &nbsp;&nbsp;When single tests disagree, lead with spec curve robustness | [methodology_communication.md](../plugins/causal-impact-campaign/references/methodology_communication.md) |
| &nbsp;&nbsp;Language that won't survive contact with a client stats reviewer | [methodology_communication.md](../plugins/causal-impact-campaign/references/methodology_communication.md) |
| &nbsp;&nbsp;When in doubt: the multi-method ensemble is the honest summary | [methodology_communication.md](../plugins/causal-impact-campaign/references/methodology_communication.md) |
| Reference Sections | [benchmarks_and_methods.md](../plugins/causal-impact-campaign/references/benchmarks_and_methods.md): quick pointers at the top |
| Reference: Environment & Dependency Gotchas | [environment_gotchas.md](../plugins/causal-impact-campaign/references/environment_gotchas.md): summary at the top |
| References | [bibliography.md](../plugins/causal-impact-campaign/references/bibliography.md): key citations at the top |
