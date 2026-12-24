# Findings document and client deliverables (Steps 7 and 8)

**Read this when:** you are writing the findings document, a deck, a report or an interactive explorer.

## Step 7: Document

Produce a markdown findings document with this structure:

```markdown
# [Client] [Campaign] — Causal Impact Analysis Findings

## 1. Executive Summary
   - Headline numbers: cumulative effect, relative %, CI, p-value, probability
   - One-paragraph interpretation

## 2. Data
   - Sources, date ranges, key metrics table
   - Analysis windows (pre-period, intervention, post)

## 3. Methodology
   - Approach explanation (accessible to non-technical readers)
   - Both methods described
   - Covariate table with correlations and rationale

## 4. Results
   - Primary model results
   - Cross-method comparison table
   - Sensitivity analysis table (all covariate bundles)

## 5. Validation
   - Backtest summary
   - Placebo test result
   - Scorecard

## 6. Interpretation
   - What we can confidently say
   - What we cannot claim
   - Why significance was/wasn't achieved

## 7. Recommendations
   - For the client (future campaign design)
   - For this analysis (next steps)

## 8. Files Reference
   - All scripts and plots generated

## 9. Technical Notes
   - Dependencies, auth, model config
```

## Step 8: Client Deliverables (optional)

If the work is client-facing, produce polished visual deliverables in addition to the markdown
findings doc. Two formats work well:

### Slide Deck (recommended for presentations)
An interactive HTML slide deck with keyboard/touch navigation. 10 slides covering:
title, key metrics, counterfactual chart, mechanism (traffic vs conversion), decomposition,
channel split, persistence, robustness, transparency/scorecard, recommendations.

Use the **`frontend-design` skill** for distinctive, production-grade HTML. Specify the
data points, sections, and audience (non-technical marketing team). Key design notes:
- Use fade+scale transitions (not directional translateX — causes backwards navigation bugs)
- Include keyboard (arrow keys, spacebar) and touch swipe navigation
- Dark title slide, light content slides
- Embed charts as SVG (no external image dependencies)

### Scrolling Report (recommended for async sharing)
A single-page HTML report with scroll-triggered animations. Same content as the deck but
in a continuous format. Better for emailing to stakeholders who will read at their own pace.

### Jupyter Notebook (for internal DS team)
A reproducible notebook with full code, diagnostics, and commentary. Separate audience from
the client deliverables — include model diagnostics, correlation heatmaps, and validation
details that would overwhelm a non-technical reader.

### Interactive Explorer (recommended for client self-service)

A single self-contained HTML file with Plotly.js charts and pre-computed scenario data embedded
as JSON. The client opens it in their browser — no server, no install, works offline after first
load. This is the **highest-impact deliverable** because it lets the client explore robustness
themselves rather than trusting a static summary.

**Architecture:** One HTML file containing:
- CSS design system (reuse from slide deck/report)
- Plotly.js loaded via CDN
- All scenario data embedded as a `const DATA = {...}` JSON object in a `<script>` tag
- JavaScript event handlers for dropdowns, tabs, and card clicks

**5 interactive sections:**

| Section | Interaction | What updates |
|---|---|---|
| Hero + Spec Selector | Dropdown to select model specification | Headline $, %, p-value, confidence badge, all metric cards |
| Counterfactual Chart | Plotly.js zoom/hover/pan + CI band toggle | Interactive time series (observed vs predicted) |
| Method Comparison | Clickable method cards | Horizontal bar chart with CI error bars, method description |
| Effect Decomposition | Metric cards with animated probability bars | CR, Transactions, Revenue, AOV breakdown |
| Channel & Persistence | Tabbed view (persistence / paid vs organic) | Bar charts + summary metrics per tab |

Plus a **validation scorecard** table with pass/borderline/fail indicators.

**Data to pre-compute and embed as JSON:**

```javascript
const DATA = {                 // every number below is made up
  specs: {
    // One entry per model specification (typically 6-8)
    best: {
      name: "Recommended spec name",
      effect: 1200,         // cumulative $
      daily: 300,           // daily avg $
      relative: 12,         // relative % lift
      pval: 0.04,
      probPos: 96,
      ciLow: -200,
      ciHigh: 2600,
      sig: true,            // two-sided p < 0.05?
      sigLabel: "p < 0.05",
      preStart: "2025-01-06",
      note: "Human-readable description of this spec"
    },
    // ... repeat for each sensitivity spec
  },
  methods: {
    // One entry per analysis method
    bsts:      { name: "...", effect: N, ciLow: N, ciHigh: N, desc: "...", metric: "...", pval: "..." },
    rdit:      { ... },
    causalpy:  { ... },
    conformal: { ... }
  },
  timeseries: {
    // Daily arrays for the counterfactual chart
    dates: ["2025-06-01", ...],
    observed: [1100, ...],
    predicted: [1000, ...],
    ciUpper: [1400, ...],
    ciLower: [600, ...]
  }
};
```

**Key implementation notes:**
- **Per-method prediction lines:** Each method can return its own counterfactual series via
  `return_series=True`. BSTS returns full pre+post predictions; RDiT returns local regression
  within bandwidth (null outside); CausalPy returns posterior predictive mean. Store as
  `per_method_series = { method_id: { dates, predicted, upper?, lower? } }` alongside the
  primary `chart_series`. Render with distinct colors (BSTS teal, RDiT orange, CausalPy purple).
  Add an "Uplift from" dropdown to select which method's counterfactual drives the uplift arrow.
- **Data size:** Daily granularity × ~30 days around intervention × a few scenarios = tiny (<100KB JSON).
  The Plotly.js CDN (~3.5MB) is the main dependency — cached after first load.
- **Counterfactual data source options:**
  1. **Best:** Extract `ci.inferences` from the tfcausalimpact run (observed, preds, preds_lower, preds_upper)
     and save as CSV/JSON during the analysis step.
  2. **Fallback:** Generate synthetic counterfactual = observed − (daily_effect estimate) for the promo period.
     Less precise but sufficient for interactive exploration.
- **Spec selector:** Updates all metrics simultaneously with a fade animation — gives the client an intuitive
  sense of how stable the result is across specifications.
- **Method comparison chart:** Horizontal bar chart with error bars. A red dashed zero-effect line makes it
  visually obvious whether each method's CI excludes zero.
- **Decomposition bars:** Animated on scroll using IntersectionObserver — fills the probability bars
  (e.g., "83% prob+" → bar fills to 83%) when the section scrolls into view.
- **Scroll-triggered sections:** Use `IntersectionObserver` with `threshold: 0.15` to fade in sections.
  Same pattern as the static report.

**When to extract daily predictions (preferred):**
After running the BSTS model in Step 4, save the inference arrays:

```python
# After CausalImpact fit
inf = ci.inferences
export_df = pd.DataFrame({
    'date': inf.index,
    'observed': inf['response'],
    'predicted': inf['preds'],
    'ci_lower': inf['preds_lower'],
    'ci_upper': inf['preds_upper']
})
export_df.to_csv('counterfactual_data.csv', index=False)
# Then embed this CSV as JSON in the interactive HTML
```

**Use the `frontend-design` skill** for the HTML/CSS to ensure production-grade visual quality.
Pass it the data structure, section layout, and design system (fonts, colours) from the existing
static deliverables.

### When to use which

| Format | Audience | Best for |
|---|---|---|
| **Interactive explorer** | **Client self-service** | **Email/share link — client explores robustness themselves** |
| Slide deck | Client meeting | Live presentation, screen sharing |
| Scrolling report | Client async | Email attachment, static self-service reading |
| Jupyter notebook | Internal DS team | Verification, iteration, collaboration |
| Markdown findings | Internal (analyst-style) | Quick sharing, PR review, documentation |

### Masked period visualization (critical for reports)

When masking is used (excluding winter periods), all output charts MUST visually
show which dates were masked. Without this, users assume the model trained on all plotted data.

**Implementation pattern (Plotly.js):**
```javascript
// Add orange shaded rectangles for each masked period
maskedRanges.forEach(function(r) {
  shapes.push({
    type: "rect", x0: r.start, x1: r.end, y0: 0, y1: 1,
    yref: "paper", fillcolor: "rgba(255,152,0,0.12)", line: { width: 0 }
  });
});
// First masked band gets a text label
annotations.push({
  x: maskedRanges[0].start, y: 0.98, yref: "paper",
  text: "Masked (not used for training)",
  showarrow: false, font: { size: 10, color: "#e8710a" }
});
```

**Also include:**
- Config summary banner showing mask mode + training day count
- Callout box explaining what masking means and why it was applied
- Legend distinguishing: Pre-period (blue), Masked (orange), Intervention (red)

This pattern applies to any form of data subsetting — not just winter masking.
