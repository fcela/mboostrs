# Screening columns and drafting a specification (steps 1 and 2)

## Step 1 — Screen the columns: `column_screen`

What it does: for each numeric, boolean, or categorical column, the Rust core
measures how much response variance a straight line (`linear_r2`), a curve
(`curve_r2`, binned means adjusted for df) and the best single step
(`step_r2`) explain marginally, plus Pearson/Spearman correlation, skewness
and distinct counts.

What the output looks like: a frame sorted by `curve_r2`, one row per column,
with `curvature = curve_r2 - linear_r2`, `step_share` (what the step adds
relative to the curvature), and a `hint` — `"none"` (curve explains under
1%), `"levels"`, `"line"`, `"step"` or `"curve"`.

[Review every column](before-the-first-fit.md) before this step. Screen
eligible training predictors only. Keep row keys, split-only fields,
answer-derived features and information unavailable at prediction time
outside the screen. For categorical columns the screen uses numeric codes.
Correlations and thresholds on arbitrary codes have no substantive order.

Use hints to propose comparisons. A step suggests trying a tree, a curve a
smooth, and a line a linear effect. Check these suggestions against units,
timing and the analyst’s restrictions. A weak marginal score can hide a
conditional effect. Reconsider it when looking at residuals.

## Step 2 — Draft a specification: `classify_columns` / `suggest_terms`

`classify_columns` returns a `ColumnKind` per column. Check its `term`,
`reason` and `alternatives` against the role you recorded. The same integers
could count visits, encode ordered severity or identify a clinic.
`label_evidence` uses the response on eligible columns and can be
inconclusive or unavailable. It cannot establish what was measured.

Use `mb.suggest_terms(train, response="y")` on a reviewed frame to get a
draft right-hand side. Inspect each term before fitting. For an unordered
group, use consistent string labels or an explicit `brandom` term when
appropriate. Keep a count numeric if predictions need to extend to unseen
counts. Recheck interactions and spread terms for accidental arithmetic on
codes. Document departures from the automatic draft.

Effective degrees of freedom affect learner selection. `bbs` defaults to
df=4, while unpenalized `bols` uses the degrees of freedom implied by its
design. Match complexity where appropriate. Trees take `maxdepth` and
have no `df` argument. Compare a tree and a smooth on held-out risk.

**Location.** When two columns are coordinates (`x` and `y`, `lat` and `lon`,
`easting` and `northing`), `suggest_terms` fits each one alone and says so in
its reason. When the location effect is patchy (the response changes between
regions with sharp edges, such as flood zones or river bends) or has
boundaries, compare `btree(x, y, maxdepth=3)` with `bspatial(x, y)` on
held-out risk: the tree places cut points on both coordinates, and the surface
smooths across the edges. Set depth explicitly so the comparison is reproducible.
`insights()` reports when a coordinate tree beats a fitted `bspatial` by more
than its paired fold standard error. To see the regions a fitted joint tree
found, `GAMBoostModel.plot_btree_partition()` draws them as a heatmap and
`btree_partition_table()` lists each leaf with its bounds and contribution;
`btree_splits()` gives the raw cutpoints.

To challenge the draft, compare it with `mb.autofit(data, response)`, an
automatic baseline that chooses the family and the stages by cross-validation. Pass only reviewed inputs and the chosen response. Inspect the fitted
stages and their terms. Use an explicit formula when the analyst has fixed
the family or shape.
