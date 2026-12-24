# Insights: the optional first pass

## Step 0 — optional first pass with a specified outcome

[Review the columns](before-the-first-fit.md) and supply only eligible
predictors and the outcome on development rows. If an agent cannot justify
the numeric order of a code, avoid interpreting a slope on that code.

`mboostrs.insights(df, response)` runs screen → fit → diagnose → propose in
one call and returns a ranked list of `Finding`s (`.finding`,
`.effect_size`, `.uncertainty`, `.basis`, `.next_action`). `basis="measured"`
means the effect was fitted and scored on held-out folds; `"detected"` means
structure was found in a residual without fitting that structure.
`.uncertainty` is None where nothing was measured. An effect that turns is
labelled by its shape (`U-shaped`, `inverted U-shaped`, `non-monotone`), not
as increasing or decreasing. Under a Gaussian fit the residual spread is
tested against each numeric column and the fitted value, and a column that
moves it is named. Treat each
finding as a hypothesis to check. A measured term's `effect_size` is
its held-out gain in the loss units (squared response units for a Gaussian
fit), not its effect on the response; read the effect from a fitted model. Pass `family=`
explicitly for a binary or count response. For counts over unequal exposures,
pass `offset=`, the logarithm of the exposure or the name of the column that
holds it. When no column has an effect alone, `insights` screens every pair and
reports the ones that do as `"detected"`.
