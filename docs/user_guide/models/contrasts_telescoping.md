# Exposure Contrasts and Hierarchical Lineage Decomposition

{meth}`~braidlet.Braidlet.contrast` partitions exposure-associated shifts into cell-type
composition and cell-intrinsic gene expression across donors, while
{meth}`~braidlet.Braidlet.telescoping` decomposes each parent lineage's expression shift into
within-subtype expression changes versus fine-subtype compositional shifts.

:::{figure} figures/contrasts_telescoping_model.png
:align: center
:alt: Adaptive frontier selection with residual lineage pooling, exposure contrasts, and hierarchical lineage decomposition
:class: img-fluid

Overview of `m.contrast()` and `m.telescoping()`: adaptive frontier resolution with residual
lineage pooling (`P::other`, left), independent per-subtype expression testing (top right),
and bottom-up parent-to-child lineage decomposition (bottom right).
:::

## Configuring exposure contrasts (`m.contrast`)

Call `m.contrast(exposure, ref=..., contrast_groups=..., covariates=..., exposure_type=...)`
using a sample-metadata column name or an aligned `pandas.Series`:

- **Binary and continuous exposures (`exposure_type`)**: Leave `exposure_type="auto"` or set
  `"binary"` or `"continuous"` explicitly. For binary contrasts, set `ref` to the reference
  level or pass `contrast_groups=(ref, alt)` to compare two arms of a multi-level column. Pass
  nuisance covariates in `covariates=[...]` (column names or a DataFrame).
- **Adaptive resolution and `P::other` (`min_donors_per_arm`)**: `braidlet` counts unique
  biological donors per arm (`min_donors_per_arm=3` by default). Supported subtypes stay at
  full resolution; when at least two sparse siblings under parent `P` jointly meet the donor
  threshold alongside supported siblings, they are pooled into an explicit residual category
  (`P::other`, `is_composite=True`, `is_leaf=False`), retaining 100% of cells without
  inflating leaf-level Benjamini–Hochberg false discovery rate (FDR) control. Otherwise, the
  branch rolls up to `P`.
- **Longitudinal `(1|donor)` designs**: When `sample_key` was set in `bl.fit()`, `m.contrast()`
  automatically fits `(1|donor)` random-intercept models per subtype and clusters the
  wild-cluster bootstrap at the biological donor level. Each subtype's expression shift is
  estimated independently so differential expression in one lineage cannot leak into others.

## Hierarchical lineage decomposition (`m.telescoping`)

Call `m.telescoping()` after `m.contrast()` (or pass `exposure=...` directly; set `audit=True`
to attach annotation quality-control flags). From the adaptive frontier, `braidlet` recurses
bottom-up to split each parent lineage's expression shift into `child_intrinsic_shift` and
`sublineage_turnover_shift`:

- **Binary vs. continuous mode**: Binary contrasts decompose the midpoint shift between arms;
  continuous contrasts compute the scale-invariant per-unit derivative of conditional subtype
  proportions. Both modes report `parent_pairing_gap` (direct parent regression minus the
  bottom-up sum), capturing exposure-associated shifts in within-parent abundance–expression
  coupling.
- **Descriptive scope**: This decomposition is strictly algebraic and descriptive. A large
  fine-subtype compositional shift is compatible with either physical replacement of
  subpopulations or transcriptional state transitions across expression-defined boundaries,
  and does not establish causal mediation or lineage fate.
