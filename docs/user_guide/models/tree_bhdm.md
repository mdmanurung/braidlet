# Cell-Level Hierarchical Mixed Model

{func}`~braidlet.fit` streams raw counts or pre-computed cell scores in one chunked pass into
immutable leaf-level sufficient statistics and immediately detaches the input `AnnData`,
`MuData`, or `backed="r"` `.h5ad` file handle. From the resulting {class}`~braidlet.Braidlet`
object, `m.variance()` partitions donor-level variation across any cell-type hierarchy into
cell-type composition and cell-intrinsic gene expression.

:::{figure} figures/tree_bhdm_model.png
:align: center
:alt: Schematic of the braidlet cell-level hierarchical mixed model
:class: img-fluid

Overview of the `braidlet` hierarchical mixed model: node-wise tree-structured composition
(left), three-level global, branch, and leaf expression effects (right), and tier-invariant
variance partitioning across ontology levels (bottom).
:::

## Fitting a model (`bl.fit`)

Pass an `AnnData`, duck-typed `MuData` (`modality="rna"` by default), or `.h5ad` path to
`bl.fit(adata_or_path, donor_key, identity_key, ...)` (or call
{meth}`~braidlet.Braidlet.from_scores` for pre-computed score matrices):

- **Feature inputs**: Supply curated `gene_sets` (dict or `.gmt` path), individual `genes`,
  pre-computed `scores_obsm` or `scores_obs`, an HDProVI DRVI bundle via `drvi=...`, or
  `programmes="auto"` (or an integer rank) to discover donor gene programs upstream.
- **Multi-tier `CellTypeTree`**: Pass a single column or an ordered coarse-to-fine list in
  `identity_key=[L1, L2, ...]`, or pass a child-to-parent mapping via
  `identity_tree={child: parent}`. `CellTypeTree` handles uneven depths, trailing missing
  labels (`Parent::unspecified`), and self-parent entries; set `on_collision="disambiguate"`
  (default `"error"`) when distinct branches share a label.
- **Longitudinal designs (`sample_key`)**: Set `donor_key` to the biological donor and
  `sample_key` to the visit or library identifier. When multiple samples share a donor,
  `braidlet` automatically models repeated-measures `(1|donor)` correlation in both
  composition and expression.
- **Batch metadata and offline reuse**: Pass `batch_key` to retain batch labels for
  downstream adjustment, and call `m.save(dir)` / `Braidlet.load(dir)` to query the detached
  model offline.

## Multi-tier variance partitioning (`m.variance`)

Calling `m.variance(tier="all", batch_mode="adjust")` decomposes total observed donor
variance into four additive components, $V_{\text{obs}} = C + A + I + \Delta$: cell-type
composition ($C$), cell-intrinsic gene expression ($A$), independent composition–expression
interaction ($I$), and donor-level abundance–expression coupling ($\Delta$).

- **Ontology tiers (`tier`)**: Pass `tier="all"` to evaluate every tier in `m.tree.tier_names`
  (or pass a single tier name). Because coarse tiers aggregate the same leaf-level posterior,
  $V_{\text{obs}}$ is conserved across tiers while variance shifts between $C$ and $A$.
- **Batch adjustment (`batch_mode`)**: Use `batch_mode="adjust"` (default when `batch_key` is
  set) to remove random `(1|batch)` variance while preserving conditional posterior covariance
  in small batches, or `batch_mode="unadjusted"` for unadjusted cohort variance.
- **Stratified runs (`by`)**: Pass a categorical column in `by=...` to fit each stratum
  independently without sharing information across strata.
- **Sparse and exact-zero stability (v1.1)**: Variance-form tree belief propagation and a
  scale-aware leaf variance floor keep estimates numerically stable and prevent variance
  inflation in inactive cell types when sparse programs contain exact-zero leaves.
