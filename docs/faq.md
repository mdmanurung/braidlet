# Frequently Asked Questions

## Why does `braidlet` take cell-level data directly instead of pseudobulks?
Pseudobulk summaries discard per-donor cell counts ($n_{sc}$), inverse library-depth moments
($\overline{\ell^{-1}}_{sc}$), and within-cell-type sums of squared errors (`SSE`). By streaming
raw cell-level counts in a single pass, `braidlet` estimates exogenous sampling variance
($v_{sc}$) free of cell-level mean–variance confounding, retains singleton observations
($n_{sc} = 1$), and aggregates sufficient statistics up any multi-tier cell ontology via exact
parallel-axis addition without reopening the HDF5 file.

## How do I run `braidlet` on large `.h5ad` files without high-memory nodes?
Pass the `.h5ad` file path (or `ad.read_h5ad(path, backed="r")`) directly to `bl.fit()`.
`braidlet` streams raw counts in bounded `8,192`-cell chunks (`16,384`-cell chunks for
`annotation_audit()`) into compact, immutable sufficient statistics and closes the HDF5 handle
immediately afterward. Save the detached model with `m.save("fit_dir")` and reload it offline
with `Braidlet.load("fit_dir")` to run `.variance()`, `.contrast()`, and `.telescoping()`
without reopening the `.h5ad` file.

## How does `braidlet` handle irregular cell ontologies?
`CellTypeTree` handles three common irregularities in multi-tier cell annotations:

- **Mixed-depth trailing missing values** (`NaN`, `"None"`, `"NA"`, `""`): terminal cell types
  annotated only at coarser tiers remain at their deepest annotated level; partially subdivided
  parent lineages assign unrefined cells to `{parent}::unspecified`; interior missing tiers
  raise a `ValueError`.
- **Self-parented labels** (for example, `"NK": "NK"`): solitary self-parented labels attach
  directly to the root, whereas self-parented lineages with named subtypes are qualified
  automatically to avoid cycles.
- **Duplicate labels across parent lineages** (for example, `"Prolif"` under both `CD4_T` and
  `CD8_T`): raise an error by default (`on_collision="error"`) or are qualified as
  `parent::child` when `on_collision="disambiguate"`.

## What is `P::other` in `m.contrast()` and `m.telescoping()`?
When a parent lineage $P$ contains $\ge 2$ well-supported fine subtypes and $\ge 2$ sparse
subtypes that fall below `min_donors_per_arm` individually but meet it jointly, `braidlet` pools
only those sparse subtypes into an explicit residual lineage category (`P::other`) using exact
parallel-axis sufficient statistics. This composite node retains 100% of cells without merging
rare populations into named sibling subtypes, is flagged with `is_composite=True`, and is
excluded from the leaf-level Benjamini–Hochberg false discovery rate (FDR) denominator.

## Should I use `batch_mode="adjust"` or `batch_mode="unadjusted"`?
Use the default `batch_mode="adjust"` whenever `batch_key` is available. When
$n_{\text{batches}} \ge 5$ (such as multi-pool or multi-site cohorts), `braidlet` fits
restricted maximum likelihood (REML) `(1|batch)` random effects in both the tree-structured
logistic-normal composition model and the three-level Gaussian expression mixed model. It
applies posterior random-effects batch adjustment while retaining conditional covariance under
the law of total variance, removing pool-level variance inflation without over-shrinking
biological variance in small batches ($m_b = 2\text{--}4$). Both `observed` and
`v_obs_unadjusted` are reported side by side.

## Does `annotation_audit()` modify contrast or variance estimates?
No. Soft-label averaging and confidence-threshold filtering can distort differential expression
and differential abundance estimates whenever classifier certainty varies across exposure groups
or batches. Instead, `m.annotation_audit(adata, ...)` runs as a non-destructive, four-mode
chunked diagnostic (`probs_obsm`, `conf_obs`, `tier_probs_obsm`, or `connectivities_obsp`) and
attaches boundary-spillover flags to `m.telescoping(audit=True)` without altering hard-label
estimates.

## How do HDProVI DRVI inputs and `MuData` objects work, and why is `score_source="raw_counts"` the default?
Pass a duck-typed `MuData` object (selecting the RNA modality via `modality="rna"`, with strict
barcode row alignment) or an `AnnData`/`.h5ad` path directly to `Braidlet.from_hdprovi_drvi()`
or `bl.fit(..., drvi=...)` without installing `mudata`, `hdprovi`, or `torch`. By default
(`score_source="auto"` $\to$ `"raw_counts"`), `braidlet` projects learned positive DRVI gene
scores onto raw UMI counts with L1 normalization so donor-level variance estimates, confidence
intervals, and *P* values remain free of variational shrinkage and cross-donor encoder
dependence. Opt-in neural posterior modes (`score_source="usage"` for consensus knockout usages
and `score_source="z"` for single-seed latent coordinates) remain available for exploratory
checks; both emit explicit warnings and set `posterior_caveat=True` because variational
shrinkage, `log1p` compression, non-zero inactive offsets, and cross-donor training coupling
preclude formal frequentist calibration.
