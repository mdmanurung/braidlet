# Frequently Asked Questions

## Why does `braidlet` v1.0 take cell-level data directly instead of pseudobulks?
Pseudobulk summaries discard per-donor cell counts ($n_{sc}$), inverse library-depth moments
($\overline{\ell^{-1}}_{sc}$), and within-cell-type sums of squared errors (`SSE`). By streaming
raw cell-level counts in a single pass, `braidlet` estimates exogenous sampling variance
($v_{sc}$) free of cell-level mean–variance confounding, retains single-cell entries
($n_{sc}=1$), and aggregates sufficient statistics up any multi-tier cell ontology via exact
parallel-axis addition without re-reading the HDF5 file.

## Do I need to run `bl.fit()` inside a high-memory node on 1M+ cells?
No. Pass an `.h5ad` file path (or `ad.read_h5ad(path, backed="r")`) directly to `bl.fit()`.
Cells stream in `8,192`–`16,384`-row chunks into compact, immutable sufficient statistics, and
the HDF5 handle closes immediately afterward. On the `1.25M`-cell OneK1K cohort, memory peaks at
`2.72 GiB` RSS during curated gene-set streaming (`8.93 GiB` full-suite peak), versus `54.1 GiB`
in v0.9.0. Save the detached model with `m.save("fit_dir")` and run `.variance()`, `.contrast()`,
and `.telescoping()` offline without reopening the `.h5ad` file.

## How does `braidlet` handle messy real-world ontologies (HLCA `NaN`, `"NK": "NK"`, DAG labels)?
`CellTypeTree` handles three common irregularities in multi-tier cell ontologies:
- **Mixed-depth trailing missing values** (`NaN`, `"None"`, `"NA"`, `""`): terminal cell types
  annotated only at coarser tiers remain at their deepest annotated level; partially subdivided
  parent lineages assign unrefined cells to `{parent}::unspecified`; internal missing tiers
  raise a `ValueError`.
- **Self-parented labels** (`"NK": "NK"`): solitary self-parented labels attach directly to the
  root, whereas self-parented lineages with named subtypes are qualified automatically to avoid
  cycles.
- **Duplicate labels across parent lineages** (for example, `"Prolif"` under both `CD4_T` and
  `CD8_T`): raise an error by default (`on_collision="error"`) or are qualified as
  `parent::child` via `on_collision="disambiguate"`.

## What is `P::other` in `m.contrast()` and `m.telescoping()`?
When a parent lineage $P$ contains $\ge 2$ well-supported fine subtypes and $\ge 2$ rare
subtypes that are sparse within exposure arms individually but jointly meet `min_donors_per_arm`,
`braidlet` pools only those rare subtypes into an explicit residual lineage category (`P::other`)
using exact parallel-axis sufficient statistics. This composite node maintains 100% cell
retention without merging rare populations into named sibling subtypes, is flagged with
`is_composite=True`, and is excluded from the leaf-level Benjamini–Hochberg false discovery rate
(BH-FDR) denominator.

## Should I use `batch_mode="adjust"` or `batch_mode="unadjusted"`?
Use the default `batch_mode="adjust"` whenever `batch_key` is available. When
$n_{\text{batches}} \ge 5$ (for example, multi-pool cohorts such as OneK1K or Indonesia),
`braidlet` fits restricted maximum likelihood (REML) `(1|batch)` random effects in both the
tree-structured logistic-normal compositional model and the three-level Gaussian expression mixed
model. It applies posterior random-effects batch adjustment while retaining the conditional
covariance given by the law of total variance, removing pool-level inflation without deflating
biological variance in small batches ($m_b = 2\text{--}4$). Both `observed` and
`v_obs_unadjusted` estimates are reported side by side.

## Does `annotation_audit()` modify my contrast or variance estimates?
No. Soft-label averaging and confidence-threshold filtering introduce substantial artificial
differential expression and differential abundance bias whenever classifier certainty varies by
disease status or batch. Instead, `m.annotation_audit(adata, ...)` runs strictly as a
non-destructive, 4-mode chunked diagnostic (`0.2 MiB` RSS increase at 1.25M cells) and flags
parent-lineage shifts sensitive to cross-label spillover in `m.telescoping(audit=True)`.
