# Frequently Asked Questions

## Why does `braidlet` v1.0 take cell-level data directly instead of pseudobulks?
Pseudobulk summaries discard within-(donor, cell-type) cell counts $n_{sc}$, library-depth
moments $\overline{\ell^{-1}}_{sc}$, and within-cell-type dispersion `SSE`. Streaming raw cells
once lets `braidlet` fit exogenous Level-1 sampling variance $v_{sc}$, retain $n_{sc}=1$
singletons, and roll statistics up any multi-tier cell ontology via exact parallel-axis addition
without ever re-reading the HDF5 file.

## Do I need to run `bl.fit()` inside a high-memory node on 1M+ cells?
No. Pass an `.h5ad` path (or `ad.read_h5ad(path, backed="r")`) directly to `bl.fit()`. Cells
stream in `8,192`–`16,384`-row chunks into tiny immutable sufficient statistics (`4.38 GiB` peak
RSS on `1.25M`-cell OneK1K vs `54.07 GiB` in v0.9.0 — a `12.3×` RAM reduction — compressing
into a `1.9 MiB` detached bundle), and the HDF5 handle is closed immediately. Save the detached
model with `m.save("fit_dir")` and run `.variance()`, `.contrast()`, and `.telescoping()`
offline without touching the `.h5ad` file again.

## How does `braidlet` handle messy real-world ontologies (HLCA `NaN`, `"NK": "NK"`, DAG labels)?
`CellTypeTree` natively handles:
- Mixed-depth trailing missing tokens (`NaN`, `"None"`, `"NA"`, `""`): pure early leaves stay at
  their deepest annotated level; partially refined parents emit `{parent}::unspecified`; interior
  holes raise an informative `ValueError`.
- Self-parents (`"NK": "NK"`): lone self-parents attach directly to root; parents with sibling
  children qualify automatically without cycling.
- Duplicate labels across parents (e.g., `"Prolif"` under both `CD4_T` and `CD8_T`): raise by
  default (`on_collision="error"`) or disambiguate cleanly via `on_collision="disambiguate"`.

## What is `P::other` in `m.contrast()` and `m.telescoping()`?
When a parent lineage $P$ has $\ge 2$ well-supported fine leaves and $\ge 2$ arm-sparse rare
leaves that jointly meet `min_donors_per_arm`, `braidlet` pools only the rare leaves into an
explicit composite node `P::other` using exact parallel-axis sufficient statistics. `P::other`
preserves 100% of tissue mass without merging rare populations into named siblings, is flagged
with `is_composite=True`, and is excluded from the leaf-level BH-FDR denominator.

## Should I use `batch_mode="adjust"` or `batch_mode="unadjusted"`?
Use the default `batch_mode="adjust"` whenever `batch_key` is present. For $n_{\text{batches}} \ge 5$
(e.g., multi-pool atlases like OneK1K or Indonesia), `braidlet` fits REML `(1|batch)` random
effects in both TLN composition and Tree-BP activity, subtracting posterior batch BLUPs while
retaining Law-of-Total-Variance conditional covariance—removing pool inflation without deflating
biological variance in small batches ($m_b = 2\text{--}4$). Both `observed` and `v_obs_unadjusted`
are reported side by side.

## Does `annotation_audit()` modify my contrast or variance estimates?
Never. Soft-averaging or confidence-threshold censoring injects severe artificial DE/DA bias
whenever classifier certainty varies across disease or batch. `m.annotation_audit(adata, ...)`
runs strictly as a non-destructive 4-mode chunked diagnostic (`< 29 MiB` at 1.25M cells) and
flags bleed-fragile parent shifts in `m.telescoping(audit=True)`.
