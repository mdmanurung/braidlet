# Annotation Audits, External Bridges, and HDProVI DRVI

`braidlet` separates cell-type inference from annotation quality control: primary estimates
always use discrete cell labels and are never altered by soft probabilities or confidence
filtering. Instead, {meth}`~braidlet.Braidlet.annotation_audit` quantifies assignment
uncertainty non-destructively, {meth}`~braidlet.Braidlet.bridge` aligns external result
tables, and {meth}`~braidlet.Braidlet.from_hdprovi_drvi` ingests HDProVI DRVI programs.

:::{figure} figures/audit_and_bridges_model.png
:align: center
:alt: Four-mode chunked annotation audit and external differential expression, differential abundance, Milo, and LEMUR adapters
:class: img-fluid

Overview of four-mode chunked streaming in `m.annotation_audit()` (left) and external-tool
adapters in `m.bridge()` (right).
:::

## Four-mode annotation audit (`m.annotation_audit`)

Call `m.annotation_audit(adata, ...)` (or pass `audit_*` arguments during `bl.fit()`) to
stream cells in chunks using one of four uncertainty inputs:

1. **`probs_obsm`**: Leaf assignment probabilities (DataFrame columns aligned by label),
   computing top-two confidence margins, per-tier entropy, directed cross-label spillover,
   and expression leakage bounds.
2. **`conf_obs`**: Mapping of `{tier: obs_column}` holding per-tier scalar confidence scores
   (for example, Azimuth mapping scores).
3. **`tier_probs_obsm`**: Mapping of `{tier: obsm_key}` holding per-tier probability marginals
   (for example, `schist`), with an automatic cross-tier marginal coherence check.
4. **`connectivities_obsp`**: Sparse nearest-neighbor graph estimating local boundary mixing
   without calibrated probabilities (`calibrated_probs=False`).

Supply `cell_scores` to estimate within-leaf expression-versus-uncertainty slopes, inspect
`audit.recommended_frontier` for an advisory unconfounded resolution, and pass `audit=True` to
`m.telescoping()` to attach `clean`, `caution_bleed`, or `artifact_risk` flags. In v1.1, when
`covariates` or `batch_key` contain missing values, `annotation_audit()` drops only affected
samples with a warning rather than discarding all covariates.

## Ecosystem bridges (`m.bridge`)

Call `m.bridge(de=..., da=..., milo=..., milode=..., lemur=...)` to compare `braidlet`
outputs against external tools and plot concordance with {func}`~braidlet.pl.bridge`:

- **Differential expression (`de`)**: `PyDESeq2` (`dict[cell_type, DataFrame]`, `MultiIndex`,
  or DataFrame), `DESeq2`, `dreamlet`, `edgeR`, `scanpy`, and `HDProVI` (auto-unwrapping
  `{"rna": df, "protein": df}` dicts).
- **Differential abundance (`da`)**: `crumblr`, `scCODA`, `propeller`, and `HDProVI`.
- **Neighborhood analyses**: `Milo` (`nhood_adata.obs` or `mdata["milo"].obs`), `miloDE`, and
  `LEMUR` (`find_de_neighborhoods`).

## HDProVI DRVI programs (`from_hdprovi_drvi`)

Use {meth}`~braidlet.Braidlet.from_hdprovi_drvi` (or `bl.fit(..., drvi=...)`) to fit multi-seed
`consensus_drvi_programs()` or single-seed `get_split_effects()` outputs without installing
`hdprovi`, `torch`, or `mudata`. Duck-typed `MuData` inputs are row-aligned to `mdata.obs`
for `modality` (default `"rna"`). Under `score_source="auto"` (default), positive gene weights
project onto raw UMI counts (`"raw_counts"`) for formal donor-level inference; `"usage"`
(consensus) and `"z"` (single-seed) are opt-in neural posterior modes that emit a caveat
warning. Pair with {func}`~braidlet.tl.adapt_hdprovi_split_tests` to align
`HDProVI.test_split_effects()` tables alongside `braidlet` contrasts.
