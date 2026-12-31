# Frequently asked questions

This section answers common questions about experimental design, input matrices, and interpreting
`braidlet` diagnostics. Didn't find what you need? Open a question on the
[GitHub issue tracker](https://github.com/mdmanurung/braidlet/issues).

## What is the difference between `batch_key` and `covariate_keys`?

Both `batch_key` and `covariate_keys` specify donor-constant technical or clinical variables in
`adata.obs`, but they play distinct roles and should typically be used **together** when a batch
or site variable is present:

- **`batch_key`** (single column, e.g., sequencing site, pool, or study cohort) controls:
  - **Batch-blocked permutations** in {func}`~braidlet.tl.pairing_permutation_test`, ensuring
    `delta_perm_p` tests donor pairing strictly *within* batches rather than confounding batch
    mean differences with biological pairing.
  - **Batch-stratified sensitivity** in {func}`~braidlet.tl.batch_stratified_decomposition`
    (`Analysis.batch_sensitivity`), setting `batch_flag=True` whenever pooling within batches
    shifts $\Delta$ by more than `10%` of observed variance or reverses its sign above the noise
    gate.
  - **Within-batch covariance pooling** in {func}`~braidlet.coexpression` when
    `batch_mode="pool"`.
- **`covariate_keys`** (list of categorical or continuous columns, e.g.,
  `["Site", "sex", "age"]`) controls linear nuisance regression:
  - Residualised out of donor means during unsupervised programme discovery in
    {func}`~braidlet.tl.discover_programmes`.
  - Included as centred nuisance covariates in DerSimonian–Laird WLS and `(1|donor)` GLS
    contrast models in {func}`~braidlet.contrast`, as well as in built-in
    {func}`~braidlet.pseudobulk_de` and {func}`~braidlet.differential_abundance`.

If `Site` is a batch factor in a multi-centre cohort, pass **both** `batch_key="Site"` and
`covariate_keys=["Site", "sex"]`.

## Why does `braidlet` require raw counts, and when can I pass `normalized=True` or `use_raw=True`?

Unsupervised programme discovery ({func}`~braidlet.analyse` with `scores_obsm=None` and
`gene_sets=None`) requires nonnegative raw UMI counts so that pooled `scran` deconvolution
({cite:p}`Lun2016`), donor log-library-size residualization, and finite-cell sampling variance
estimation operate on an exact count scale without log-normalisation distortion.

- If raw counts live in a Scanpy layer or `adata.raw`, pass `layer="counts"` or `use_raw=True`.
- If you only have pre-normalised log expression, you can still score curated gene sets
  (`bl.analyse(..., gene_sets=..., normalized=True)`), supply pre-computed cell scores
  (`scores_obsm="X_scores"`), or run {func}`~braidlet.coexpression` with `normalized=True`
  (note that raw-count quadratic depth adjustment is automatically disabled under
  `normalized=True`).

## When should I use `rare_identity_strategy="shrink"` instead of `"drop_donors"`?

- **`"drop_donors"` (default)** enforces complete-case support (`>= min_cells` cells in every
  identity for every retained donor). This is exact and parameter-free on coarse lineages
  (e.g., 6 major PBMC lineages where 90–100% of donors are retained).
- **`"shrink"`** should be used on fine-grained annotations (12–42+ subtypes containing rare
  populations such as `cDC1`, `ASDC`, `pDC`, or `Plasmablast`), where complete-case filtering
  typically discards 70–100% of donors. `"shrink"` applies strictly within-stratum
  Dirichlet–Multinomial and Gaussian–Gaussian Empirical-Bayes BLUP shrinkage paired with
  `posterior=True` variance expectation, retaining 100% of donors without cross-stratum leakage.
  Inspect `eb_delta_attenuation` in `Analysis.components` and `diagnostics["eb_shrink"]` to check
  shrinkage intensity.

See {doc}`/user_guide/models/eb_shrinkage` for mathematical details and calibration bounds.

## Why did `contrast()` exclude some identities, or why does `coexpression()` return `NaN` for some gene pairs?

Both behaviors are intentional statistical guards rather than errors:

- **Zero-fill-free contrasts**: {func}`~braidlet.contrast` never imputes zero expression when an
  identity lacks estimable donors in one group or becomes collinear with many batch dummies.
  Instead, it restricts the Shapley / Kitagawa–Oaxaca split to the renormalised subset of
  estimable identities $\mathcal{E}_j$ and records `excluded_identities` and
  `excluded_fraction_mass` in `Contrast.diagnostics`. Always check `excluded_fraction_mass`
  before interpreting contrasts with many nuisance covariates.
- **SNR floor in `coexpression()`**: Features whose noise-corrected donor variance falls below
  `5%` of their raw donor variance (`SNR < 0.05`) are masked to `NaN` rather than dividing by
  near-zero variance noise and producing unstable correlations exceeding `[-1, 1]`.

## What is the difference between `batch_mode="block"` and `batch_mode="pool"` in `coexpression()`?

- **`batch_mode="block"` (default)** only restricts the optional `r_Delta` permutation test to
  permute within `batch_key` blocks; point correlations (`r_obs`, `r_C`, `r_A`, `r_Delta`) and
  jackknife SEs are computed across all donors in the stratum and may reflect batch shifts
  (an explicit warning is logged in `Coexpression.diagnostics`).
- **`batch_mode="pool"`** computes exact covariance components (`C`, `A_intra`, `A_inter`, `I`,
  `Delta`) and per-identity attribution tensors strictly *within* each valid batch
  (`>= min_donors`) and pools them by degrees of freedom, paired with exact covariance-pooled
  leave-one-subject-out (or leave-batch-out for 2-donor batches) jackknife SEs. Use
  `batch_mode="pool"` whenever comparing cohorts across multiple sequencing batches or pools.

## Why did `composition_share` increase sharply when switching from coarse lineages to fine subtypes?

Because the partition between **composition** and **activity** is defined *relative to the
supplied cell-type ontology* (`identity_key`). If a coarse compartment (`CD8_T`) actually shifts
through turnover between two subtypes (`CD8 Naive` $\to$ `CD8 TEM` / `GZMH+`), a coarse
analysis classifies that turnover as within-`CD8_T` activity, whereas a fine annotation
classifies it as composition. Pass `coarse_identities={fine: coarse}` to
{func}`~braidlet.analyse` or {func}`~braidlet.contrast` to quantify this shift automatically
(`resolution_flag=True` when $|\Delta\text{composition\_share}| > 0.10$).

## How do I analyse a >1 million cell `.h5ad` without running out of memory?

1. Open the file in backed mode: `adata = anndata.read_h5ad("atlas.h5ad", backed="r")`.
2. Keep `n_genes=3000` (or `2000` for ultra-high-donor × fine-subtype grids) and pass
   `rare_identity_strategy="shrink"`.
3. Both `size_factors="scran"` and `size_factors="library"` stream the count matrix in bounded
   chunks. Peak RSS is governed primarily by dense `(n_donors, n_identities, n_genes)` donor
   sufficient-statistic tensors (e.g., ~48 GiB for 500k cells across 981 donors × 28 subtypes ×
   35,528 genes; see {doc}`/user_guide/background/benchmarks_and_validation`).
