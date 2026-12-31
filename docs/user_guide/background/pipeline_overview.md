# Pipeline Overview

`braidlet` v1.0 runs one unified cell-level **Tree-Structured Bilinear Hierarchical Mixed Model
(Tree-BHDM)** directly on raw single-cell cohorts without upstream pseudobulking.

## End-to-end stages

1. **Single-pass extract-and-detach streaming (`bl.fit`)**: Streams in-RAM or `backed="r"`
   `AnnData` chunks once via Chan's online merge into immutable leaf sufficient statistics
   `(counts, sums, sse, sum_inv_lib)` and immediately detaches `adata` (`4.38 GiB` peak RSS on
   `1.25M`-cell OneK1K vs `54.07 GiB` in v0.9.0; `1.9 MiB` saved bundle). Supports curated `gene_sets` (dict or `.gmt`), Stage-1 OOF `DonorProgrammes`,
   `scores_obsm`, `scores_obs`, or individual `genes`.
2. **Multi-tier ontology (`CellTypeTree`) & exogenous Level-1 noise**: Supports 1–5+ tiers from
   `identity_key=[L1, L2, ...]` or `identity_tree={child: parent}` (handling HLCA/Perez
   trailing missing values, self-parents, same-label unary contraction, and DAG collisions).
   Exact parallel-axis roll-up populates all ancestors in `< 1 ms`. Exogenous Level-1 variance
   $v_{sc,r} = (\hat a_{cr}\overline{\ell^{-1}}_{sc} + \hat b_{cr}) / n_{sc}$ retains
   $n_{sc}=1$ singletons without donor-`SSE` endogeneity.
3. **Tree-Logistic-Normal (TLN) composition & Tree-BP activity**: Node-wise Helmert ILR
   Multinomial-Logistic-Normal fits (`O(m d^3)` block-Woodbury Laplace-EM) and Global + Branch
   + Leaf Tree-BP activity fits (`O(L)` / `O(M m^3)` Woodbury EM) share exchangeable group
   correlation $R_g(\rho)$ for longitudinal `(1|donor)` and REML `(1|batch)`.
4. **Tier-invariant variance partitioning (`m.variance`)**: Full $L \times L$ Bayesian
   posterior expectation of $V_{\text{obs}} = C + A + I + \Delta$, conserving $V_{\text{obs}}$
   identically across all tiers (`< 1e-12`) with exact 4-term tier transfers
   ($\Delta C + \Delta A + \Delta I + \Delta\Delta = 0$) and Law-of-Total-Variance BLUP batch
   adjustment (`batch_mode="adjust"`).
5. **Zero-leakage contrasts & bottom-up telescoping (`m.contrast`, `m.telescoping`)**: Walks
   top-down by unique biological donor support into adaptive frontier $\mathcal{F}$ + explicit
   `P::other` residual pooling (`excluded_fraction_mass == 0.0`), pairs strictly univariate
   `Z`-fitted WLS/GLS activity shifts with Louis observed-information EM wild-cluster bootstrap
   p-values, and recurses bottom-up to separate child intrinsic activation from sub-lineage
   turnover.
6. **Non-destructive audits, ecosystem bridges & plots**: Streams 4-mode `m.annotation_audit`
   (`< 29 MiB` at 1.25M cells), links external `PyDESeq2`/`dreamlet`/`crumblr`/`scCODA`/
   `Milo`/`miloDE`/`LEMUR` tables via `m.bridge()`, persists offline via `m.save()` /
   `Braidlet.load()`, and renders headless figures via `bl.pl`.

## Persisted output directory (`m.save("fit_dir")`)

```{eval-rst}
.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - File
     - Contents
   * - ``manifest.json``, ``braidlet_meta.json``, ``tree.json``
     - Immutable schema version, donor/sample/identity metadata, and serialised ``CellTypeTree``.
   * - ``sufficient_stats.npz``, ``sample_obs.csv``
     - Compact leaf sufficient statistics and string-typed sample metadata (preserves leading-zero IDs and sample-consistent ``NaN``).
   * - ``variance.csv``
     - Multi-tier ``V_obs = C + A + I + Delta``, jackknife CIs, ``delta_perm_p``, 4-term tier transfers, ``v_obs_unadjusted``, and global-axis / ICC metadata.
   * - ``contrast_split.csv``, ``contrast_celltypes.csv``, ``contrast_telescoping.csv``
     - Zero-leakage donor splits (Louis wild-cluster p/FDR), node-level CLR & activity shifts (including ``P::other``), and bottom-up telescoping tables.
   * - ``genes.csv``, ``programme_checks.csv``, ``run.json``
     - Feature gene sets / loadings, Stage-1 reproducibility & technical QC, and CLI invocation metadata.
```
