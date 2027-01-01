# Changelog

## v1.1.1 — Batched Matrix Tree-BP Vectorization, Multi-Core Variance Fitting, and PyPI Workflow

### Performance
- **Batched multi-RHS variance-form matrix Tree-BP (`_model.py`)**: Replaced per-node and
  per-basis Python loops in `tree_bp_solve_grouped()` and `_fit_activity_em_grouped()` with
  height/depth level-batched NumPy operations that group equal-size `(1|donor)` or `(1|batch)`
  clusters, precompute leaf observation masks once per fit, factorize the tree once across all
  `1 + m` Woodbury right-hand sides, and skip covariance smoother passes during ECME `rho`
  optimization (`need_cov=False`). Preserves numerical parity (`<= 1.5e-13` max difference) while
  accelerating 4-tier 29-leaf longitudinal `_fit_activity_em_grouped()` by ~98x (`275.6s -> 13.4s`
  total on 2 features; `89.2s -> 9.6s` with 9-fold LOO jackknife; `34.2s -> 3.7s` on REML
  `(1|batch)`).
- **Optional feature-level parallelism (`api.py`, `_model.py`)**: Added `n_jobs: int = 1`
  (`-1` for all CPUs) to `Braidlet.variance()` and `fit_stratum_variance_batch()` using a
  `spawn`-based `ProcessPoolExecutor` with shared read-only initializer state, preserving exact
  deterministic row order and `n_jobs=1` parity (`57.7s -> 32.5s` on 20-feature 4-tier
  longitudinal variance at `n_jobs=4`).

### Packaging & Release Automation
- Added `.github/workflows/publish.yml` to build, validate (`twine check`), and publish
  `braidlet` distributions to PyPI via OIDC Trusted Publishing on GitHub Release publication.

## v1.1.0 — HDProVI DRVI Compatibility, Variance-Form Tree-BP Stability, and Audit Hardening

### New Features
- **Zero-dependency HDProVI DRVI compatibility (`_hdprovi.py`, `api.py`, `tl.py`)**: Added
  `Braidlet.from_hdprovi_drvi()`, `bl.fit(..., drvi=...)`, `bl.tl.adapt_hdprovi_drvi()`,
  `bl.tl.adapt_hdprovi_split_tests()`, and `bl.tl.DRVIProgramSpec` to ingest multi-seed
  `hdprovi.consensus_drvi_programs()` and single-seed `HDProVI.get_split_effects()` outputs
  alongside `AnnData`, disk-backed `.h5ad` files, or duck-typed `MuData` objects (`modality="rna"`)
  with zero new core dependencies (`braidlet.__all__` remains frozen at 6 lazy exports).
- **Count-space default for formal donor inference (`score_source="raw_counts"`)**: Defaults
  `score_source="auto"` to L1-normalized raw-count projection of learned positive DRVI gene scores
  (supporting partial gene overlap, `gene_symbol_col` mapping, and `scran`/library normalization).
  Opt-in neural posterior modes (`score_source="usage"` and `score_source="z"`) emit warnings
  documenting variational shrinkage, `log1p` compression, non-zero inactive offsets, decoder-silent
  variance, and bipolar split cancellation.
- **HDProVI external-tool bridges (`_bridge.py`)**: Extended `adapt_de_table()` for HDProVI
  `eb_lfc`/`eb_fdr`/`eb_pvalue`/`raw_lfc` columns and automatic unwrapping of
  `HDProVI.differential_expression()` `{"rna": DataFrame, "protein": DataFrame}` dicts; extended
  `adapt_da_table()` for lowercase `log2fc` and raw `pvalue` retention in `clr_p`.

### Numerical Stability & Bug Fixes
- **Variance-form Tree-BP and scale-aware Chung barrier (`_model.py`, `_stream.py`)**:
  Re-parameterized `tree_bp_solve` and `tree_bp_solve_grouped` in noise-variance form
  ($v_{sc} \ge 0$) with cancellation-free Woodbury identities and a per-leaf scale-aware Chung
  barrier, eliminating numerical cancellation and inactive-leaf variance inflation when ultra-sparse
  programs contain exact-zero leaves. Added a nonzero-singleton guard in
  `compute_level1_variance()` and weight normalization in `_subtract_small_batch_fixed()`.
- **Longitudinal empty-branch fix and frontier renormalization (`_model.py`)**: Fixed
  `fit_tln_node` when `n_act == 0` on longitudinal designs ($U < S$) to allocate `donor_scores`
  with $U$ donor rows instead of $S$ sample rows, and applied exact quotient-rule tangent
  projection $(I - \tilde{q}\mathbf{1}^T)/S$ to frontier proportions and Louis influence matrices
  when `excluded_fraction_mass > 0`, preserving $\sum_f dq_f = 0$ and $\sum_f dp_f^* = 0$.
- **Row-aligned `MuData` facade and annotation audit NaN handling (`_hdprovi.py`, `_audit.py`)**:
  Strictly row-aligned `MuData.mod[modality]` to `MuData.obs_names` across `X`, `layers`, `raw`,
  `obsm`, and `obsp` (rejecting duplicate barcodes and unaligned backed `MuData`); updated
  `annotation_audit()` to drop only samples with missing covariates or batch (with a
  `UserWarning`), warn on longitudinal multi-batch donors, and compute reference-invariant batch
  ranges under partial batch–exposure nesting.

## v1.0.1 — Edge-Case Bug Fixes

### Bug Fixes
- **Chunked annotation audit (`_audit.py`)**: Restricted `_batch_omnibus_test` masks by `keep_s`
  so missing (`NaN`) exposure values alongside `batch_key` no longer raise `LinAlgError` inside
  `matrix_rank`.
- **Empty internal branches in contrasts (`_model.py`)**: Populated a finite identity `h_obs`
  matrix and zero `donor_scores` in `fit_tln_node` when an internal branch has zero active samples
  (`n_act == 0`, for example after `subset_samples()`), preventing `AssertionError` in
  `_build_louis_frontier_influences`.
- Added end-to-end regression test coverage for missing-exposure audits and empty-branch contrasts.

## v1.0.0 — Unified Cell-Level Hierarchical Mixed Model

### Architecture & API Unification
- Replaced the separate estimators of v0.9 with a single **cell-level hierarchical mixed model**
  streaming directly from in-memory or `backed="r"` `AnnData` objects without upstream
  pseudobulking or new core dependencies.
- Consolidated the public API to **6 lazy-loaded top-level exports** (`fit`, `Braidlet`,
  `DonorProgrammes`, `simulate`, `pl`, `tl`), a unified CLI (`braidlet fit`, `braidlet demo`),
  and 6 headless Okabe–Ito plotting functions (`variance`, `telescoping`, `pairing`, `contrast`,
  `celltypes`, `bridge`).

### Statistical & Systems Upgrades
- **Extract-and-detach streaming (`_stream.py`)**: Single-pass Chan online aggregation into
  immutable `(counts, sums, sse, sum_inv_lib)` sufficient statistics with offline `.save()`/`.load()`
  persistence via `manifest.json` preserving leading-zero sample IDs and sample-consistent `NaN`
  metadata.
- **Irregular cell ontologies (`CellTypeTree`)**: Supports 1–5+ annotation tiers, trailing missing
  labels (`Parent::unspecified` versus early-terminating leaves), rejection of interior missing
  tiers, self-parented labels (for example, `"NK": "NK"`), unary same-label edge contraction, and
  `on_collision="error"|"disambiguate"`.
- **Exogenous cell-level variance**: $(n-1)$-weighted two-variable non-negative least squares
  (NNLS) eliminating cell-level mean–variance confounding, retaining $n = 1$ singleton observations,
  and inheriting ancestor variance for singleton-only leaves.
- **Tree-structured logistic-normal (TLN) and three-level Gaussian expression (Tree-BP) models
  (`_model.py`)**: Exact $O(m d^3)$ block-Woodbury Laplace expectation–maximization (EM) and
  $O(M m^3)$ matrix belief propagation across global, branch, and leaf levels for longitudinal
  `(1|donor)` and restricted maximum likelihood (REML) `(1|batch)` designs, with posterior
  random-effects batch adjustment under the law of total variance (`batch_mode="adjust"`) and
  exact cross-tier conservation of total inter-donor variance $V_{\text{obs}}$
  ($\Delta C + \Delta A + \Delta I + \Delta\Delta = 0$).
- **Covariate-adjusted contrasts and residual lineage pooling**: Adaptive contrast frontier
  $\mathcal{F}$ pooling rare subtypes into `P::other` (retaining 100% of cells while excluding
  `P::other` from leaf Benjamini–Hochberg FDR), univariate weighted or generalized least-squares
  (WLS/GLS) cell-intrinsic expression contrasts, Louis observed-information EM wild-cluster
  bootstrap inference, and exact bottom-up hierarchical lineage decomposition for binary and
  continuous exposures.
- **Four-mode chunked `annotation_audit()` (`_audit.py`)**: Streams `16,384`-row chunks across
  `probs_obsm`, `conf_obs`, `tier_probs_obsm`, and zero-diagonal $k$-nearest-neighbor
  (`connectivities_obsp`) graphs, attaching non-destructive `telescoping_qc_status` flags.
- **External-tool `bridge()` (`_bridge.py`)**: Unified schema adaptation for `PyDESeq2`
  (`dict`/`MultiIndex`), `DESeq2`, `dreamlet`, `edgeR`, `scanpy`, `crumblr` (including unnamed
  indices), `scCODA`, `propeller`, `Milo`, `miloDE`, and `LEMUR`.

## v0.9.0 — Legacy Release
- Initial multi-estimator baseline release (tag `v0.9.0`, commit `1500e78`).
