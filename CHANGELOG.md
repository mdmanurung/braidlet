# Changelog

## v1.1.0 — HDProVI DRVI Decoder Compatibility, Variance-Form Tree-BP Stability & Audit Hardening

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
  Opt-in neural posterior modes (`score_source="usage"` and `score_source="z"`) emit explicit
  warnings documenting variational shrinkage, `log1p` double-log compression, non-zero inactive
  offsets, decoder-silent variance, and bipolar split cancellation.
- **HDProVI external-tool bridges (`_bridge.py`)**: Extended `adapt_de_table()` to recognize
  HDProVI `eb_lfc`/`eb_fdr`/`eb_pvalue`/`raw_lfc` columns and automatically unwrap
  `HDProVI.differential_expression()` `{"rna": DataFrame, "protein": DataFrame}` dicts; extended
  `adapt_da_table()` to recognize lowercase `log2fc` and preserve raw `pvalue` in `clr_p`.

### Numerical Stability & Bug Fixes
- **Variance-form Tree-BP & scale-aware Chung barrier (`_model.py`, `_stream.py`)**:
  Re-parameterized scalar `tree_bp_solve` and grouped matrix `tree_bp_solve_grouped` in
  noise-variance form ($v_{sc} \ge 0$) with cancellation-free Woodbury identities and a per-leaf
  scale-aware Chung barrier, eliminating catastrophic cancellation and inactive-leaf variance
  inflation when ultra-sparse programs contain exact-zero leaves ($p_{sc} \sim 10^{12}\text{–}10^{16}$).
  Added a nonzero-singleton guard in `compute_level1_variance()` and weight normalization in
  `_subtract_small_batch_fixed()`.
- **Longitudinal empty-branch fix & exact frontier renormalization (`_model.py`)**: Fixed
  `fit_tln_node` when `n_act == 0` on longitudinal designs ($U < S$) to allocate `donor_scores`
  with $U$ donor rows instead of $S$ sample rows, and applied exact quotient-rule tangent
  projection $(I - \tilde{q}\mathbf{1}^T)/S$ to frontier proportions and Louis influence matrices
  whenever `excluded_fraction_mass > 0`, preserving $\sum_f dq_f = 0$ and $\sum_f dp_f^* = 0$.
- **Row-aligned `MuData` facade & annotation audit NaN handling (`_hdprovi.py`, `_audit.py`)**:
  Row-aligned `MuData.mod[modality]` to `MuData.obs_names` across `X`, `layers`, `raw`, `obsm`,
  and `obsp` (rejecting duplicate barcodes and unaligned backed `MuData`); updated
  `annotation_audit()` to drop only samples with missing covariates/batch (with a `UserWarning`)
  rather than discarding all covariates, warn on longitudinal multi-batch donors, and compute
  reference-invariant batch ranges under partial batch–exposure nesting.
- **Benchmarks, solid-tissue script & supplementary bundler (`benchmarks/`, `scripts/`)**:
  Fixed `run_dreamlet_42sub` fallback global Benjamini–Hochberg FDR recomputation in
  `04_r_competitors.R`; replaced positional gene dedup, `/tmp` fallback, and catch-all recodes in
  `14_run-solid-tissue.py`; anchored `15_bundle-supplementary-tables.py` with explicit `S25a–S25y`
  and `S26a–S26c` numbering and verified legacy row stripping in `Table_S02`.

## v1.0.1 — Solid-Tissue and R/Bioconductor Validation, Edge-Case Bug Fixes, and Submission Readiness

### Bug Fixes
- **Chunked annotation audit (`_audit.py`)**: Restricted `_batch_omnibus_test` masks by `keep_s` (`ok_v` / `ok_j`) so missing (`NaN`) exposure values in analyses that also specify `batch_key` no longer raise `LinAlgError` inside `matrix_rank`.
- **Empty internal branches in contrasts (`_model.py`)**: Populated a finite identity `h_obs` matrix and zero `donor_scores` in `fit_tln_node` when an internal branch contains zero active samples (`n_act == 0`, for example after `subset_samples()`), preventing `AssertionError` in `_build_louis_frontier_influences`.
- Added the end-to-end regression test `test_e2e_nan_exposure_audit_and_empty_branch_contrast` (`29/29` tests passing).

### Validation, Benchmarks & Documentation
- **R/Bioconductor head-to-head benchmarks (`benchmarks/04_r_competitors.R`, `benchmarks/04_run_r_benchmarks.py`)**: Compared `braidlet` against `dreamlet 1.8.0`, `crumblr 1.2.0`, and `LEMUR 1.11.1` on the Stephenson COVID-19 cohort and Track 2 negative-binomial opposing-shift simulations.
- **Five-tier solid-tissue validation (`scripts/14_run-solid-tissue.py`)**: Streamed the 584,944-cell Human Lung Cell Atlas (HLCA) Core reference across 5 nested annotation tiers (`4 -> 11 -> 27 -> 51 -> 61`), verifying exact variance conservation ($\le 5.55 \times 10^{-17}$), 100% cell retention, 2.08 GiB streaming RAM for curated gene sets, `584k`-cell scANVI neighborhood-graph auditing (`21.9 s`, `0.000 GiB` resident set size [RSS] delta), and solid-tissue ambient-RNA and dissociation diagnostics.
- **Publication manuscript, figures, and Supplementary Tables (`scripts/15_bundle-supplementary-tables.py`)**: Resolved all citation and evidence placeholders, updated all figures and model schematics with publication labels and false discovery rate (FDR) markers, and assembled 89 numbered Supplementary Tables (`S00–S26c`) with a reproducible manifest.

## v1.0.0 — Unified Cell-Level Hierarchical Mixed Model

### Architecture & API Unification
- Replaced the separate estimators of v0.9 with a single **cell-level hierarchical mixed model**
  that streams directly from in-memory or `backed="r"` `AnnData` objects without upstream
  pseudobulking or new core dependencies.
- Consolidated the top-level interface to **6 lazy-loaded symbols**: `fit`, `Braidlet`,
  `DonorProgrammes`, `simulate`, `pl`, and `tl`.
- Unified the command-line interface to `braidlet fit` and `braidlet demo`.
- Unified headless plotting (`bl.pl`) into 6 Okabe–Ito plotting functions taking a single
  `Braidlet` object: `variance`, `telescoping`, `pairing`, `contrast`, `celltypes`, and
  `bridge`.

### Statistical & Systems Upgrades
- **Extract-and-detach streaming (`_stream.py`)**: Single-pass Chan online aggregation into
  immutable `(counts, sums, sse, sum_inv_lib)` sufficient statistics (`2.72 GiB` peak RSS and
  `271 s` runtime for curated gene sets on the `1.25M`-cell OneK1K cohort versus `54.1 GiB` in
  v0.9.0), with `.save()`/`.load()` persistence via `manifest.json` preserving leading-zero
  sample identifiers and sample-consistent `NaN` metadata.
- **Irregular real-world ontologies (`CellTypeTree`)**: Supports 1–5+ annotation tiers, trailing
  missing labels in HLCA and Perez cohorts (`Parent::unspecified` versus early-terminating
  leaves), rejection of interior missing tiers, `"NK":"NK"` self-parent entries in OneK1K and
  Indonesia datasets, unary same-label edge contraction, and
  `on_collision="error"|"disambiguate"`.
- **Exogenous cell-level variance**: $(n-1)$-weighted two-variable non-negative least squares
  (NNLS) eliminating cell-level mean–variance confounding, retaining $n=1$ singleton
  observations, and inheriting pooled variance from the lowest ancestor when a leaf contains
  only singletons.
- **Tree-structured logistic-normal (TLN) model and three-level Gaussian expression mixed model
  (Tree-BP) (`_model.py`)**: Exact $O(m d^3)$ block-Woodbury Laplace expectation–maximization
  (EM) and exact $O(M m^3)$ matrix belief propagation across global, branch, and leaf levels
  for longitudinal `(1|donor)` and restricted maximum likelihood (REML) `(1|batch)` designs,
  combining a scale-profiled intraclass correlation (ICC) M-step with posterior random-effects
  batch adjustment (BLUP) under the law of total variance (`batch_mode="adjust"`). Conserves
  total observed variance $V_{\text{obs}}$ identically across all tiers ($< 10^{-12}$) with an
  exact four-term cross-tier transfer identity ($\Delta C + \Delta A + \Delta I + \Delta\Delta = 0$).
- **Zero-leakage contrasts and residual lineage pooling**: Adaptive contrast frontier
  $\mathcal{F}$ pooling rare subtypes into an explicit residual lineage category (`P::other`)
  to maintain 100% cell retention while excluding `P::other` from leaf Benjamini–Hochberg FDR
  correction; univariate $Z$-fitted weighted or generalized least-squares (WLS/GLS)
  cell-intrinsic expression shifts; a **Louis observed-information EM wild-cluster bootstrap**
  (`0.050–0.054` empirical false-positive rate on real Stephenson `6->42` cell counts); and
  exact bottom-up hierarchical lineage decomposition (binary midpoint and scale-invariant
  continuous quotient rules).
- **Four-mode chunked `annotation_audit()` (`_audit.py`)**: Streams `16k`-row chunks (`0.2 MiB`
  RSS delta at `1.25M` cells) across `probs_obsm`, `conf_obs`, `tier_probs_obsm`, and
  zero-diagonal $k$-nearest-neighbor (`connectivities_obsp`) graphs, attaching non-destructive
  `telescoping_qc_status` flags.
- **Hardened external-tool `bridge()` (`_bridge.py`)**: Fixed schema adaptation for `crumblr`
  tables with unnamed indices, `PyDESeq2` dictionaries and `MultiIndex` tables, `scanpy`
  `group` column handling, `scCODA`, `Milo`, `miloDE`, and `LEMUR`.

## v0.9.0 — Frozen Legacy Baseline
- Frozen on tag `v0.9.0` (`1500e78`) as the multi-atlas baseline benchmark release.
