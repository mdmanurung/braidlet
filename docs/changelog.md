# Changelog

## v1.0.1 — Solid-Tissue & R/Bioconductor Validation, Edge-Case Bug Fixes, and Submission Readiness

### Bug Fixes
- **Chunked annotation audit (`_audit.py`)**: Filtered `_batch_omnibus_test` masks by `keep_s` (`ok_v` / `ok_j`) so missing (`NaN`) exposure values alongside `batch_key` no longer trigger `LinAlgError` during `matrix_rank`.
- **Empty internal branches in contrasts (`_model.py`)**: Populated finite identity `h_obs` and zero `donor_scores` in `fit_tln_node` when an internal branch has zero active samples (`n_act == 0`, e.g., after `subset_samples()`), preventing `AssertionError` in `_build_louis_frontier_influences`.
- Added end-to-end regression test `test_e2e_nan_exposure_audit_and_empty_branch_contrast` (`29/29` tests passing).

### Validation, Benchmarks & Documentation
- **R/Bioconductor head-to-head benchmarks (`benchmarks/04_r_competitors.R`, `benchmarks/04_run_r_benchmarks.py`)**: Evaluated `dreamlet 1.8.0`, `crumblr 1.2.0`, and `LEMUR 1.11.1` against `braidlet` on Stephenson COVID-19 and Track 2 NB opposing-shift cohorts.
- **5-tier solid-tissue validation (`scripts/14_run-solid-tissue.py`)**: Streamed the 584,944-cell Human Lung Cell Atlas (HLCA) Core reference across 5 nested annotation tiers (`4 -> 11 -> 27 -> 51 -> 61`), verifying exact variance conservation ($\le 5.55 \times 10^{-17}$), 100% cell retention, 2.08 GiB curated streaming RAM, 584k-cell scANVI graph auditing (`21.9 s`, `0.000 GiB` RSS delta), and solid-tissue ambient-RNA and dissociation diagnostics.
- **Publication manuscript, figures & Supplementary Tables (`scripts/15_bundle-supplementary-tables.py`)**: Resolved all citation and evidence placeholders, refreshed all figures and model schematics with publication-ready labels and FDR markers, and assembled 89 numbered Supplementary Tables (`S00–S25ab`) with a reproducible manifest.

## v1.0.0 — Unified Tree-Structured Bilinear Hierarchical Mixed Model

### Architecture & API Unification
- Replaced v0.9's separate estimators with one cell-level **Tree-Structured Bilinear Hierarchical
  Mixed Model (Tree-BHDM)** streaming directly from in-RAM or `backed="r"` `AnnData` with zero
  upstream pseudobulking and zero new core dependencies.
- Consolidated top-level surface to **6 lazy-loaded exports**: `fit`, `Braidlet`,
  `DonorProgrammes`, `simulate`, `pl`, and `tl`.
- Unified CLI to `braidlet fit` and `braidlet demo`.
- Unified headless plotting (`bl.pl`) to 6 Okabe-Ito helpers taking one `Braidlet` object:
  `variance`, `telescoping`, `pairing`, `contrast`, `celltypes`, and `bridge`.

### Statistical & Systems Upgrades
- **Extract-and-detach streaming (`_stream.py`)**: Single-pass Chan online merge into immutable
  `(counts, sums, sse, sum_inv_lib)` (`2.72 GiB` curated-stream RSS / `271 s` on `1.25M`-cell OneK1K vs
  `54.1 GiB` in v0.9.0), `.save()`/`.load()`
  with `manifest.json` preserving leading-zero sample IDs and sample-consistent `NaN` metadata.
- **Messy real ontologies (`CellTypeTree`)**: Handles 1–5+ tiers, HLCA/Perez trailing missing
  values (`Parent::unspecified` vs early-terminating leaves), interior-hole rejection,
  OneK1K/Indonesia `"NK":"NK"` self-parents, same-label unary contraction, and
  `on_collision="error"|"disambiguate"`.
- **Exogenous Level-1 variance**: $(n-1)$-weighted 2-variable NNLS eliminating donor-`SSE`
  endogeneity, retaining $n=1$ singletons, and inheriting lowest-ancestor pooled variance when
  a leaf has only singletons.
- **Tree-Logistic-Normal (TLN) + Global/Branch/Leaf Tree-BP (`_model.py`)**: Exact $O(m d^3)$
  block-Woodbury Laplace-EM and exact $O(M m^3)$ Matrix Tree-BP for longitudinal `(1|donor)` and
  REML `(1|batch)` with scale-profiled ICC M-step and Law-of-Total-Variance BLUP batch
  adjustment (`batch_mode="adjust"`). Conserves $V_{\text{obs}}$ identically across all tiers
  ($< 10^{-12}$) with exact 4-term tier transfer ($\Delta C + \Delta A + \Delta I + \Delta\Delta = 0$).
- **Zero-leakage contrasts & `P::other`**: Adaptive frontier $\mathcal{F}$ with explicit
  `P::other` residual pooling (100% tissue mass conservation, excluded from leaf BH-FDR),
  univariate $Z$-fitted WLS/GLS activity shifts, **Louis observed-information EM wild-cluster
  bootstrap** (`0.050–0.054` empirical FPR on real Stephenson 6->42 counts), and exact bottom-up
  cascading telescoping (binary midpoint + scale-invariant continuous quotient rule).
- **4-mode chunked `annotation_audit()` (`_audit.py`)**: Streams `16k`-row chunks (`0.2 MiB`
  RSS delta at `1.25M` cells) across `probs_obsm`, `conf_obs`, `tier_probs_obsm`, and zero-diagonal kNN
  `connectivities_obsp`, attaching non-destructive `telescoping_qc_status`.
- **Hardened ecosystem `bridge()` (`_bridge.py`)**: Fixed unnamed-index `crumblr`, `PyDESeq2`
  dicts/MultiIndex, `scanpy` `group` column handling, `scCODA`, `Milo`, `miloDE`, and `LEMUR`.

## v0.9.0 — Frozen Legacy Baseline
- Frozen on tag `v0.9.0` (`1500e78`) as the multi-atlas baseline benchmark release.
