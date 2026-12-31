# Changelog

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
  `(counts, sums, sse, sum_inv_lib)` (`4.38 GiB` peak RSS / `251 s` on `1.25M`-cell OneK1K vs
  `54.07 GiB` in v0.9.0; `1.9 MiB` offline bundle), `.save()`/`.load()`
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
- **4-mode chunked `annotation_audit()` (`_audit.py`)**: Streams `16k`-row chunks (`< 29 MiB`
  at `1.25M` cells) across `probs_obsm`, `conf_obs`, `tier_probs_obsm`, and zero-diagonal kNN
  `connectivities_obsp`, attaching non-destructive `telescoping_qc_status`.
- **Hardened ecosystem `bridge()` (`_bridge.py`)**: Fixed unnamed-index `crumblr`, `PyDESeq2`
  dicts/MultiIndex, `scanpy` `group` column handling, `scCODA`, `Milo`, `miloDE`, and `LEMUR`.

## v0.9.0 — Frozen Legacy Baseline
- Frozen on tag `v0.9.0` (`1500e78`) as the multi-atlas baseline benchmark release.
