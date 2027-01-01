# braidlet

**Cell-level hierarchical mixed-effects modeling for multi-tier cell-type composition, cell-intrinsic gene expression, donor abundance–expression coupling, and covariate-adjusted contrast decomposition in population single-cell RNA-seq.**

`braidlet` (v1.1.0) streams raw single-cell `AnnData` or duck-typed `MuData` directly from memory or disk (`backed="r"` HDF5, 2.72 GiB curated-stream RSS / 8.93 GiB full-suite peak on 1.25M-cell OneK1K vs 54.1 GiB in v0.9.0 — 19.8$\times$ curated-stream / 6.1$\times$ full-suite RAM reduction) without upstream pseudobulking and exposes **6 lazy-loaded top-level exports** (`fit`, `Braidlet`, `DonorProgrammes`, `simulate`, `pl`, `tl`) with **zero core dependencies** beyond NumPy, SciPy, pandas, and AnnData.

## What One `Braidlet` Fit Gives You

1. **Multi-tier variance partitioning (`m.variance(tier="all")`)**: Exact full $L \times L$ Bayesian posterior expectation of
   $$V_{\text{obs}} = \text{composition}\;(C) + \text{intrinsic expression}\;(A) + \text{interaction}\;(I) + \text{abundance–expression coupling}\;(\Delta)$$
   combining a tree-structured logistic-normal model for cell-type proportions with a three-level Gaussian mixed model for cell-intrinsic expression and exogenous inverse-library-size variance modeling. Conserves total inter-donor variance $V_{\text{obs}}$ identically across coarse and fine annotation tiers ($< 10^{-12}$) with exact four-term transfers ($\Delta C + \Delta A + \Delta I + \Delta\Delta = 0$) and random-effects `(1|batch)` adjustment (`batch_mode="adjust"`).
2. **Zero-leakage contrasts retaining 100% of cells (`m.contrast()`)**: Walks multi-tier cell ontologies top-down by biological donor support per exposure arm and pools low-support rare subtypes into an explicit residual lineage category (`P::other`, excluded from leaf-level Benjamini–Hochberg FDR), retaining 100% of cells with zero cross-arm signal leakage. Pairs strictly univariate weighted or `(1|donor)` mixed-effects regressions with marginal logistic-normal g-computation and donor-clustered wild bootstrap inference (0.050–0.054 empirical null FPR across 100 real within-Site Stephenson COVID-19 permutations).
3. **Exact hierarchical lineage decomposition (`m.telescoping()`)**: Recurses bottom-up to partition every broad lineage's shift into within-subtype expression change versus fine-subtype compositional shift (additive closure error $< 10^{-15}$; exact quotient rule for continuous exposures), quantifying Bioconductor OSCA's DE–DA duality across annotation levels.
4. **Non-destructive 4-mode chunked annotation audit (`m.annotation_audit()`)**: Streams 16,384-cell chunks (0.2 MiB RSS increase at 1.25M cells) across soft leaf probabilities (`probs_obsm`), scalar mapping confidences (`conf_obs`), multi-tier probability marginals (`tier_probs_obsm`), or zero-diagonal nearest-neighbor connectivities (`connectivities_obsp`), attaching boundary-overlap QC flags without altering hard-label estimates.
5. **Unified ecosystem bridge & HDProVI DRVI support (`m.bridge()`, `Braidlet.from_hdprovi_drvi()`)**: Auto-adapts outputs from `PyDESeq2` (`dict`/`MultiIndex`), `DESeq2`, `dreamlet`, `edgeR`, `scanpy`, `HDProVI` (including `consensus_drvi_programs()`, `get_split_effects()`, `differential_expression()`, `differential_abundance_test()`, and `test_split_effects()`), `crumblr` (unnamed index), `scCODA`, `propeller`, `Milo`, `miloDE`, and `LEMUR`.

## Installation

Requires Python ≥ 3.10. `matplotlib` is an optional `[plot]` extra.

```bash
pip install -e ".[plot]"   # include headless Okabe-Ito plotting suite
pip install -e ".[dev]"    # development & testing
```

## Quickstart

### Python
```python
import braidlet as bl

# 1. Fit once directly from AnnData or a backed='r' .h5ad path (extract-and-detach)
adata = bl.simulate("hierarchical", n_donors=32, cells_per_donor=160, seed=0)
m = bl.fit(
    adata,
    donor_key="donor",
    identity_key=["lineage", "identity"],
    batch_key="batch",
    scores_obsm="true_scores",
    feature_names=("ISG_Global", "Cyto_Mixed"),
)

# 2. Multi-tier variance partitioning (identical V_obs across tiers + 4-term transfer)
vdf = m.variance(tier="all", batch_mode="adjust")

# 3. Zero-leakage contrast & exact hierarchical lineage decomposition
con = m.contrast("stratum", ref="control", covariates=("batch",))
tele = m.telescoping()

# 4. Headless Okabe-Ito figures & offline persistence
bl.pl.variance(m, save="figures/variance")
bl.pl.telescoping(m, feature="Cyto_Mixed", save="figures/telescoping")
m.save("saved_fit")   # reload offline anytime via bl.Braidlet.load("saved_fit")
```

### CLI
```bash
# Synthetic 2-tier hierarchical demo with plots
braidlet demo --scenario hierarchical --plots --out results_demo

# Stream a real .h5ad file in backed='r' mode
braidlet fit counts.h5ad \
  --donor patient_id \
  --identity-key pbmc_lineage author_cell_type \
  --gene-sets signatures.gmt \
  --batch-key Site \
  --exposure Status \
  --contrast-groups Healthy Covid \
  --covariates Site sex \
  --plots \
  --out results_covid
```

## Validation Summary (`braidlet` v1.1.0; primary benchmarks verified on v1.0.0–v1.0.1)

- **40/40 Unit, Invariant (`U1–U12`), E2E & HDProVI DRVI Tests**, **5/5 Real-Count Gates (`R1`, `R-Null-1`)**, **3/3 Falsification Gates (`F1b`, `F2`, `F3_scale`)**, and **18/20 Full Raw Gamma–Poisson NB Gates (`S1–S8`)** passed (95% null CI coverage 98.3%–100% at 60% sparsity, zero upper-gate Type I error failures; attenuation-corrected coupling ratio 1.017; exogenous variance null FPR 0.058 vs raw $s^2/n$ 0.225; 0.0% boundary collapse; exact repeated-measures equivalence $< 10^{-10}$).
- **Head-to-head Python & R/Bioconductor benchmarks (`MOFA2`, `PyDESeq2`, `pertpy` `Milo`, `dreamlet` 1.8.0, `crumblr` 1.2.0, `LEMUR` 1.11.1)**: On Stephenson COVID-19 (52,370 baseline cells, 113 donors), `braidlet` agreed closely with `crumblr` on flat 42-subtype CLR ($r = 0.954$, 100% replication of `braidlet` FDR $< 0.05$ hits), independently corroborated `dreamlet` across 20/20 concordant and 20/20 bulk-masked DE genes while retaining 100% of donors and cells across 42 subtypes (vs `dreamlet` dropping 15/42 sparse subtypes and 6.3% of cells), and ran at 1.48 GiB curated RSS vs `LEMUR`'s 12.94 GiB peak RSS.
- **Real Stephenson 2021 COVID-19 (52,370 baseline cells of 57,146 total, 113 donors, 6 $\to$ 42 subtypes)**: Disk-backed streaming in **8.4 s at 0.51 GiB peak RSS** (0.86 GiB full proof + mouse-spleen suite), 100% cells retained, lineage closure residual $3.89 \times 10^{-16}$, tier variance diff $2.78 \times 10^{-17}$; separates CD8$^+$ T-cell cytotoxic fine-subtype shifts (90.8%, audited `caution_bleed`) from NK-cell within-subtype upregulation (95.6%, audited `clean`) and resolves continuous severity cancellation (model total $-0.0033$, FDR $= 0.848$ vs cell-intrinsic expression $+0.0089$, FDR $= 0.020$). Across 100 within-Site permutations (`R-Null-1`), empirical null FPR is **0.050–0.054**.
- **Five-Atlas Human Scaling (3,572,817 cells, 1,661 donors — 4 PBMC cohorts + 5-tier HLCA Core lung)**: Curated disk-backed streams complete at **0.51–2.72 GiB RSS** (OneK1K 1.25M cells in 271.4 s at 2.72 GiB / 8.93 GiB full-suite vs 54.1 GiB in v0.9.0; Perez SLE 1.25M cells at 1.52 GiB / 4.07 GiB vs 31.2 GiB; Indonesia 433k cells at 1.99 GiB / 3.46 GiB vs 50.0 GiB; HLCA Core 584,944 lung cells across 5 nested tiers `4 -> 11 -> 27 -> 51 -> 61` in 152.5 s at 2.08 GiB / 3.45 GiB full-suite peak), conserving total inter-donor variance across 2-tier and 5-tier ontologies ($\le 5.55 \times 10^{-17}$) and removing **8.7%–71.2%** of total inter-donor variance across 75 sequencing pools in OneK1K and **7.6%–59.7%** across 8 lung-parenchyma datasets in HLCA Core. Chunked `annotation_audit()` achieves 100% bleed sensitivity, 0% discrete FPR, in **11.5 s (0.2 MiB RSS increase)** at 1.25M cells and audits HLCA's 584k-cell scANVI graph in **21.9 s (0.000 GiB delta)**.
- **Cross-species `backed="r"` smoke check (Tabula Muris Senis mouse spleen, 13 mice, 3 lineages, `species="auto"`)**: 41.15 s unsupervised `scran` variance and age-contrast suite (0.86 GiB shared peak RSS), 13/13 mice retained, 0.0% cells excluded.

## Documentation

Full documentation, graphical model schematics, API reference, and live-executed tutorials are published at [https://mdmanurung.github.io/braidlet/](https://mdmanurung.github.io/braidlet/).
