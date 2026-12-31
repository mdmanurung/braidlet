# braidlet

**Cell-level Tree-Structured Bilinear Hierarchical Mixed Model (Tree-BHDM) for multi-tier composition, activity, pairing, and contrast decomposition in single-cell cohorts.**

`braidlet` (v1.0.0) streams raw single-cell `AnnData` (in-RAM or `backed="r"` HDF5, `4.38 GiB` peak RSS on `1.25M`-cell OneK1K vs `54.07 GiB` in v0.9.0 — a `12.3×` RAM reduction) directly without upstream pseudobulking and exposes **6 lazy-loaded top-level exports** (`fit`, `Braidlet`, `DonorProgrammes`, `simulate`, `pl`, `tl`) with **zero new core dependencies** beyond NumPy, SciPy, pandas, and AnnData.

## What One `Braidlet` Fit Gives You

1. **Tier-invariant variance partitioning (`m.variance(tier="all")`)**: Exact full $L \times L$ Bayesian posterior expectation of
   $$V_{\text{obs}} = \text{composition}\;(C) + \text{activity}\;(A) + \text{interaction}\;(I) + \text{pairing gap}\;(\Delta)$$
   combining node-wise **Tree-Logistic-Normal (TLN)** composition with **Global + Branch + Leaf Tree-BP** activity and exogenous Level-1 sampling variance. Conserves $V_{\text{obs}}$ identically across all ontology tiers (`< 1e-12`) with exact 4-term tier transfers ($\Delta C + \Delta A + \Delta I + \Delta\Delta = 0$) and Law-of-Total-Variance `(1|batch)` BLUP adjustment (`batch_mode="adjust"`).
2. **Zero-leakage contrasts & `P::other` frontier (`m.contrast()`)**: Walks multi-tier cell ontologies top-down by unique biological donor support into adaptive frontier $\mathcal{F}$ + explicit `P::other` residual pooling (**100% tissue mass conservation**, excluded from leaf BH-FDR). Combines strictly univariate `Z`-fitted WLS / `(1|donor)` GLS activity shifts with marginal TLN g-computation and **Louis observed-information EM score wild-cluster bootstrap** (exact `0.050–0.054` null FPR on 100 real within-Site Stephenson permutations).
3. **Exact bottom-up branch telescoping (`m.telescoping()`)**: Recurses bottom-up from frontier $\mathcal{F}$ separating every parent shift into child intrinsic activation vs sub-lineage turnover ($\text{closure} < 10^{-15}$; exact scale-invariant quotient rule for continuous exposures).
4. **Non-destructive 4-mode chunked annotation audit (`m.annotation_audit()`)**: Streams `16k`-row chunks (`< 29 MiB` RSS delta at `1.25M` cells) across `probs_obsm`, scalar `conf_obs`, `tier_probs_obsm`, or zero-diagonal `connectivities_obsp`, flagging bleed-fragile parent shifts without perturbing hard-tree estimates.
5. **Unified ecosystem bridge (`m.bridge()`)**: Auto-adapts `PyDESeq2` (`dict`/`MultiIndex`), `DESeq2`, `dreamlet`, `edgeR`, `scanpy`, `crumblr` (unnamed index), `scCODA`, `propeller`, `Milo`, `miloDE`, and `LEMUR`.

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

# 3. Zero-leakage contrast & exact bottom-up telescoping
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

## Validation Summary (`braidlet` v1.0.0)

- **12 / 12 Algebraic & Statistical Unit Invariants (`U1–U12`)** and **20 / 20 Raw Gamma–Poisson NB Falsification Gates (`S1–S8`)** passed (`cov95(C/A/Δ) = 97.5–100%` at `60%` sparsity vs `45.6%` in v0.9.0; zero Level-1 endogeneity; `0%` Heywood collapse; exact matrix Tree-BP match `< 1e-10`).
- **Real Stephenson 2021 COVID-19 (`57,146` cells, `113` donors, `6 -> 42` subtypes)**: `backed="r"` streaming in **`10.1 s` at `0.51 GiB` peak RSS**, `excluded_fraction_mass = 0.000000`, `max_telescoping_residual = 3.89e-16`, `V_obs` tier difference `2.78e-17`; rescues `Myeloid` telescoping via `Myeloid::other` (`65.7%` intrinsic / `34.3%` turnover) while resolving `CD8_T` cytotoxic (`90.8%` turnover) vs `NK` cytotoxic (`95.6%` intrinsic) and continuous severity cancellation (`bulk = +0.0026`, `comp = -0.0121`, `act = +0.0089 p = 0.018`).
- **Real-count null calibration (`R-Null-1`, `100` within-`Site` permutations on Stephenson `6 -> 42`)**: Louis EM wild-cluster empirical FPR = **`0.050`** (`composition_p`, `activity_p`, `direct_ref_p`, `indirect_ref_p`) and **`0.054`** (`total_p`).
- **Million-scale `backed="r"` streaming & batch adjustment (`OneK1K`: `1,248,980` cells, `981` donors, `75` pools, `6 -> 29` subtypes)**: streams in **`251.1 s`** at **`4.38 GiB` peak RSS** (vs `54.07 GiB` / `83.2 min` in v0.9.0 — **`12.3×` less RAM**, **`1.9 MiB`** detached `.save()` bundle), conserves `V_obs` across tiers to **`1.39e-17`**, and removes **`16.8–19.9%`** between-pool variance via `batch_mode="adjust"`. Chunked `annotation_audit()` achieves `100%` continuum bleed sensitivity, `0%` discrete FPR, in **`4.9 s` (`28.2 MiB` RSS delta)** at `1.25M` cells.
- **Cross-species `backed="r"` mouse atlas (`TMS Spleen`: `13` mice, `lineage -> cell_ontology_class`, `species="auto"`)**: `11.5 s`, `0.86 GiB` RSS, `V_obs` tier diff **`0.0`**, `excluded_fraction_mass = 0.0`.

## Documentation

Full documentation, graphical model schematics, API reference, and live-executed tutorials are published at [https://mdmanurung.github.io/braidlet/](https://mdmanurung.github.io/braidlet/).
