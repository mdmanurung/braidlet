# Multi-Atlas Validation Synthesis (`braidlet 0.9.0`, unified post-refactor rerun)

Cross-cohort validation of `braidlet 0.9.0` (`seed=0`, unified post-refactor codebase with marginal-null wild-cluster contrasts, quadratic depth-adjusted co-variation with in-fold EB/depth jackknife refitting, fold-screened `reproducibility()` + `crossfit_min_cosine`, and EB-aware `batch_stratified_decomposition`) across **three public CELLxGENE human PBMC atlases** (**2,930,727** filtered PBMCs, **1,441** independent donors, **1,461** samples) alongside the Stephenson et al. (2021) COVID-19 PBMC cohort (**57,146** cells, **113** donors; see [REAL_DATA_VALIDATION.md](REAL_DATA_VALIDATION.md)) — totaling **2,987,873 PBMCs across 1,554 independent donors**.

## 1. Cohort Scale, Runtime & Empirical-Bayes Retention Rescue

| Atlas | Filtered Cells | Donors (Samples) | Identities (Fine / Coarse) | Covariates / Batches | Runtime (Peak RSS) | Complete-Case Retained (`min_cells=2`) | `shrink` Retained (`eb_delta_attenuation`) |
|---|---:|---:|---:|---|---:|---:|---:|
| **Indonesia PBMC** (`Fachrul & Gallego Romero 2026`, [`scripts/10_run-indonesia.py`](../scripts/10_run-indonesia.py)) | 432,659 | 199 (206; 7 paired) | 12 / 6 | 27 batches, sex, age, processing time | `1,045.7s` (`50.0 GiB`) | 44 / 199 (`22.1%`) | **199 / 199 (`100%`)** (`0.96` cur.) |
| **Perez SLE** (`Perez et al. 2022, Science`, [`scripts/12_run-perez-sle.py`](../scripts/12_run-perez-sle.py)) | 1,251,319 | 261 (274; 11 paired) | 22 / 10 | cohort, sex, age, ancestry | `2,116.6s` (`31.2 GiB`) | 85 / 261 (`32.6%`) | **261 / 261 (`100%`)** (`0.96–0.97` `P2`) |
| **OneK1K** (`Yazar et al. 2022, Science`, [`scripts/11_run-onek1k.py`](../scripts/11_run-onek1k.py)) | 1,246,749 | 981 (981) | 28 / 6 | 75 pools, sex, age (19–97) | `4,606.5s` (`58.8 GiB`) | 0 / 981 (`0.0%`) | **981 / 981 (`100%`)** (`0.91–0.97`) |
| *Stephenson COVID-19* (`Stephenson et al. 2021`, [`scripts/01_compute-proof-tables.py`](../scripts/01_compute-proof-tables.py)) | 57,146 | 113 (113 + 10 paired) | 42 / 6 | 3 sites, sex | `135.6s` (`< 4 GiB`) | 0 / 113 (`0.0%`) | **113 / 113 (`100%`)** (`0.42–0.84`) |
| **Total (4 Human PBMC Atlases)** | **2,987,873** | **1,554** | **12–42 fine** | — | — | **129 / 1,554 (`8.3%`)** | **1,554 / 1,554 (`100%`)** |

Complete-case donor filtering discards **91.7%** of donors on standard fine-subtype PBMC annotations due to structural zeros in rare subsets (`cDC1`, `ASDC`, `pDC`, `Plasmablast`). Within-stratum Empirical-Bayes shrinkage (`rare_identity_strategy="shrink"`, `posterior=True`) retains **100%** of donors across all four atlases in `decompose()` with zero cross-stratum leakage, and EB-aware `batch_stratified_decomposition(..., eb_shrink=True)` evaluates **100% of stratum-programme rows** (`12/12` in OneK1K across `73`/`54` pools, `12/12` in Perez SLE across `175`/`99` samples, `24/24` in Indonesia, and `8/8` on Stephenson 42 subtypes).

---

## 2. Five Cross-Atlas Findings Missed by Standard DE / DA

### 2.1 Annotation-Granularity Sensitivity Shifts Variance from Activity to Composition

| Cohort & Contrast | Feature | Coarse Comp Share | Fine Comp Share | Shift | Mechanism / Audit Detail |
|---|---|---:|---:|---:|---|
| **OneK1K Aging** (`6` vs `28`, `n=981`, OOF scores) | `Cytotoxic_Senescent` | `38.4%` | **`87.8%`** | `+49.4 pp` | `CD8 TEM` / `NK` / `CD4 CTL` replace `CD8 Naive`; intrinsic slope drops `4.6×` (`+0.0208 → +0.0045/dec`, `FDR=0.003`) |
| **OneK1K Aging** (`6` vs `28`, `n=981`, OOF scores) | `P1` (OOF cross-fit) | `44.1%` (`act FDR=0.0030`) | **`98.1%` (`act FDR=0.745` NULL)** | `+54.0 pp` | Coarse intrinsic aging signal vanishes completely at 28 subtypes |
| **OneK1K Aging** (`6` vs `28`, `n=981`) | `Naive_T` | `27.6%` | **`76.9%`** | `+49.3 pp` | Per-cell `Naive_T` inside `CD8 Naive` stays flat across age deciles (`r = -0.04, p = 0.24`) |
| **OneK1K Aging** (`6` vs `28`, `n=981`) | `ISG_IFN` | `46.7%` (`act FDR=0.0165`) | **`79.1%` (`act FDR=0.354` NULL)** | `+32.5 pp` | Coarse intrinsic aging signal becomes non-significant at 28 subtypes |
| **Perez SLE** (`10` vs `22`, exact matched `ct_cov267`, `n=256` donors / `267` samples) | `CytoT_GZMH` | **`2.4%`** (`direct_ref FDR=0.0015`) | **`72.8%`** (`direct_ref FDR=0.041`) | **`+70.4 pp`** | Matched-cohort `bulk_shift = +0.0276` identical at both granularities; `CytoT_GZMH+` expansion replaces `T8_naive` inside `T8` |
| **Indonesia Highland** (`6` vs `12`, `n=87`, `8/12` batch-adjusted) | `Cytotoxic` | `38.5%` | **`62.2%`** | `+23.7 pp` | `CD8+ T` vs `Naïve CD8+ T` turnover (`direct_ref=+0.0509, FDR=0.003`; unadjusted `12/12`: `40.1% → 62.8%`) |

### 2.2 Simpson's Cancellation Hides Real Effects in Bulk Totals Across Every Atlas

| Cohort & Contrast | Feature | Bulk `total` (FDR) | `direct_ref` / Activity (FDR) | `indirect_ref` / Comp (FDR) | Bulk Closure (`bulk_shift` / `pairing_cov_shift`) |
|---|---|---:|---:|---:|---:|
| **Indonesia: Papuan Highland vs Lowland** (`n=87`, `8/12` est.) | `Myeloid_Alarmin` | `+0.0169` (`0.437`, NULL) | **`+0.0234` (`0.008`)** | `-0.0054` (`0.738`) | `+0.0109` / `-0.0060` (no-malaria `direct_ref=+0.0233, FDR=0.006`; `12/12` unadj. `+0.0227, FDR=0.026`) |
| **Perez SLE: Flare vs Managed** (`n=161` `ct_cov` / `158` donors, `22/22`) | `Myeloid_Alarmin` | `-0.0298` (`0.679`, NULL) | **`+0.1060` (`0.004`)** | `-0.1298` (`0.195`) | `-0.0194` / `+0.0104` (coarse-10 `n=165` retains cancellation; unfiltered fine-22 `10/22` flips positive) |
| **Perez SLE: Asian vs European SLE** (`n=158` donors / `169` samples) | `ISG_IFN` | `+0.0589` (`0.072`, NULL) | **`+0.0589` (`0.024`)** | `-0.00004` (`0.989`) | `comp_share = -0.04%` (intrinsic IFN elevation; OOF `P2` `+1.038, FDR=0.114`) |
| **OneK1K: Male vs Female** (`n=981`, `21/28` est., OOF) | `P3` (HLA-II) | `-0.0280` (`0.660`, NULL) | `+0.0148` (`0.938`) | **`-0.0445` (`0.014`)** | `-0.0207` / `+0.0074` |
| **OneK1K: Continuous Aging** (`n=981`, `28` subtypes, OOF) | `P3` (HLA-II) | `+0.0133/dec` (`0.442`, NULL) | `-0.0066/dec` (`0.745`) | **`+0.0199/dec` (`0.0020`)** | Opposing compositional rise and intrinsic drop |

*(Note: Indonesia `Papuan vs Balinese` `Plasmablast` drops `Plasma`, `DC`, and `pDC` under 27 batch dummies — `9/12` estimable identities — and is therefore excluded from biological plasma-cell interpretation.)*

### 2.3 Donor Pairing ($\Delta$), Batch Sensitivity & Descriptive Interaction Shifts

- **Disease-specific ISG amplification (Perez SLE, `batch_flag=False`)**: Unsupervised `P2` (`repro=0.989`, `crossfit_min_cosine=0.988`, `eb_delta_attenuation=0.962`) shows significant positive pairing in SLE (`delta_share=+18.7%`, `delta_perm_p=0.002`, cohort-blocked `p=0.002`, `batch_flag=False` across `3` cohorts / `175` samples) vs NULL in controls (`+9.5%, p=0.306`, `batch_flag=False` across `4` cohorts / `99` samples), paired with a positive descriptive interaction shift (`interaction_shift=+0.332, +6.3%, FDR=0.006` all-274; `+0.454, +11.5%, FDR=0.004` on `ct_cov267`).
- **OneK1K (`n=981`, `75` pools, OOF cross-fitting)**: `P1` (`repro=0.937`, `crossfit_min_cosine=0.929`) shows positive pairing (`+19.1%` female / `+21.4%` male, `delta_perm_p=0.002`, `eb_delta_attenuation=0.91–0.92`), though EB-aware `batch_sensitivity` (`73`/`54` pools) flags pool-magnitude sensitivity (`batch_flag=True`, `sign_reversed=False`). By contrast, `P3` (HLA-II, `repro=0.987`, `crossfit_min_cosine=0.991`) attenuates to null under strict out-of-fold scoring (`-12.2%`, 95% CI `[-27.2%, +2.8%]`, `delta_perm_p=0.110` female; `-3.0%`, 95% CI `[-21.2%, +15.3%]`, `delta_perm_p=0.886` male).
- **Indonesia (`27` batches, `24/24` EB `batch_sensitivity` rows `batch_flag=False`)**: Curated positive pairing concentrates in Papuan communities (`Papuan highland`: `ISG_IFN +21.7% p=0.006`, `Cytotoxic +21.5% p=0.027`, `Plasmablast +15.5% p=0.040`; `Papuan lowland`: `Antigen_Presentation +28.7% p=0.010`, `Plasmablast +28.0% p=0.031`), while `Papuan lowland` `Myeloid_Alarmin` shows suggestive negative pairing (`-21.3%, p=0.042`, wide 95% CI `[-58.2%, +15.5%]`).

### 2.4 Bilinear Co-Variation (`bl.coexpression`, Quadratic Depth + In-Fold Jackknife Refits)

| Atlas (`45–46` Immune Genes, `990–1,035` Pairs) | Compositional Share of Strong Bulk Edges (`|r_obs|>=0.45`) | Key Differential Co-Variation Finding (`266bfd7`) |
|---|---:|---|
| **OneK1K (`n=981`, `75` pools)** | **`86.6%`** (`181/209`) | Only `12.9%` (`27/209`) are intrinsic `r_A`-dominated. Under quadratic depth residualization and in-fold jackknife refits, **zero edges reach BH FDR `< 0.05`** for aging rewiring (`diff_r_obs`, `diff_r_A`, `diff_r_C`, `diff_r_Delta` all `0` at both `min_donors=4` and `5`), eliminating all `17` spurious pre-refactor `diff_r_A` hits. |
| **Perez SLE (`n=261`, pooled cohorts)** | **`57.5%`** SLE (`138/240`) / **`72.8%`** Normal (`134/184`) | **`27/28` (`96.4%`) of all `diff_r_Delta (FDR<0.05)` edges are `ISG ↔ T4_naive`** (`54/66` pairs `r_Delta_fdr<0.05` in SLE, mean `r_Delta = -0.180`, `IFI44L–LEF1` `diff_r_Delta = -0.412, FDR = 0.013`) while intrinsic `r_A` stays positive (`+0.118`). Quadratic depth residualization reduces `diff_r_A` hits from `96` to **`1`** (`FOS–TNFAIP3`, `+0.452, FDR = 0.0031`). |
| **Indonesia (`n=199`, `27` batches)** | **`40%–56%`** unpooled (`48%–62%` pooled) | **Bali Rural vs Urban (`0/12` adjusted DA)**: unpooled `batch_mode="block"` flags `71` `diff_r_A` pairs vs `5` bulk (`7` `diff_r_C`), whereas within-batch `batch_mode="pool"` (`min_donors=2`, leave-batch-out SEs `median = 0.054`) preserves effect concordance (`r = 0.830`) and leaves **`1` pair** at `FDR < 0.05` (`CD3D–JUNB`, `+0.489, FDR = 0.0064`). |

### 2.5 Automatic Technical QC & Patched Cross-Fit Alignment

Unsupervised discovery automatically flagged immediate-early stress (`FOS/DUSP1/JUNB/NFKBIA`) as `technical_flag=True` across **Stephenson (`P5`, `38.6%` IEG)**, **Perez SLE (`P3`, `34.1%` IEG)**, and **OneK1K (`P2`, `35.2%` IEG)**. Patched fold-screened `reproducibility()` and `crossfit_min_cosine` now cleanly catch unstable factors that previously passed fixed-gene split-half checks — notably **OneK1K `P4`** (`reproducibility = 0.207`, `crossfit_min_cosine = 0.030`, flagged in `crossfit_unreproduced = ['P4', 'P5', 'P6']`) and **Perez SLE `P4`** (`repro = 0.901`, `crossfit_min_cosine = 0.783 < 0.8`, flagged with an explicit alignment warning).

---

## 3. Artifacts on Disk
- **Indonesia PBMC**: [`runs/indonesia_2026/summary.json`](../runs/indonesia_2026/summary.json) ([`scripts/10_run-indonesia.py`](../scripts/10_run-indonesia.py))
- **Perez SLE**: [`runs/perez_sle_2022/summary.json`](../runs/perez_sle_2022/summary.json) ([`scripts/12_run-perez-sle.py`](../scripts/12_run-perez-sle.py))
- **OneK1K**: [`runs/onek1k_2022/summary.json`](../runs/onek1k_2022/summary.json) ([`scripts/11_run-onek1k.py`](../scripts/11_run-onek1k.py))
- **Multi-Atlas Publication Figures** ([`scripts/03_render-multi-atlas-figures.py`](../scripts/03_render-multi-atlas-figures.py) -> `runs/multi_atlas_figures/`):
  - **Fig M1** ([`figM1_retention_and_resolution.pdf`](../runs/multi_atlas_figures/figM1_retention_and_resolution.pdf) / [`.png`](../runs/multi_atlas_figures/figM1_retention_and_resolution.png) / [`.csv`](../runs/multi_atlas_figures/figM1_retention_and_resolution.csv))
  - **Fig M2** ([`figM2_simpsons_cancellation_and_coupling.pdf`](../runs/multi_atlas_figures/figM2_simpsons_cancellation_and_coupling.pdf) / [`.png`](../runs/multi_atlas_figures/figM2_simpsons_cancellation_and_coupling.png) / [`.csv`](../runs/multi_atlas_figures/figM2_simpsons_cancellation_and_coupling.csv))
  - **Fig M3** ([`figM3_onek1k_aging_and_buffering.pdf`](../runs/multi_atlas_figures/figM3_onek1k_aging_and_buffering.pdf) / [`.png`](../runs/multi_atlas_figures/figM3_onek1k_aging_and_buffering.png) / [`.csv`](../runs/multi_atlas_figures/figM3_onek1k_aging_and_buffering.csv))
  - **Fig M4** ([`figM4_multi_atlas_grn_deconfounding.pdf`](../runs/multi_atlas_figures/figM4_multi_atlas_grn_deconfounding.pdf) / [`.png`](../runs/multi_atlas_figures/figM4_multi_atlas_grn_deconfounding.png) / [`.csv`](../runs/multi_atlas_figures/figM4_multi_atlas_grn_deconfounding.csv))
