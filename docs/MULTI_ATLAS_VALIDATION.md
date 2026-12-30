# Multi-Atlas Validation Synthesis

Cross-cohort validation of `braidlet 0.9.0` across **three public CELLxGENE human PBMC atlases** (**2,930,727** filtered PBMCs, **1,441** independent donors, **1,461** samples) alongside the Stephenson et al. (2021) COVID-19 PBMC cohort (**57,146** cells, **113** donors; see [REAL_DATA_VALIDATION.md](REAL_DATA_VALIDATION.md)) — totaling **2,987,873 PBMCs across 1,554 independent donors**.

## 1. Cohort Scale, Runtime & Empirical-Bayes Retention Rescue

| Atlas | Filtered Cells | Donors (Samples) | Identities (Fine / Coarse) | Covariates / Batches | Runtime (Peak RSS) | Complete-Case Retained (`min_cells=2`) | `shrink` Retained |
|---|---:|---:|---:|---|---:|---:|---:|
| **Indonesia PBMC** (`Fachrul & Gallego Romero 2026`, [`scripts/10_run-indonesia.py`](../scripts/10_run-indonesia.py)) | 432,659 | 199 (206; 7 paired) | 12 / 6 | 27 batches, sex, age, processing time | `1,482.9s` (`46.9 GiB`) | 44 / 199 (`22.1%`) | **199 / 199 (`100%`)** |
| **Perez SLE** (`Perez et al. 2022, Science`, [`scripts/12_run-perez-sle.py`](../scripts/12_run-perez-sle.py)) | 1,251,319 | 261 (274; 11 paired) | 22 / 10 | cohort, sex, age, ancestry | `2,067.9s` (`29.7 GiB`) | 85 / 261 (`32.6%`) | **261 / 261 (`100%`)** |
| **OneK1K** (`Yazar et al. 2022, Science`, [`scripts/11_run-onek1k.py`](../scripts/11_run-onek1k.py)) | 1,246,749 | 981 (981) | 28 / 6 | 75 pools, sex, age (19–97) | `5,483.8s` (`58.9 GiB`) | 0 / 981 (`0.0%`) | **981 / 981 (`100%`)** |
| *Stephenson COVID-19* (`Stephenson et al. 2021`) | 57,146 | 113 (113 + 10 paired) | 42 / 6 | 3 sites, sex | `254.0s` | 0 / 113 (`0.0%`) | **113 / 113 (`100%`)** |
| **Total (4 Human PBMC Atlases)** | **2,987,873** | **1,554** | **12–42 fine** | — | — | **129 / 1,554 (`8.3%`)** | **1,554 / 1,554 (`100%`)** |

Complete-case donor filtering discards **91.7%** of donors on standard fine-subtype PBMC annotations due to structural zeros in rare subsets (`cDC1`, `ASDC`, `pDC`, `Plasmablast`). Within-stratum Empirical-Bayes shrinkage (`rare_identity_strategy="shrink"`, `posterior=True`) retains **100%** of donors across all four atlases with zero cross-stratum leakage.

---

## 2. Five Cross-Atlas Findings Missed by Standard DE / DA

### 2.1 Coarse Annotations Systematically Hallucinate Intrinsic Expression Shifts (Resolution Artifacts)

| Cohort & Contrast | Feature | Coarse Comp Share | Fine Comp Share | Shift | Mechanism |
|---|---|---:|---:|---:|---|
| **OneK1K Aging** (`6` vs `28`, `n=981`) | `Cytotoxic_Senescent` | `38.4%` | **`87.8%`** | `+49.4%` | `CD8 TEM` / `NK` / `CD4 CTL` replace `CD8 Naive` (`clr=-0.0368/yr, FDR=2.0e-91`); true intrinsic slope drops `4.6×` (`+0.0045/dec, FDR=0.003`) |
| **OneK1K Aging** (`6` vs `28`, `n=981`) | `P4` (Cytotoxic) | `34.2%` | **`85.5%`** | `+51.4%` | Same T/NK subtype turnover (`act=+0.069/dec, FDR=0.006`) |
| **OneK1K Aging** (`6` vs `28`, `n=981`) | `Naive_T` | `27.6%` | **`76.9%`** | `+49.3%` | Per-cell `Naive_T` inside `CD8 Naive` stays flat (`0.380 → 0.383`) across age deciles |
| **OneK1K Aging** (`6` vs `28`, `n=981`) | `P1` & `ISG_IFN` | `act FDR=0.0015 / 0.0165` | **`act FDR=0.498 / 0.354` (NULL)** | `-56.3% / -31.0%` | Coarse intrinsic aging signal disappears completely at 28 subtypes |
| **Perez SLE** (`10` vs `22`, `n=256`) | `CytoT_GZMH` | `4.4%` (`95.6%` intrinsic) | **`72.8%`** | `+68.4%` | `CytoT_GZMH+` expansion replaces `T8_naive` inside `T8` (`PNDE=+0.0072, FDR=0.047`) |
| **Indonesia Highland** (`6` vs `12`, `n=87`) | `Cytotoxic` | `40.4%` | **`64.1%`** | `+23.7%` | `CD8+ T` vs `Naïve CD8+ T` turnover (`PNDE=+0.051, FDR=0.006`) |

### 2.2 Simpson's Cancellation Hides Real Effects in Bulk Totals Across Every Atlas

| Cohort & Contrast | Feature | Bulk `total` (FDR) | Direct `PNDE` / Activity (FDR) | Indirect `PIE` / Comp (FDR) | Result |
|---|---|---:|---:|---:|---|
| **Indonesia: Papuan vs Balinese** | `Plasmablast` | `-0.0043` (`0.074`, NULL) | **`-0.0082` (`0.002`)** | **`+0.0043` (`0.021`)** | Complete cancellation (`comp_share=-96.5%`, invariant after excluding 8 Malaria+ donors) |
| **Indonesia: Papuan Highland vs Lowland** | `Myeloid_Alarmin` | `+0.0169` (`0.437`, NULL) | **`+0.0234` (`0.008`)** | `-0.0065` | Masked highland myeloid induction (invariant without malaria: `+0.0233, FDR=0.006`) |
| **Perez SLE: Flare vs Managed** | `Myeloid_Alarmin` | `-0.030` (`0.679`, NULL) | **`+0.1060` (`0.002`)** | `-0.130` | Strong flare alarmin activation cancelled by myeloid fraction drop |
| **Perez SLE: Asian vs European SLE** | `ISG_IFN` / `P2` | NULL (`FDR >= 0.072`) | **`+0.0589` / `+1.144` (`0.024`)** | `-0.00004` / `+0.071` (`0.99/0.95`) | 100% intrinsic Asian SLE hyper-IFN elevation (`comp_share=-0.04%`) |
| **OneK1K: Male vs Female** | `P3` (HLA-II) | `-0.038` (`0.302`, NULL) | `+0.014` | **`-0.055` (`0.002`)** | Male B-cell depletion offset by positive intrinsic HLA-II |
| **OneK1K: Continuous Aging (`28` subtypes)** | `P3` (HLA-II) | `+0.0092/dec` (`0.371`, NULL) | `-0.0074/dec` | **`+0.0166/dec` (`0.006`)** | Opposing compositional rise and intrinsic drop (`cancellation_ratio=2.62×`) |

### 2.3 Donor Coupling ($\Delta$) & VanderWeele Synergy (`int_med`) Expose Non-Additive Regimes

- **Disease-specific ISG amplification (Perez SLE)**: Unsupervised `P2` (`IFITM3, IFI6, ISG15, IFI44L, LY6E`, `repro=0.986`) shows significant positive coupling in SLE (`delta_share=+17.5%`, `delta_perm_p=0.002`, `batch_flag=False`) vs NULL in controls (`+7.2%, p=0.632`), plus positive VanderWeele synergy (`int_med=+0.450, +11.4%, FDR=0.006`; curated `ISG_IFN` `+16.0%, FDR=0.003`).
- **Homeostatic negative buffering vs cytotoxic amplification (OneK1K, `n=981`)**: `P3` (HLA-II, `repro=0.987`) shows negative buffering (`delta_share=-29.7%` female, `95% CI [-56.9%, -2.6%]`, `spearman=-0.164, p=9.3e-5`; `-23.0%` male, `p=0.0015`) — donors with fewer MHC-II-high cells express more HLA-II per cell — while `P1` (`+20.2%/+22.7%, p=0.002`) and `P4` cytotoxic (`+9.4%/+7.6%, p=0.002`; male `int_med=+0.0069, FDR=0.036`) amplify positively.
- **Population-structured coupling & opposing synergy (Indonesia)**: Amplified coupling concentrates in Papuan communities (`Papuan highland`: `ISG_IFN +21.7% p=0.006`, `Cytotoxic +21.5% p=0.027`, `P2 +22.7% p=0.036`; `Papuan lowland`: `Antigen_Presentation +28.7% p=0.010`, `Plasmablast +28.0% p=0.031`, buffered `Myeloid_Alarmin -21.3% p=0.042`). In `Papuan vs Balinese`, monocyte-polarized `P2` exhibits negative synergy (`int_med=-0.493, FDR=0.012`), cutting 25% off the bulk shift as `CD14+ Monocytes` deplete while upregulating `P2` intrinsically (`+12.29`).

### 2.4 Bilinear GRN Decomposition (`bl.coexpression`) Separates Simpson's Paradox from True Wiring

| Atlas (`45–46` Immune Genes, `990–1,035` Pairs) | Compositional Share of Strong Bulk Edges (`|r_obs|>=0.45`) | Key Rewiring / Coupling Discovery |
|---|---:|---|
| **OneK1K (`n=981`, `75` pools)** | **`81.1%`** (`163/201`) | Only `14.9%` (`30/201`) are truly regulatory (`20` cross-lineage ISG + `10` AP-1/NF-$\kappa$B, ~80% `r_A_inter`). **All `21/21` non-ISG bulk aging-rewiring hits (`diff_r_obs_fdr<0.05`) have `diff_r_A ≈ 0.000 (FDR=1.0)`** — 100% compositional/coupling (`MS4A1–MZB1 diff_r_C=+0.700, FDR=4.6e-4`). |
| **Perez SLE (`n=261`, pooled cohorts)** | **`58.0%`** SLE / **`64.5%`** Normal | **`14/14` (`100%`) of ALL `diff_r_Delta (FDR<0.05)` edges across 990 pairs are `ISG ↔ T4_naive`** (`44/66` pairs `r_Delta_fdr<0.05` in SLE vs `0/66` Normal; `IFI44L–LEF1 diff_r_Delta=-0.386, FDR=0.011`), while intrinsic `r_A=+0.128` stays positive — directly proving cross-compartment abundance–activity coupling. `96` edges rewire in `diff_r_A` (`OAS1–RSAD2 +0.285`, `JUNB–NFKBIA +0.321`). |
| **Indonesia (`n=199`, `27` batches)** | **`30–54%`** | **Bali Rural vs Urban (`0/12` adjusted DA)**: **`62` pairs at `diff_r_A_fdr<0.05` vs `7` bulk**; `64/66` ISG–ISG pairs gain `r_Delta` (`+0.173`, shifting top intra driver to `CD14+ Monocyte`), and `MARCO` gains regulatory coupling with `OAS1`/`IRF7` (`diff_r_A=+0.181/+0.161, FDR<=0.036`). |

### 2.5 Automatic Technical & Outlier QC Replicates Across All Atlases

Unsupervised discovery automatically flagged ex-vivo immediate-early stress (`FOS/DUSP1/JUNB/NFKBIA`) as `technical_flag=True` in **Stephenson (`P5`, `36.7%` IEG)**, **Perez SLE (`P3`, `34.1%` IEG)**, and **OneK1K (`P2`, `35.2%` IEG)**, and separated single-donor/lncRNA artifacts via split-half reproducibility (`cosine < 0.8`) in all four cohorts.

---

## 3. Artifacts on Disk
- **Indonesia PBMC**: [`runs/indonesia_2026/summary.json`](../runs/indonesia_2026/summary.json) ([`scripts/10_run-indonesia.py`](../scripts/10_run-indonesia.py))
- **Perez SLE**: [`runs/perez_sle_2022/summary.json`](../runs/perez_sle_2022/summary.json) ([`scripts/12_run-perez-sle.py`](../scripts/12_run-perez-sle.py))
- **OneK1K**: [`runs/onek1k_2022/summary.json`](../runs/onek1k_2022/summary.json) & [`runs/onek1k_2022/report.md`](../runs/onek1k_2022/report.md) ([`scripts/11_run-onek1k.py`](../scripts/11_run-onek1k.py))
- **Multi-Atlas Publication Figures** ([`scripts/03_render-multi-atlas-figures.py`](../scripts/03_render-multi-atlas-figures.py) -> `runs/multi_atlas_figures/`):
  - **Fig M1** ([`figM1_retention_and_resolution.pdf`](../runs/multi_atlas_figures/figM1_retention_and_resolution.pdf) / [`.png`](../runs/multi_atlas_figures/figM1_retention_and_resolution.png) / [`.csv`](../runs/multi_atlas_figures/figM1_retention_and_resolution.csv)): Fine-subtype donor retention under within-stratum EB shrinkage vs complete-case filtering across 4 PBMC atlases (`n=1,554` donors, `min_cells` 1–20), coarse-vs-fine composition-share shifts, and OneK1K (`n=981`) donor bulk vs intra-`CD8 Naive` `Naive_T` scores across age (decile medians ± IQR, Spearman $r$).
  - **Fig M2** ([`figM2_simpsons_cancellation_and_coupling.pdf`](../runs/multi_atlas_figures/figM2_simpsons_cancellation_and_coupling.pdf) / [`.png`](../runs/multi_atlas_figures/figM2_simpsons_cancellation_and_coupling.png) / [`.csv`](../runs/multi_atlas_figures/figM2_simpsons_cancellation_and_coupling.csv)): Six cross-atlas Simpson's cancellation contrasts (`Estimate/SE ± 1.96`, covariate-adjusted WLS/LMM, wild-cluster BH FDR) and cross-atlas donor pairing ($\Delta$) variance shares with leave-one-donor-out 95% jackknife CIs and batch-blocked permutation $p$-values.
  - **Fig M3** ([`figM3_onek1k_aging_and_buffering.pdf`](../runs/multi_atlas_figures/figM3_onek1k_aging_and_buffering.pdf) / [`.png`](../runs/multi_atlas_figures/figM3_onek1k_aging_and_buffering.png) / [`.csv`](../runs/multi_atlas_figures/figM3_onek1k_aging_and_buffering.csv)): OneK1K (`n=981` donors, 75 pools + sex adjusted) continuous aging slopes per decade (95% CI) at 6 coarse lineages vs 28 fine subtypes, paired with per-donor `P3` (HLA-II) composition vs activity scatter (`female n=565`, `male n=416`, OLS ± 95% band, Spearman $r$).
  - **Fig M4** ([`figM4_multi_atlas_grn_deconfounding.pdf`](../runs/multi_atlas_figures/figM4_multi_atlas_grn_deconfounding.pdf) / [`.png`](../runs/multi_atlas_figures/figM4_multi_atlas_grn_deconfounding.png) / [`.csv`](../runs/multi_atlas_figures/figM4_multi_atlas_grn_deconfounding.csv)): Cross-atlas regime shares among strong bulk pairs (`|r_obs| >= 0.45`), OneK1K aging bulk (`diff r_obs`) vs intrinsic (`diff r_A`) rewiring across 990 pairs, and Perez SLE (`n=261`) intrinsic (`diff r_A`) vs coupling (`diff r_Δ`) differential co-variation (jackknife BH FDR < 0.05).
