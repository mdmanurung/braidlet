# Multi-Atlas PBMC Synthesis (2.99M Cells)

Unified post-refactor validation of `braidlet 0.9.0` (`seed=0`, marginal-null wild-cluster
contrasts, quadratic depth-adjusted co-variation with in-fold EB/depth jackknife refitting,
fold-screened `reproducibility()` + `crossfit_min_cosine`, and EB-aware
`batch_stratified_decomposition`) across **four public human PBMC atlases** totaling
**2,987,873 PBMCs across 1,554 independent donors** ({cite:p}`Fachrul2026,Perez2022,Yazar2022,Stephenson2021`).

## 1. Cohort scale, runtime & Empirical-Bayes retention rescue

| Atlas | Filtered Cells | Donors (Samples) | Identities (Fine / Coarse) | Covariates / Batches | Runtime (Peak RSS) | Complete-Case (`min_cells=2`) | `shrink` Retained (`eb_delta_attenuation`) |
|---|---:|---:|---:|---|---:|---:|---:|
| **Indonesia PBMC** ({cite:p}`Fachrul2026`) | 432,659 | 199 (206; 7 paired) | 12 / 6 | 27 batches, sex, age, proc. time | `1,045.7 s` (`50.0 GiB`) | 44 / 199 (`22.1%`) | **199 / 199 (`100%`)** (`0.96`) |
| **Perez SLE** ({cite:p}`Perez2022`) | 1,251,319 | 261 (274; 11 paired) | 22 / 10 | cohort, sex, age, ancestry | `2,116.6 s` (`31.2 GiB`) | 85 / 261 (`32.6%`) | **261 / 261 (`100%`)** (`0.96–0.97`) |
| **OneK1K** ({cite:p}`Yazar2022`) | 1,246,749 | 981 (981) | 28 / 6 | 75 pools, sex, age (19–97) | `4,606.5 s` (`58.8 GiB`) | 0 / 981 (`0.0%`) | **981 / 981 (`100%`)** (`0.91–0.97`) |
| **Stephenson COVID-19** ({cite:p}`Stephenson2021`) | 57,146 | 113 (113 + 10 paired) | 42 / 6 | 3 sites, sex | `135.6 s` (`< 4 GiB`) | 0 / 113 (`0.0%`) | **113 / 113 (`100%`)** (`0.42–0.84`) |
| **Total (4 PBMC Atlases)** | **2,987,873** | **1,554** | **12–42 fine** | — | — | **129 / 1,554 (`8.3%`)** | **1,554 / 1,554 (`100%`)** |

Complete-case filtering discards **91.7%** of donors on standard fine-subtype annotations due
to structural zeros (`cDC1`, `ASDC`, `pDC`, `Plasmablast`), whereas within-stratum EB shrinkage
retains **100%** of donors across all four atlases and evaluates **100%** of EB batch-sensitivity
rows (`12/12` OneK1K, `12/12` Perez SLE, `24/24` Indonesia, `8/8` Stephenson 42 subtypes).

## 2. Five recurring biological & statistical patterns

### 2.1 Annotation granularity transfers apparent activity into composition

| Cohort & Contrast | Feature | Coarse Comp Share | Fine Comp Share | Shift | Mechanism |
|---|---|---:|---:|---:|---|
| **OneK1K Aging** (`6` vs `28`, `n=981`, OOF) | `Cytotoxic_Senescent` | `38.4%` | **`87.8%`** | `+49.4 pp` | `CD8 TEM` / `NK` / `CD4 CTL` replace `CD8 Naive`; intrinsic slope drops `4.6×` (`+0.0208 → +0.0045/dec`, `FDR=0.003`) |
| **OneK1K Aging** (`6` vs `28`, `n=981`, OOF) | `P1` (OOF cross-fit) | `44.1%` (`act FDR=0.0030`) | **`98.1%` (`act FDR=0.745` NULL)** | `+54.0 pp` | Coarse intrinsic aging signal vanishes at 28 subtypes |
| **OneK1K Aging** (`6` vs `28`, `n=981`) | `Naive_T` | `27.6%` | **`76.9%`** | `+49.3 pp` | Per-cell `Naive_T` inside `CD8 Naive` stays flat (`r=-0.04, p=0.24`) |
| **OneK1K Aging** (`6` vs `28`, `n=981`) | `ISG_IFN` | `46.7%` (`act FDR=0.0165`) | **`79.1%` (`act FDR=0.354` NULL)** | `+32.5 pp` | Coarse intrinsic aging becomes non-significant at 28 subtypes |
| **Perez SLE** (`10` vs `22`, matched `ct_cov267`, `n=256`) | `CytoT_GZMH` | **`2.4%`** (`direct_ref FDR=0.0015`) | **`72.8%`** (`direct_ref FDR=0.041`) | **`+70.4 pp`** | Identical `bulk_shift=+0.0276`; `CytoT_GZMH+` expansion replaces `T8_naive` inside `T8` |
| **Indonesia Highland** (`6` vs `12`, `n=87`, `8/12` adj.) | `Cytotoxic` | `38.5%` | **`62.2%`** | `+23.7 pp` | `CD8+ T` vs `Naïve CD8+ T` turnover (`direct_ref=+0.0509, FDR=0.003`) |

### 2.2 Simpson's cancellation masks real effects in bulk totals

| Cohort & Contrast | Feature | Bulk `total` (FDR) | `direct_ref` / Activity (FDR) | `indirect_ref` / Comp (FDR) | Bulk Closure (`bulk_shift` / `pairing_cov_shift`) |
|---|---|---:|---:|---:|---:|
| **Indonesia: Papuan Highland vs Lowland** (`n=87`, `8/12` est.) | `Myeloid_Alarmin` | `+0.0169` (`0.437`, NULL) | **`+0.0234` (`0.008`)** | `-0.0054` (`0.738`) | `+0.0109` / `-0.0060` (no-malaria `direct_ref=+0.0233, FDR=0.006`) |
| **Perez SLE: Flare vs Managed** (`n=158` donors, `22/22`) | `Myeloid_Alarmin` | `-0.0298` (`0.679`, NULL) | **`+0.1060` (`0.004`)** | `-0.1298` (`0.195`) | `-0.0194` / `+0.0104` (retained at coarse-10 `n=165`) |
| **Perez SLE: Asian vs European SLE** (`n=158` donors) | `ISG_IFN` | `+0.0589` (`0.072`, NULL) | **`+0.0589` (`0.024`)** | `-0.00004` (`0.989`) | `comp_share=-0.04%` (intrinsic IFN elevation) |
| **OneK1K: Male vs Female** (`n=981`, `21/28` est., OOF) | `P3` (HLA-II) | `-0.0280` (`0.660`, NULL) | `+0.0148` (`0.938`) | **`-0.0445` (`0.014`)** | `-0.0207` / `+0.0074` |
| **OneK1K: Continuous Aging** (`n=981`, `28` subtypes, OOF) | `P3` (HLA-II) | `+0.0133/dec` (`0.442`, NULL) | `-0.0066/dec` (`0.745`) | **`+0.0199/dec` (`0.0020`)** | Opposing compositional rise and intrinsic drop |

### 2.3 Donor pairing ($\Delta$), batch sensitivity & descriptive interaction shifts

- **Perez SLE (`batch_flag=False`)**: Unsupervised `P2` (ISG, `repro=0.989`,
  `crossfit_min_cosine=0.988`, `eb_delta_attenuation=0.962`) displays positive pairing in SLE
  (`delta_share=+18.7%`, `delta_perm_p=0.002`, cohort-blocked `p=0.002`, `batch_flag=False`) vs
  NULL in healthy controls (`+9.5%, p=0.306`), alongside a positive descriptive interaction
  shift (`interaction_shift=+0.332, +6.3%, FDR=0.006` all-274; `+0.454, +11.5%, FDR=0.004` on
  `ct_cov267`).
- **OneK1K (`n=981`, `75` pools, OOF)**: `P1` (`repro=0.937`, `crossfit_min_cosine=0.929`)
  shows positive pairing (`+19.1%` female / `+21.4%` male, `delta_perm_p=0.002`, though EB
  `batch_sensitivity` flags pool magnitude sensitivity `batch_flag=True, sign_reversed=False`),
  while `P3` (HLA-II) attenuates to null under strict out-of-fold scoring (`-12.2%, p=0.110`
  female; `-3.0%, p=0.886` male).
- **Indonesia (`27` batches, `24/24` `batch_flag=False`)**: Positive pairing concentrates in
  Papuan highland (`ISG_IFN +21.7% p=0.006`, `Cytotoxic +21.5% p=0.027`,
  `Plasmablast +15.5% p=0.040`) and lowland (`Antigen_Presentation +28.7% p=0.010`,
  `Plasmablast +28.0% p=0.031`) communities.

### 2.4 Quadratic depth-adjusted co-variation & pooled batch jackknife

| Atlas (`45–46` Immune Genes, `990–1,035` Pairs) | Compositional Share of Strong Bulk Edges (`|r_obs|>=0.45`) | Key Differential Co-Variation Finding |
|---|---:|---|
| **OneK1K (`n=981`, `75` pools)** | **`86.6%`** (`181/209`) | Only `12.9%` (`27/209`) are intrinsic `r_A`-dominated. Quadratic depth adjustment + in-fold jackknife yields **`0`** aging rewiring hits at BH `FDR < 0.05` (eliminating all 17 pre-refactor false positives). |
| **Perez SLE (`n=261`, pooled cohorts)** | **`57.5%`** SLE (`138/240`) / **`72.8%`** Normal (`134/184`) | **`27/28` (`96.4%`) of all `diff_r_Delta (FDR<0.05)` edges are `ISG ↔ T4_naive`** (`54/66` pairs `r_Delta_fdr<0.05` in SLE, mean `r_Delta=-0.180`, `IFI44L–LEF1` `diff_r_Delta=-0.412, FDR=0.013`) while `r_A` stays positive (`+0.118`); quadratic depth leaves **`1`** `diff_r_A` hit (`FOS–TNFAIP3`, `+0.452, FDR=0.0031`). |
| **Indonesia (`n=199`, `27` batches)** | **`40%–56%`** unpooled (`48%–62%` pooled) | **Bali Rural vs Urban (`0/12` adjusted DA)**: unpooled `batch_mode="block"` flags `71` `diff_r_A` pairs, whereas within-batch `batch_mode="pool"` (`min_donors=2`, leave-batch-out median SE `0.054`) preserves effect concordance (`r=0.830`) and leaves **`1`** pair at `FDR < 0.05` (`CD3D–JUNB`, `+0.489, FDR=0.0064`). |

### 2.5 Automatic technical QC & fold-screened cross-fit alignment

Unsupervised discovery automatically flagged immediate-early stress (`FOS/DUSP1/JUNB/NFKBIA`)
as `technical_flag=True` across **Stephenson (`P5`, `38.6%` IEG)**, **Perez SLE (`P3`, `34.1%`
IEG)**, and **OneK1K (`P2`, `35.2%` IEG)**, while fold-screened `reproducibility()` and
`crossfit_min_cosine` cleanly flagged unstable factors (**OneK1K `P4`**: `0.207`/`0.030`;
**Perez SLE `P4`**: `0.901`/`0.783 < 0.8`).
