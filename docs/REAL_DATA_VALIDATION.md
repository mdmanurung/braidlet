# Real-Data Validation: Stephenson et al. (2021) COVID-19 PBMCs & TMS Mouse Spleen

Validation results for `braidlet 0.9.0` (single-core, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, `seed=0`) on the human COVID-19 PBMC scRNA-seq cohort from Stephenson et al. (*Nature Medicine*, 2021; **57,146 cells × 16,299 genes**, **113 independent donors**: 90 Covid, 23 Healthy, adjusted for `Site` and `sex`, plus **10 paired longitudinal `D0`/`D28` patients**) and the `backed="r"` Tabula Muris Senis Mouse Spleen cohort (**3,619 cells**, **13 mice**).

## 1. Cohort Design & Preprocessing

The preparation script [`scripts/prep_stephenson.py`](../scripts/prep_stephenson.py) builds `data/stephenson_2021_clean.h5ad` from `data/stephenson_2021_subsampled.h5ad`:

1. **Raw count recovery**: Recovers exact integer UMI counts per cell via `round(expm1(X) / min_nonzero_per_cell)` (maximum rounding error `0.000478`).
2. **Independent-donor two-group cohort**: Subsets to `Status` ∈ `{Covid, Healthy}` and non-malignant PBMC lineages (`Platelets`, `RBC`, `HSC_*`, `B_malignant` excluded), yielding **57,146 cells × 16,299 genes** across **113 independent donors** (**90 Covid**, **23 Healthy**).
3. **Donor-constant metadata**: `Status` (stratum), `Site` (batch: `Cambridge`, `Ncl`, `Sanger`), and `sex` are constant within every `patient_id`.
4. **Identities & coarse resolution check**: Maps `author_cell_type` to **6 PBMC lineages** (`B_lineage`, `CD4_T`, `CD8_T`, `Myeloid`, `NK`, `Unconv_T`), with [`scripts/stephenson_coarse_identities.json`](../scripts/stephenson_coarse_identities.json) collapsing `CD4_T`, `CD8_T`, and `Unconv_T` into `T_cell` (4 coarse levels).

## 2. Coarse 6-Lineage Unsupervised Analysis (`Site + sex` Adjusted)

Running `bl.analyse(..., identity_key="pbmc_lineage", batch_key="Site", covariate_keys=["Site", "sex"], baselines=True, n_permutations=199)` completes in **`204.7s`**, retaining **106/113 donors** (`85/90` Covid, `21/23` Healthy) and auto-selecting rank **8**:

- **Reproducible programmes** (`split-half cosine >= 0.8`): **P1** (Type I IFN / ISG, `0.969`: `IFITM1, IFI6, IFI44L, ISG15, IFI27`), **P2** (Myeloid alarmin, `0.921`: `IFI27, RNASE2, CLU, S100A8, S100A12`), and **P4** (Cytotoxic effector, `0.922`: `NKG7, GNLY, CST7, GZMH, PRF1`).
- **Automated QC**: **P5** (`ZFP36, DUSP1, JUNB, FOS`) is automatically flagged technical (`technical_flag=True`, `top_immediate_early = 0.367 > 0.30`).

| Programme | Covid Obs Var | Comp Share | Act Share | $\Delta$ Share (`delta_perm_p`) | `Healthy − Covid` Total (FDR) | `pnde` | `pie` | `int_med` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1 (ISG)** | 19.221 | 7.1% | **73.5%** | +15.3% (`0.245`) | **-3.985** (`0.013`) | -4.126 | -0.094 | +0.235 |
| **P2 (Alarmin)** | 8.053 | 41.9% | 20.9% | +28.5% (`0.600`) | **-1.905** (`0.013`) | -1.996 | -0.168 | +0.261 |
| **P4 (Cytotoxic)** | 12.055 | 46.6% | 19.4% | **+32.2% (`0.005`)** | **-1.426** (`0.040`) | -1.487 | +0.015 | +0.044 |

## 3. Paired Longitudinal Human COVID-19 PBMCs (`D0` Acute → `D28` Convalescent)

Within `data/stephenson_2021_clean.h5ad`, **10 Cambridge patients** contribute paired Acute (`D0`) and Convalescent (`D28`) visits (**20 paired samples**, **9,308 cells**, `donor_key="patient_id"`, `sample_key="patient_visit"`, `stratum_key="Collection_Day"`, `rare_identity_strategy="shrink"`, `n_programmes=3`, `baselines=True`, `n_permutations=499`). `bl.analyse()` completed in **`29.1s`** with `model="lmm_random_intercept"`, `inference="wild_cluster_webb6"` ($U = 10 < 12$), `paired_donors=10`, and closed-form Satterthwaite degrees of freedom (`min=9.00, median=9.01, max=9.15`):

| Programme (Top Genes) | `D0` Act / Comp Share | `D28 − D0` Total (SE, $p$, FDR) | `pnde` ($p$) | `pie` ($p$) | `int_med` ($p$) | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| **P1** (`IFI27, RNASE2, IFI44L, IFITM3, RNASE1`) | **93.8%** / 6.6% | **-1.535** (0.402, `0.016`, **`0.024`**) | **-2.044 (`0.010`)** | **+0.518 (`0.030`)** | -0.008 (`0.900`) | Direct IFN shutdown partially offset by myeloid recovery |
| **P2** (`MTRNR2L8, GPRIN1, LINC00211`) | 90.2% / 1.1% | -0.225 (0.159, `0.222`, `0.222`) | -0.352 (`0.098`) | +0.118 (`0.350`) | +0.009 (`0.542`) | Non-significant background factor |
| **P3** (`NKG7, GNLY, GZMH, CST7, GZMA`) | 15.2% / **54.6%** | **+1.894** (0.405, `0.008`, **`0.024`**) | **+0.367 (`0.046`)** | **+1.458 (`0.012`)** | +0.069 (`0.050`) | Rebound dominated by NK + CD8 T compositional recovery |

- **Comparison with univariate paired DA**: Standard paired CLR DA (`res_long.da`) identifies **0/6 lineages at `clr_fdr < 0.05`**, whereas the LMM contrast resolves coordinated cytotoxic compositional recovery (`P3` `pie=+1.458`, `p=0.012`) and separates opposing direct vs compositional shifts in `P1`.
- **Paired longitudinal GRN rewiring (`22` immune genes, `D0` vs `D28`, `1.01s`)**: `bl.coexpression(..., donor_key="patient_id", sample_key="patient_visit", eb_shrink=True)` isolates within-lineage IFN regulatory decoupling using paired leave-one-patient-out SEs:
  - `ISG15 – IFIT3`: `r_obs` drops `+0.981 → +0.202` (`diff_r_C=+0.045`, **`diff_r_A=-0.889`**, SE `0.254`, $p=0.0067$, `regulatory`).
  - `ISG15 – MX1`: `r_obs` drops `+0.973 → +0.043` (`diff_r_C=-0.060`, **`diff_r_A=-0.766`**, SE `0.239`, $p=0.0107$, `regulatory`).
  - `IRF7 – IFIT3`: `r_obs` drops `+0.944 → +0.019` (`diff_r_C=-0.069`, **`diff_r_A=-0.745`**, SE `0.265`, $p=0.0204$, `regulatory`).

## 4. Continuous Clinical Severity Slope (`0 = Healthy` → `5 = Critical`, `113` Donors)

Running `bl.contrast()` with continuous clinical severity (`Healthy=0` to `Critical=5`; `Site + sex` adjusted; `999` Rademacher wild-cluster draws; **`0.53s`**) across 4 immune signatures verifies exact slope additivity (`composition + activity == total` to `< 1e-11`):

| Signature | Total Slope / Step (SE, FDR) | Composition Slope (FDR) | Activity Slope (FDR) | Comp Share | Takeaway |
|---|---:|---:|---:|---:|---|
| **Myeloid_Alarmin** | +0.0363 (0.0184, `0.112`) | +0.0016 (`0.915`) | **+0.0347 (`0.0020`)** | 4.5% | Within-lineage severity escalation |
| **Cytotoxic** | +0.0056 (0.0181, `0.751`) | -0.0130 (`0.476`) | **+0.0186 (`0.0053`)** | -232.6% | **Simpson's cancellation**: activity rises while NK/CD8 lymphopenia masks bulk slope |
| **Plasmablast** | **+0.0197** (0.0042, **`0.0040`**) | **+0.0057 (`0.040`)** | **+0.0140 (`0.0020`)** | 29.1% | Joint plasmablast expansion + per-cell secretory induction |
| **ISG_IFN** | +0.0228 (0.0135, `0.125`) | -0.0021 (`0.476`) | +0.0249 (`0.0570`) | -9.3% | Non-monotone peak in acute moderate disease |

## 5. Sparse 42-Subtype EB Shrinkage, Full-Matrix GRN FDR & Backed `scran`

- **Unsupervised 42-subtype EB shrink (`author_cell_type`, `n_programmes=4`, `254.0s`)**: Complete-case `drop_donors` retains `0/113` donors; `rare_identity_strategy="shrink"` retains **113/113 donors** with **0 negative variance components** and auto-discovers the ISG programme (**P2**: `IFITM1, IFI27, IFI6, IFITM3, ISG15`, Covid `activity_share=47.0%`, `delta_share=29.3%`, `pnde=-3.963`, `pie=-0.441`).
- **Full-matrix GRN jackknife FDR & identity attribution (`45` immune genes, `1,980` stratum-pairs, `6.14s`)**: Identifies **`367` `r_A` edges** and **`296` `r_Delta` edges** at `FDR < 0.05` in Covid plus **`6` `diff_r_A` rewired edges** (`Covid` vs `Healthy`, `FDR < 0.05`), separating compositional edges (`CD3D–CD3E` `r_C=+0.906`, `MS4A1–CD79A` `r_C=+0.912`) from regulatory GRNs (`FOS–JUNB` `r_A=+0.953`, `STAT1–ISG15` `r_A=+0.745`, `IRF7–IFI6` `r_A=+0.818`).
- **TMS Mouse Spleen `backed="r"` under default `size_factors="scran"` (`29.2s`)**: Streams `data/tms_spleen_clean.h5ad` (`3,619` cells, `13` mice) directly from HDF5 without materialising `X`, resolving `--species auto` to `mouse`, retaining `13/13` mice, and fitting continuous age contrasts (`3/18/24m`).
- **Vectorized WLS/LMM speed**: `200` features × `6` identities × `113` donors × `999` wild-cluster draws in **`9.55s`** (WLS); `50` features × `6` identities × `30` paired subjects × `999` draws in **`4.29s`** (LMM).
