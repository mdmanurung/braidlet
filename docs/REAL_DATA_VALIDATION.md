# Real-Data Validation: Stephenson et al. (2021) COVID-19 PBMCs & TMS Mouse Spleen

Unified post-refactor validation results for `braidlet 0.9.0` (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, `seed=0`, [`scripts/01_compute-proof-tables.py`](../scripts/01_compute-proof-tables.py) completing all five proof suites in **`135.6s`**) on the human COVID-19 PBMC scRNA-seq cohort from Stephenson et al. (*Nature Medicine*, 2021; **57,146 cells × 16,299 genes**, **113 independent donors**: 90 Covid, 23 Healthy, adjusted for `Site` and `sex`, plus **10 paired longitudinal `D0`/`D28` patients**) and the `backed="r"` Tabula Muris Senis Mouse Spleen cohort (**3,619 cells**, **13 mice**).

## 1. Cohort Design & Preprocessing

The preparation script [`scripts/prep_stephenson.py`](../scripts/prep_stephenson.py) builds `data/stephenson_2021_clean.h5ad` from `data/stephenson_2021_subsampled.h5ad`:

1. **Raw count recovery**: Recovers exact integer UMI counts per cell via `round(expm1(X) / min_nonzero_per_cell)` (maximum rounding error `0.000478`).
2. **Independent-donor two-group cohort**: Subsets to `Status` ∈ `{Covid, Healthy}` and non-malignant PBMC lineages (`Platelets`, `RBC`, `HSC_*`, `B_malignant` excluded), yielding **57,146 cells × 16,299 genes** across **113 independent donors** (**90 Covid**, **23 Healthy**).
3. **Donor-constant metadata**: `Status` (stratum), `Site` (batch: `Cambridge`, `Ncl`, `Sanger`), and `sex` are constant within every `patient_id`.
4. **Identities & coarse resolution check**: Maps `author_cell_type` to **6 PBMC lineages** (`B_lineage`, `CD4_T`, `CD8_T`, `Myeloid`, `NK`, `Unconv_T`), with [`scripts/stephenson_coarse_identities.json`](../scripts/stephenson_coarse_identities.json) collapsing `CD4_T`, `CD8_T`, and `Unconv_T` into `T_cell` (4 coarse levels).

## 2. Coarse 6-Lineage Unsupervised Analysis (`Site + sex` Adjusted)

Running `bl.analyse(..., identity_key="pbmc_lineage", batch_key="Site", covariate_keys=["Site", "sex"], n_permutations=999)` (`97.9s` including `P4` null calibration) retains **106/113 complete-case donors** (`85/90` Covid, `21/23` Healthy) and auto-selects rank **10**:

- **Cross-fit reproduced programmes** (`reproducibility >= 0.8` and `crossfit_min_cosine >= 0.8`): **P1** (Type I IFN / ISG, `repro = 0.976`, `crossfit_min_cosine = 0.966`), **P2** (`repro = 0.829`, `crossfit_min_cosine = 0.808`), and **P4** (Cytotoxic effector, `repro = 0.959`, `crossfit_min_cosine = 0.938`).
- **Automated QC**: **P5** (`ZFP36, DUSP1, JUNB, FOS`) is automatically flagged technical (`technical_flag=True`, `top_immediate_early = 0.386 > 0.30`).

| Programme | Covid Obs Var | Comp Share | Act Share | $\Delta$ Share (95% CI, `delta_perm_p`) | `Healthy − Covid` Total | `direct_ref` | `indirect_ref` | `interaction_shift` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1 (ISG)** | 20.491 | 6.5% | **73.8%** | +15.7% (`[+1.4%, +29.9%]`, `0.201`) | **-4.004** | -4.155 | -0.087 | +0.238 |
| **P2** | 9.946 | 18.3% | 67.9% | +6.3% (`[-16.6%, +29.3%]`, `0.545`) | **-1.768** | -1.979 | -0.048 | +0.259 |
| **P4 (Cytotoxic)** | 11.387 | 44.2% | 24.0% | **+29.5% (`[+20.7%, +38.2%]`, `0.002`)** | **-1.368** | -1.427 | +0.025 | +0.035 |

## 3. Paired Longitudinal Human COVID-19 PBMCs (`D0` Acute → `D28` Convalescent)

Within `data/stephenson_2021_clean.h5ad`, **10 Cambridge patients** contribute paired Acute (`D0`) and Convalescent (`D28`) visits (**20 paired samples**, **9,308 cells**, `donor_key="patient_id"`, `sample_key="patient_visit"`, `stratum_key="Collection_Day"`, `rare_identity_strategy="shrink"`, `n_programmes=3`, `baselines=True`, `n_permutations=499`, `13.7s`). `bl.analyse()` fits `model="lmm_random_intercept"`, `inference="wild_cluster_webb6"` ($U = 10 < 12$), `paired_donors=10`:

| Programme | `D28 − D0` Total (SE, FDR) | `direct_ref` (SE, $p$, FDR) | `indirect_ref` (SE, $p$, FDR) | `interaction_shift` | `bulk_shift` / `pairing_cov_shift` | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| **P1 (Type I IFN)** | **-1.723** (0.377, **`0.024`**) | **-2.071** (0.466, `0.010`, **`0.024`**) | +0.356 (0.168, `0.102`, `0.153`) | -0.008 | -1.762 / -0.039 | Intrinsic IFN shutdown partially offset by myeloid recovery |
| **P2** | -0.209 (0.164, `0.256`) | -0.354 (0.183, `0.100`, `0.100`) | +0.137 (0.100, `0.230`, `0.230`) | +0.007 | -0.238 / -0.029 | Non-significant background factor |
| **P3 (Cytotoxic)** | **+1.013** (0.251, **`0.024`**) | **+0.372** (0.124, `0.016`, **`0.024`**) | +0.570 (0.225, `0.054`, `0.153`) | +0.071 | +0.767 / -0.246 | Combined intrinsic (`+0.372`) & compositional (`59.8%` Shapley) rebound |

- **Comparison with univariate paired DA**: Standard paired CLR DA (`res_long.da`) identifies **0/6 lineages at `clr_fdr < 0.05`**.
- **Paired longitudinal co-variation (`22` immune genes, `231` pairs, `D0` vs `D28`, depth-adjusted + in-fold jackknife refit)**: Isolates **`3` within-lineage IFN pairs** at BH `FDR < 0.05`: `IRF7–OAS1` (`diff_r_A = -0.700`, SE `0.106`, `FDR = 0.022`), `IFI6–MX1` (`-0.650`, SE `0.116`, `FDR = 0.026`), and `MX1–OAS1` (`-0.617`, SE `0.110`, `FDR = 0.026`).

## 4. Continuous & Categorical Clinical Severity (`Healthy` → `Critical`, `113` Donors)

Running `bl.contrast()` with continuous clinical severity (`Healthy=0` to `Critical=5`; `Site + sex` adjusted; `999` Rademacher wild-cluster draws) across 4 immune signatures verifies exact slope additivity (`composition + activity == total` to `< 1e-11`):

| Signature | Total Slope / Step (SE, FDR) | Composition Slope (FDR) | Activity Slope (FDR) | Comp Share | Takeaway |
|---|---:|---:|---:|---:|---|
| **Myeloid_Alarmin** | +0.0363 (0.0184, `0.112`) | +0.0016 (`0.916`) | **+0.0347 (`0.0020`)** | 4.5% | Within-lineage severity escalation |
| **Cytotoxic** | +0.0056 (0.0181, `0.751`) | -0.0130 (`0.477`) | **+0.0186 (`0.0053`)** | -232.6% | **Simpson's cancellation**: activity rises while NK/CD8 decline masks bulk slope |
| **Plasmablast** | **+0.0197** (0.0042, **`0.0040`**) | **+0.0057 (`0.048`)** | **+0.0140 (`0.0020`)** | 29.1% | Joint plasmablast expansion + per-cell secretory induction |
| **ISG_IFN** | +0.0228 (0.0135, `0.125`) | -0.0021 (`0.477`) | +0.0249 (`0.0570`) | -9.3% | Non-monotone peak in acute moderate disease |

- **Categorical severity sensitivity** ([`fig1_severity_categorical.csv`](../runs/proof_figures/tables/fig1_severity_categorical.csv), each severity level vs `Healthy`, `Site + sex` adjusted):
  - **`ISG_IFN` non-monotonicity**: peaks at `Moderate` (`total = +0.336`, `direct_ref = +0.326`, `FDR = 0.0013`) and `Mild` (`+0.273`, `direct_ref = +0.275`, `FDR = 0.0040`), declines in `Severe` (`+0.222`, `direct_ref = +0.223`, `FDR = 0.0027`), and drops sharply in `Critical` (`+0.071`, `direct_ref = +0.088`, `FDR = 0.0040`).
  - **`Cytotoxic` cancellation**: masked in `Moderate` (`total = +0.050`, `FDR = 0.571` vs `direct_ref = +0.136`, `FDR = 0.0040`, `indirect_ref = -0.071`) and `Critical` (`total = -0.033`, `FDR = 0.771` vs `direct_ref = +0.057`, `indirect_ref = -0.085`).

## 5. Sparse 42-Subtype EB Shrinkage, EB Batch Sensitivity & Depth-Adjusted GRNs

- **42-subtype EB shrinkage & batch sensitivity (`author_cell_type`, `10.8s`)**: Complete-case `drop_donors` retains `0/113` donors at `min_cells = 2`; `rare_identity_strategy="shrink"` retains **113/113 donors** (`eb_delta_attenuation = 0.62–0.84` in Covid, `0.42–0.65` in Healthy) with `0` negative variance components. EB-aware `batch_stratified_decomposition` evaluates all **`8/8` stratum-signature rows** (`90` Covid across `3` sites, `23` Healthy across `2` sites) and flags site sensitivity on Covid `ISG_IFN` and `Myeloid_Alarmin` (`batch_flag=True`, `sign_reversed=False`) while clearing `Cytotoxic` and `Plasmablast` (`batch_flag=False`).
- **Full-matrix depth-adjusted GRN jackknife FDR (`45` immune genes, `990` Covid pairs, `4.8s`)**: Identifies **`326` `r_A` edges** and **`131` `r_Delta` edges** at `FDR < 0.05` in Covid, separating lineage-marker compositional edges (`CD3D–CD3E` `r_C = +0.889`, `MS4A1–CD79A` `r_C = +0.930`) from within-lineage intrinsic co-variation (`FOS–JUNB` `r_A = +0.854`, `STAT1–ISG15` `r_A = +0.782`, `IRF7–IFI6` `r_A = +0.888`, `IRF7–ISG15` `r_A = +0.950`).
- **TMS Mouse Spleen `backed="r"` under default `size_factors="scran"` (`29.2s`)**: Streams `data/tms_spleen_clean.h5ad` (`3,619` cells, `13` mice) directly from HDF5 without materialising `X`, resolving `--species auto` to `mouse`, retaining `13/13` mice, and fitting continuous age contrasts (`3/18/24m`).
