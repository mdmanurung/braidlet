# Stephenson COVID-19 PBMCs & TMS Mouse Spleen

This case study summarises the unified `braidlet 0.9.0` proof validation on the multi-centre
Stephenson et al. (2021) COVID-19 PBMC cohort ({cite:p}`Stephenson2021`; **57,146 cells ×
16,299 genes**, **113 independent donors**: 90 Covid, 23 Healthy, adjusted for `Site` and
`sex`, plus **10 paired longitudinal `D0`/`D28` patients**) and the `backed="r"` Tabula Muris
Senis Mouse Spleen cohort ({cite:p}`TabulaMurisSenis2020`; **3,619 cells**, **13 mice**). All
five proof suites run end-to-end in **`135.6 s`** on a single CPU core via
`scripts/01_compute-proof-tables.py`.

## 1. Coarse 6-lineage unsupervised discovery (`Site + sex` adjusted)

Retaining `106/113` complete-case donors (`85` Covid, `21` Healthy), auto-rank (`10`) recovers
three cross-fit reproduced programmes (`reproducibility >= 0.8` and
`crossfit_min_cosine >= 0.8`) while automatically flagging immediate-early stress `P5`
(`ZFP36, DUSP1, JUNB, FOS`; `38.6%` IEG mass) as `technical_flag=True`:

| Programme | Covid Obs Var | Comp Share | Act Share | $\Delta$ Share (95% CI, `delta_perm_p`) | `Healthy − Covid` Total | `direct_ref` | `indirect_ref` | `interaction_shift` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1 (ISG)** | 20.491 | 6.5% | **73.8%** | +15.7% (`[+1.4%, +29.9%]`, `0.201`) | **-4.004** | -4.155 | -0.087 | +0.238 |
| **P2** | 9.946 | 18.3% | 67.9% | +6.3% (`[-16.6%, +29.3%]`, `0.545`) | **-1.768** | -1.979 | -0.048 | +0.259 |
| **P4 (Cytotoxic)** | 11.387 | 44.2% | 24.0% | **+29.5% (`[+20.7%, +38.2%]`, `0.002`)** | **-1.368** | -1.427 | +0.025 | +0.035 |

## 2. Paired longitudinal `D0` Acute → `D28` Convalescent (`10` Cambridge patients)

Running `bl.analyse(..., donor_key="patient_id", sample_key="patient_visit", stratum_key="Collection_Day", rare_identity_strategy="shrink")`
(`13.7 s`) fits `model="lmm_random_intercept"` with `inference="wild_cluster_webb6"` ($U = 10$):

| Programme | `D28 − D0` Total (SE, FDR) | `direct_ref` (SE, $p$, FDR) | `indirect_ref` (SE, $p$, FDR) | `interaction_shift` | `bulk_shift` / `pairing_cov_shift` |
|---|---:|---:|---:|---:|---:|
| **P1 (Type I IFN)** | **-1.723** (0.377, **`0.024`**) | **-2.071** (0.466, `0.010`, **`0.024`**) | +0.356 (0.168, `0.102`, `0.153`) | -0.008 | -1.762 / -0.039 |
| **P2** | -0.209 (0.164, `0.256`) | -0.354 (0.183, `0.100`, `0.100`) | +0.137 (0.100, `0.230`, `0.230`) | +0.007 | -0.238 / -0.029 |
| **P3 (Cytotoxic)** | **+1.013** (0.251, **`0.024`**) | **+0.372** (0.124, `0.016`, **`0.024`**) | +0.570 (0.225, `0.054`, `0.153`) | +0.071 | +0.767 / -0.246 |

- Standard paired CLR DA finds `0/6` lineages at `FDR < 0.05`, whereas `braidlet` isolates both
  direct IFN shutdown (`P1`) and combined intrinsic + compositional cytotoxic rebound (`P3`).
- Paired longitudinal depth-adjusted co-variation (`22` immune genes, `231` pairs) isolates 3
  within-lineage IFN decoupling edges at BH `FDR < 0.05`: `IRF7–OAS1` (`diff_r_A=-0.700, FDR=0.022`),
  `IFI6–MX1` (`-0.650, FDR=0.026`), and `MX1–OAS1` (`-0.617, FDR=0.026`).

## 3. Continuous & categorical severity (`Healthy=0` → `Critical=5`, `113` donors)

| Signature | Total Slope / Step (SE, FDR) | Composition Slope (FDR) | Activity Slope (FDR) | Comp Share | Takeaway |
|---|---:|---:|---:|---:|---|
| **Myeloid_Alarmin** | +0.0363 (0.0184, `0.112`) | +0.0016 (`0.916`) | **+0.0347 (`0.0020`)** | 4.5% | Within-lineage severity escalation |
| **Cytotoxic** | +0.0056 (0.0181, `0.751`) | -0.0130 (`0.477`) | **+0.0186 (`0.0053`)** | -232.6% | **Simpson's cancellation** masked in bulk |
| **Plasmablast** | **+0.0197** (0.0042, **`0.0040`**) | **+0.0057 (`0.048`)** | **+0.0140 (`0.0020`)** | 29.1% | Joint expansion + secretory induction |
| **ISG_IFN** | +0.0228 (0.0135, `0.125`) | -0.0021 (`0.477`) | +0.0249 (`0.0570`) | -9.3% | Non-monotone peak in `Moderate` (`direct_ref=+0.326, FDR=0.0013`) |

## 4. Sparse 42-subtype EB shrinkage, GRNs & TMS Mouse Spleen

- **42 subtypes (`author_cell_type`)**: Complete-case retains `0/113` donors; `shrink` retains
  **`113/113`** (`0` negative variance components, `eb_delta_attenuation = 0.62–0.84` in Covid,
  `0.42–0.65` in Healthy) and evaluates `8/8` EB batch-sensitivity rows.
- **Depth-adjusted 45-gene Covid GRN (`990` pairs, `4.8 s`)**: Separates lineage-marker
  compositional edges (`CD3D–CD3E` `r_C=+0.889`, `MS4A1–CD79A` `r_C=+0.930`) from intrinsic
  within-lineage co-variation (`IRF7–ISG15` `r_A=+0.950`, `IRF7–IFI6` `r_A=+0.888`,
  `FOS–JUNB` `r_A=+0.854`, `STAT1–ISG15` `r_A=+0.782`).
- **Tabula Muris Senis Mouse Spleen (`backed="r"`, `29.2 s`)**: Streams `3,619` cells across
  `13` mice directly from HDF5 under default `size_factors="scran"`, auto-resolving
  `species="auto"` to `"mouse"` and fitting continuous aging contrasts (`3/18/24m`).
