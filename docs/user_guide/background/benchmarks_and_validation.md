# Benchmarks & Real-Data Validation

## 0. `braidlet` v1.0.0 Verification & Million-Cell Scaling

All `braidlet` v1.0.0 verification suites were run under single-threaded BLAS
(`OMP_NUM_THREADS=1`) with fixed random seeds. The release passes all 28/28 unit and
end-to-end tests (including algebraic and statistical invariants `U1–U12`), real-count
permutation and falsification gates (`R1`, `R-Null-1`, `F1b`, `F2`, `F3_scale`), head-to-head
Python (`MOFA2`, `PyDESeq2`, `pertpy` `Milo`) and R/Bioconductor (`dreamlet`, `crumblr`,
`LEMUR`) competitor benchmarks, and multi-atlas cohort analyses. Across the full
replicate-scale raw Gamma–Poisson Negative Binomial (NB) simulation suite (`S1–S8`,
3,843.3 s), `braidlet` passed **18/20** automated gates with zero upper-gate Type I error
failures across all gated null regimes; the two exceptions reflect a conservative lower-bound
null rate and a simulator ceiling (Section 1). Memory is reported as peak resident set size
(RSS), confidence intervals as CIs, and false-positive rates as FPRs:

| Suite / Cohort | Scale | Key Measured Result |
|---|---|---|
| **`U1–U12` & End-to-End Tests** (`tests/`) | 28/28 passed | Exact total-variance conservation across annotation tiers ($< 10^{-12}$), exact repeated-measures mixed-model equivalence ($< 10^{-10}$), random-effects batch-null ratio 1.000, 1–5 tier ontologies, offline `.save()`/`.load()`. |
| **`S1–S8` Full Raw NB Suite** (`benchmarks/v1_nb_suite.py`) | 18/20 gates (3,843 s) | 95% jackknife CI coverage for composition ($C$), cell-intrinsic expression ($A$), and donor-level abundance–expression coupling ($\Delta$) = 98.3%–100% on nulls at 60% sparsity (90.0%–100% across all 32 regimes; attenuation-corrected $\Delta$ ratio 1.017); exogenous cell-level variance bias $-0.012$ / null FPR 0.058 vs raw $s^2/n$ 0.225; 0.0% boundary variance collapse; boundary-audit power 1.000. |
| **Falsification Gates (`F1b`, `F2`, `F3_scale`)** | 160 reps + 1.25M-cell audit | Cross-arm leakage FPR 0.0375–0.0688; boundary-bleed sensitivity 1.000, discrete FPR 0.000, hard-label bias 0.0035; 1.25M-cell nearest-neighbor audit in **11.5 s** at **0.2 MiB** RSS increase. |
| **Stephenson COVID-19 (`R1` + `R-Null-1`)** | 52,370 baseline cells (57,146 total), 113 donors, 6 $\to$ 42 | 8.4 s `backed="r"` curated stream at 0.51 GiB RSS (0.86 GiB full proof + mouse-spleen suite); 31–32 contrast nodes with a residual myeloid category (excluded cell fraction $2.22 \times 10^{-16}$), lineage decomposition residual $3.89 \times 10^{-16}$, tier variance difference $2.78 \times 10^{-17}$; 100 within-Site permutations empirical FPR **0.050–0.054**. |
| **OneK1K Aging PBMC** (`scripts/11_run-onek1k.py`) | 1,246,749 cells, 981 donors, 75 pools, 6 $\to$ 28 | Curated `backed="r"` stream **271.4 s** at **2.72 GiB** RSS (8.93 GiB full-suite peak vs 54.1 GiB in v0.9.0); 28/28 subtypes retained (0.0% cells excluded); tier variance difference **$1.39 \times 10^{-17}$**; 75-pool random-effects adjustment removes **8.7%–71.2%** of total inter-donor variance. |
| **HLCA Core Lung (Solid Tissue)** (`scripts/14_run-solid-tissue.py`) | 584,944 cells, 107 donors (166 samples), 14 datasets, 5 tiers (4 $\to$ 61) | Curated `backed="r"` stream **152.5 s** at **2.08 GiB** RSS (**3.45 GiB** full-suite peak); 5-tier variance difference **$2.78 \times 10^{-17}$**; 100% cells retained across 11 contrasts (closure residual $5.31 \times 10^{-16}$); 7.6%–59.7% parenchyma batch variance removed; 584k-cell scANVI graph audit in **21.9 s** (**0.000 GiB** RSS increase). |
| **Tabula Muris Senis Spleen** (`scripts/01_compute-proof-tables.py`) | 13 mice, 3 lineages (`species="auto"`) | Cross-species gene-filter detection and disk-backed `scran` smoke check: 41.15 s unsupervised (3-program) variance and age-contrast suite (0.86 GiB shared peak RSS), 13/13 mice retained, 0.0% cells excluded. |

## 1. Full Raw Negative Binomial Simulation Suite (`S1–S8`, `braidlet 1.0.0`)

To evaluate finite-sample calibration without Gaussian approximations,
`benchmarks/v1_nb_suite.py --reps-scale 1.0` (3,843.3 s, `OMP_NUM_THREADS=1`) simulates raw
integer Gamma–Poisson NB counts across eight suites (`S1–S8`):

| Suite | Focus | Key v1.0.0 Result | Comparator / Negative Control | Gate |
|---|---|---|---|---|
| **S1** (32 regimes, $D=30/80$, 4.5%–59.4% entries $<2$ cells) | Sparsity, CI coverage & attenuation-corrected $\Delta$ | 95% jackknife coverage 98.3%–100% on nulls at 60% sparsity (90.0%–100% all 32 regimes; conservative on quadratic functionals); attenuation-corrected $\Delta$ ratio **1.017**; 60% null FPR 0.000–0.067 | Naive plug-in subtraction max null FPR 0.133; complete-case donor retention drops to 0.0% at $\ge 30\%$ sparsity | 2/3 (0/60 in $D=30$ orthogonal 60%-sparse null below $\ge 0.015$ lower bound) |
| **S2** (`cDC1` null + `ASDC` absent in one arm) | Zero-leakage contrasts & residual lineage pooling | `cDC1` null FPR **0.067**, excluded cell fraction $4.26 \times 10^{-17}$, `ASDC` estimable 0.0% | Multivariate cross-subtype pooling control FPR **0.750** (mean false shift $+0.209$), `ASDC` falsely estimable 100% | 3/3 PASS |
| **S3** (Zero-inflated depth-confounded null & shift) | Exogenous inverse-library variance modeling (cell-level mean–variance confounding) | Bias **$-0.012$**, null FPR **0.058** (power 60.8%); matches pooled variance (null FPR 0.058, power 60.0%) under homogeneous depth while protecting heteroscedastic regimes | Raw $s^2/n$ bias $-0.024$, null FPR **0.225** (power 49.2%); Smyth empirical Bayes null FPR 0.067 | 2/2 PASS |
| **S4** (Binary broad-lineage shift) | Hierarchical lineage decomposition | Pure fine-subtype shift: **97.3%** fine-subtype compositional share; uniform DE shift: **97.7%** within-subtype share; max closure error $2.78 \times 10^{-16}$ | — | 3/3 PASS |
| **S5** (Correlated siblings, 28.8% zeros) | Tree-structured logistic-normal vs Dirichlet–Multinomial | Sibling correlation $r =$ **0.718**, compositional variance accuracy **1.007$\times$** | Dirichlet–Multinomial $r = 0.634$, variance accuracy 1.127$\times$; fixed-pseudocount CLR $+0.5$ reaches $r = 0.816$ on log-ratios but cannot estimate simplex variance $C$ | 2/2 PASS |
| **S6** ($D=48$ + $D=16$ small-$D$ stress) | Multi-level variance attribution & boundary stability | 100% pan-lineage selection, 100% rejection on branch/single-subtype regimes, max global-share error **0.0086**, 0.0% boundary variance collapse at $D=16$ | Unconstrained EM also had 0.0% collapse in this $D=16$ regime (no collapse triggered) | 4/4 PASS |
| **S7** ($U=10$ longitudinal + $D=40$ continuous) | Repeated-measures & continuous contrasts | Null max FPR **0.0375** (80 reps); continuous opposing shift: compositional power **1.000**, cell-intrinsic expression power **1.000** | Bulk linear slope power 0.517 (partial cancellation left residual bulk slope; model total power 0.850) | 1/2 (bulk 0.517 > $< 0.25$ simulator ceiling; `braidlet` 1.000) |
| **S8** (Exposure-dependent boundary bleed) | Non-destructive boundary audit vs soft/filtered labels | Audit power **1.000** ($p<0.01$), hard-label bias **$-0.0012$** | Naive soft-probability averaging expression bias **$-0.578$**; confidence-threshold filtering abundance shift **$-0.107$** | 1/1 PASS |

## 2. Head-to-Head Python Competitor Benchmarks (`braidlet 1.0.0`)

Head-to-head Python benchmarks were executed via `benchmarks/02_head_to_head_competitors.py`
(843.9 s, `seed = 0`), comparing `braidlet 1.0.0` against `mofapy2 0.7.5`
{cite:p}`Argelaguet2020`, `pydeseq2 0.5.4` {cite:p}`Love2014,Muzellec2023`, `pertpy 1.4.0`
{cite:p}`Dann2022,Heumos2026`, and `scanpy 1.12.6` {cite:p}`Wolf2018`.

### Track 1: Multi-donor factor recovery (`braidlet` v1.0.0 vs `MOFA2`)

| Dataset | Method | Donors / Views | Donor $\|r\|$ | Loading Cos (Cons. / Best) | COVID AUROC | CCA $r_1$ | Runtime | Decomposes $C,A,\Delta$ |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| Sim Balanced (0.1% $<2$ cells) | `braidlet v1.0` | 40 / 8 | **0.947** | **0.921** / 0.921 | — | — | **2.6 s** | Yes |
| Sim Balanced (0.1% $<2$ cells) | `MOFA2` | 40 / 8 | 0.722 | 0.681 / 0.702 | — | — | 4.3 s | No |
| Sim Sparse (28.0% $<2$ cells) | `braidlet v1.0` | 40 / 8 | **0.965** | **0.892** / 0.892 | — | — | **1.1 s** | Yes |
| Sim Sparse (28.0% $<2$ cells) | `MOFA2` | 40 / 8 | 0.579 | 0.590 / 0.584 | — | — | 3.8 s | No |
| Stephenson (6 lineages) | `braidlet v1.0` | 113 / 6 | — | — | **0.861** | **0.993** | 83.3 s | Yes |
| Stephenson (6 lineages) | `MOFA2` | 113 / 6 | — | — | 0.850 | **0.993** | **23.7 s** | No |
| Stephenson (42 subtypes) | `braidlet v1.0` | 113 / **42** | — | — | 0.860 | **0.984** | 87.0 s | Yes |
| Stephenson (42 subtypes) | `MOFA2` | 113 / 34 | — | — | **0.933** | **0.984** | **31.9 s** | No |

*Caveat*: Simulated cohorts use a shared cross-view loading basis and `min_cells = 2` views,
a setting favorable to `braidlet`'s pooled covariance model; standard `MOFAcellulaR` workflows
recommend `min_cells >= 15–25` {cite:p}`RamirezFlores2023`. Across the 42 fine subtypes of the
Stephenson COVID-19 cohort, `braidlet` v1.0.0 runs **3.6$\times$ faster** than v0.9.0 (87.0 s
vs 311.3 s), retains all 42/42 subtypes, and decomposes $C, A, I, \Delta$. In contrast,
`MOFA2` runs 2.7$\times$ faster than `braidlet` v1.0.0 (31.9 s) and achieves a higher
unsupervised COVID-19 area under the receiver operating characteristic curve (AUROC; 0.933 vs
0.860), but drops 8/42 sparse subtypes.

### Track 2: Opposing-shift (Simpson's cancellation) NB benchmark (Python & R/Bioconductor)

Python and R/Bioconductor methods were evaluated on identical raw NB cohorts ($D = 30$ donors,
$K = 4$ cell types, 240 genes, 5 replicates), with exact random-number-generator (RNG) parity
verified between `benchmarks/02_head_to_head_competitors.py` and
`benchmarks/04_run_r_benchmarks.py`:

| Method | Ecosystem | Cancelled TPR | Pure-Expr. TPR | Pure-Comp. FPR | Null FPR | Monocyte DA Power | Joint Cancel Decomposed | Runtime/rep | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`braidlet` v1.0.0** (199 draws) | Python | 61.3% *(100% sig.)* | 68.7% | **0.7%** | **1.2%** | **100.0%** | **61.3%** *(100% sig.)* | 0.81 s | **0.30 GiB** |
| **`dreamlet` 1.8.0** (Mono, global FDR) | R/Bioc | **100.0%** | **100.0%** | **0.7%** | **0.2%** | — | 0.0% | 2.00 s *(4 lin.)* | 1.16 GiB |
| **`dreamlet` 1.8.0** (Mono, within-Mono FDR) | R/Bioc | **100.0%** | **100.0%** | 2.7% | 1.7% | — | 0.0% | 2.00 s *(4 lin.)* | 1.16 GiB |
| **`crumblr` 1.2.0** (CLR DA) | R/Bioc | — | — | — | — | **100.0%** | 0.0% | **0.02 s** | 1.16 GiB |
| Bulk `PyDESeq2` 0.5.4 | Python | 76.0% | 100.0% | **99.3%** | 7.3% | — | 0.0% | 1.23 s | — |
| Per-lineage `PyDESeq2` (Mono) | Python | **100.0%** | **100.0%** | 1.3% | 1.5% | — | 0.0% | 1.20 s *(1 lin.)* | — |
| `pertpy` `Milo` (`SpatialFDR < 0.10`) | Python | — | — | — | — | 69.7% neighborhoods | 0.0% | 33.80 s | — |

Although parametric per-lineage `dreamlet` and `PyDESeq2` achieve higher single-gene
differential expression (DE) power (100.0% vs 61.3%–68.7% for `braidlet`'s 199-draw per-gene
wild bootstrap across 240 simultaneous genes; `braidlet` reaches 100.0% power at the
gene-signature level), and `crumblr` matches 100.0% differential abundance (DA) power in
0.02 s, `braidlet` is the only tested framework that jointly decomposes opposing donor-level
compositional and transcriptional shifts within a single model.

### Track 3: Real Stephenson 2021 COVID-19 synthesis (Python & R/Bioconductor)

Real-data benchmarks compared methods on 52,370 baseline PBMCs across 113 donors
(`~Site + sex + Status`) using `benchmarks/02_head_to_head_competitors.py` (Python:
`PyDESeq2`, `pertpy` `Milo`) and `benchmarks/04_run_r_benchmarks.py` with
`benchmarks/04_r_competitors.R` (R 4.5.1, `SerialParam()`, single-threaded BLAS, `seed = 0`:
`dreamlet 1.8.0` {cite:p}`Hoffman2026dreamlet`, `crumblr 1.2.0`
{cite:p}`Hoffman2026crumblr`, and `lemur 1.11.1` {cite:p}`AhlmannEltze2025`):

- **Runtimes and memory**: Disk-backed curated `braidlet` v1.0.0 (6 $\to$ 42, 5 signatures:
  46.1 s, **1.48 GiB** RSS; unsupervised 6-program 6 $\to$ 42: 107.2 s fit, 3.73 GiB; Track 3
  Python run: 103.4 s) vs `crumblr` (0.045 s on 6 lineages, 0.072 s on 42 subtypes, 0.70 GiB
  RSS), `dreamlet` (38.6 s / 2.55 GiB on 6 lineages; 61.3 s / 2.99 GiB on 42 subtypes),
  `lemur` (162.4 s fit / **12.94 GiB** peak RSS on the top 3,000 highly variable genes
  [HVGs]), 6-lineage `PyDESeq2` (190.6 s; bulk 56.6 s), and `pertpy` `Milo` (483.6 s, 1,199
  neighborhoods, 321 significant).
- **`crumblr` 1.2.0 vs `braidlet` composition (`m.bridge(da=...)`, 6/6 and 42/42 matched)**:
  - Across 6 coarse lineages: Pearson $r = 0.914$ ($p = 0.011$), Spearman $\rho = 0.714$, and
    100% (2/2) sign agreement on significant lineages (`B_lineage`, `Unconv_T`).
  - Across 42 fine subtypes using an identical flat 42-way centered log-ratio (CLR) estimand:
    Pearson **$r = 0.954$** ($p = 1.32 \times 10^{-22}$), Spearman **$\rho = 0.950$**, 95.2%
    (40/42) overall sign agreement, 100% (25/25) sign agreement on significant subtypes, and
    100% (14/14) of `braidlet` FDR $< 0.05$ calls replicated by `crumblr` (Jaccard 0.560).
  - Under `braidlet`'s hierarchical 6 $\to$ 42 within-parent sibling CLR, correlation is
    $r = 0.819$ ($p = 3.40 \times 10^{-11}$, 83.3% sign agreement), reflecting the distinct
    estimand: `B_naive` rises globally ($+0.277$ flat CLR), whereas it declines *within B
    cells* ($-0.523$ sibling CLR) relative to expanding `Plasmablast` ($+1.050$) and
    `Plasma_cell_IgG` ($+1.243$).
  - `crumblr`'s fixed `pseudocount = 0.5` compresses sparse log-fold changes (ordinary
    least-squares slope 0.664) and calls 5-cell `CD4.Th2` and 13-cell `ILC2` significant at
    $\text{FDR} \le 0.01$, whereas `braidlet` propagates multinomial sampling uncertainty
    ($\text{FDR} = 0.22$ and $0.11$).
- **`dreamlet` 1.8.0 vs `braidlet` & `PyDESeq2` (`m.bridge(de=...)`)**:
  - Across 6 lineages (28,338 tests, 5,674 global FDR $< 0.05$): `m.bridge(de=dreamlet)` matched
    native `dreamlet` columns with `max_de_overlap_frac = 1.000` (mean 0.649 across 6
    unsupervised programs; 1.000 on 4/5 curated signatures) and correlated signed
    $\log_2\text{FC}$ with `braidlet` cell-intrinsic expression shifts at $r = 0.624$
    ($p = 1.36 \times 10^{-4}$).
  - **Independent replication of `PyDESeq2` discordance gene sets**: `dreamlet` replicated
    **20/20** (100%, $r = 0.991$) concordant genes and **20/20** (100%, $r = 0.910$) bulk-masked
    lineage DE genes in the exact same top lineage. Among the 14 bulk-only `PyDESeq2` genes
    (median `braidlet` compositional share 50.6%), **11/14 (78.6%)** remained non-significant in
    every individual lineage in `dreamlet`, including **6/6 (100%)** B-cell compositional
    markers (`EAF2` 88.2%, `COBLL1` 86.5%, `PLPP5` 83.8%, `P2RX5` 77.5%, `STAP1` 77.5%,
    `BLNK` 76.5%). Of the 3 genes that `dreamlet` detected (`MRPL12`, `TAF4B`, `KLRG1`),
    `braidlet` had already flagged `MRPL12` (cell-intrinsic $\text{FDR} = 0.025$) and `TAF4B`
    (cell-intrinsic $\text{FDR} = 0.0072$) as cell-intrinsic expression shifts.
  - **Fine-subtype retention (42 subtypes)**: Only 30/42 subtypes passed `processAssays`
    (`min.cells = 5, min.samples = 4`) and **27/42 (64.3%)** produced a `StatusCovid`
    coefficient (15/42 = 35.7% dropped, including `Plasmablast`, `Plasma_cell_IgG`, and
    `C1_CD16_mono`), retaining 1,602/2,973 (53.9%) non-zero donor-subtype entries and
    49,058/52,370 (93.7%) cells (6.3% of cells dropped), versus **100.0%** donor and cell
    retention in `braidlet`.
- **`LEMUR` 1.11.1 vs `braidlet` (`m.bridge(lemur=...)`)**:
  - Fitted on 3,000 HVGs ($n_{\text{embedding}} = 15$; `align_harmony()` failed under CRAN
    `harmony 2.0.5` with `Argument max.iter is unhandled`, so standard `lemur` was run without
    Harmony), requiring **12.94 GiB** peak RSS (8.7$\times$ higher than the disk-backed
    curated `braidlet` run).
  - Identified 881/3,000 DE neighborhoods (212 localized difference-in-differences); 679/881
    (77.1%) spanned cross-lineage `"Mixed"` neighborhoods (median 22,426 cells, or 42.8% of
    PBMCs; median lineage purity 43.8%), recovering 18/18 concordant HVGs but only **3/18
    (16.7%)** bulk-masked lineage-DE HVGs. `adapt_lemur` matched R barcode purity at 100%, and
    simultaneous `m.bridge(de=dreamlet, da=crumblr, lemur=lemur)` executed end-to-end.
- **Python `PyDESeq2` & `pertpy` `Milo` bridge**: `PyDESeq2` max program top-gene overlap
  reached 100% (6 programs spanning 2.0%–12.0% of per-lineage DE genes). `Milo` median `logFC`
  correlated with `braidlet` coarse CLR at $r = 0.543$ ($p = 0.266$), agreeing on `B_lineage`
  ($+0.69$/$+0.42$) and `Unconv_T` ($-0.61$/$-0.41$), whereas `Milo` detected fine-subtype
  `Myeloid` expansion ($+1.11$, 49.6% significant neighborhoods) that averaged out in coarse
  lineage CLR ($-0.08$).

## 3. Disk-Backed HDF5 `scran` vs `library` Scaling (500k & 1.25M OneK1K)

Disk-backed scaling was benchmarked with `scripts/13_bench-backed-scran.py` on 500,000 and
1,246,749 OneK1K PBMCs $\times$ 35,528 genes (981 donors, 28 subtypes, 6 unsupervised
programs, 2,000 screened genes, `backed="r"`, `OMP_NUM_THREADS=1`, isolated child processes):

| Tier (`backed="r"`) | Mode | Fit + Variance Wall-Clock | Peak RSS | Max Tier $V_{\text{obs}}$ Difference | Screened Gene Overlap | Matched Program Cosines (Median / All 6) |
|---|---|---:|---:|---:|---:|---|
| **500,000 cells** | `size_factors="scran"` | 949.0 s (940.4 + 8.6 s) | **6.90 GiB** | $8.88 \times 10^{-16}$ | 1,881 / 2,000 (94.1%) | **0.9818** (0.998, 0.994, 0.984, 0.980, 0.975, 0.817) |
| **500,000 cells** | `size_factors="library"` | 591.8 s (581.7 + 10.1 s) | **7.00 GiB** | $6.66 \times 10^{-16}$ | — | — |
| **1,246,749 cells** | `size_factors="scran"` | 2,094.2 s (2,083.7 + 10.5 s) | **7.04 GiB** | $1.11 \times 10^{-15}$ | 1,910 / 2,000 (95.5%) | **0.9790** (0.987, 0.984, 0.983, 0.975, 0.829, 0.782) |
| **1,246,749 cells** | `size_factors="library"` | 1,132.5 s (1,119.4 + 13.1 s) | **7.16 GiB** | $1.78 \times 10^{-15}$ | — | — |

Relative to v0.9.0 at 500,000 cells (2,342.8 s and 47.73 GiB for `scran`; 2,126.6 s and
47.68 GiB for `library`), v1.0.0 runs **2.5$\times$–3.6$\times$ faster** using
**6.8$\times$–6.9$\times$ less RAM**. Scaling 2.5$\times$ in cell count from 500,000 to
1,246,749 cells adds only **$+0.14$ GiB** to peak RSS (6.90 $\to$ 7.04 GiB), confirming
near-constant streaming memory for disk-backed unsupervised `scran` program discovery at
million-cell scale.

## 4. Historical `v0.9.0` Baseline Archive

The frozen pre-unification v0.9.0 benchmark suite (flat empirical Bayes shrinkage without
multi-tier mixed modeling, `bl.coexpression`, and pre-streaming `DonorMoments`) is archived at
git tag `v0.9.0` (`1500e78`) to reproduce v1.0.0's 19.8$\times$–25.2$\times$ curated-stream
(6.1$\times$–14.4$\times$ full-suite) RAM reductions and exact multi-tier variance
conservation.
