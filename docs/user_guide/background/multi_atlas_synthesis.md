# Multi-Atlas Cohort Synthesis (3.57 Million Human PBMC & Lung Cells + Mouse Spleen)

Standard single-cell cohort analyses test **differential expression (DE)** within individual
cell types and **differential abundance (DA)** of cell-type proportions separately. As
described by the **DE–DA duality** in Bioconductor's *Orchestrating Single-Cell Analysis*
(OSCA; {cite:p}`Amezquita2020`), DE and DA represent two views of the same per-cell expression
matrix: refining annotations converts apparent within-lineage DE into between-subtype DA, and
transcriptional state transitions crossing a clustering boundary register as DA. `braidlet`
formalizes this duality quantitatively by conserving total inter-donor expression
variance across coarse and fine annotation tiers and separating cross-lineage compositional
shifts from within-lineage fine-subtype compositional shifts. It also measures donor-level
abundance–expression coupling and audits whether fine-subtype shifts sit on discrete versus
overlapping cell-state boundaries without altering hard-label point estimates.

Using `braidlet` v1.0.0 (`seed = 0`, single-pass disk-backed streaming directly from
`backed="r"` HDF5 files), we analyzed **five public human atlases** totaling **3,572,817
filtered cells across 1,661 independent donors**—four peripheral blood mononuclear cell
(PBMC) atlases (2,987,873 cells, 1,554 donors;
{cite:p}`Stephenson2021,Yazar2022,Perez2022,Fachrul2026`) and the five-tier **Human Lung
Cell Atlas (HLCA) Core** solid-tissue reference (584,944 cells, 107 donors;
{cite:p}`Sikkema2023`)—alongside a small-cohort cross-species smoke check on **Tabula Muris
Senis mouse spleen** ({cite:p}`TabulaMurisSenis2020`).

## 1. Cohort Scale, Memory Efficiency & Full Cell Retention

| Cohort | Filtered Cells | Donors (Samples) | Annotation Tiers (Coarse $\to$ Fine) | Curated Stream Time (RAM) | Full-Suite Peak RAM (vs v0.9.0) | Fine Subtypes Retained (Cells Excluded) | Max Tier Variance Difference / Lineage Closure Error |
|---|---:|---:|---|---:|---:|---:|---:|
| **Stephenson COVID-19** ({cite:p}`Stephenson2021`) | 57,146 (52,370 baseline) | 113 (+10 paired) | 6 $\to$ 42 (3 sites) | 8.4 s (0.51 GiB) | **0.86 GiB** (3.8 GiB) | **31–32 nodes** with residual myeloid category (0.0%) | $2.78 \times 10^{-17}$ / $3.89 \times 10^{-16}$ |
| **OneK1K Aging** ({cite:p}`Yazar2022`) | 1,246,749 | 981 (981) | 6 $\to$ 28 (75 pools) | 271.4 s (2.72 GiB) | **8.93 GiB** (54.1 GiB; **6.1$\times$** less) | **28 / 28** (0.0%) | $1.39 \times 10^{-17}$ / 0.0 |
| **Perez SLE** ({cite:p}`Perez2022`) | 1,251,319 | 261 (274; 11 longitudinal) | 10 $\to$ 22 (4 cohorts) | 273.9 s (1.52 GiB) | **4.07 GiB** (31.2 GiB; **7.6$\times$** less) | **22 / 22** (0.0%) | $3.47 \times 10^{-18}$ / $1.11 \times 10^{-16}$ |
| **Indonesia PBMC** ({cite:p}`Fachrul2026`) | 432,659 | 199 (206; 7 paired) | 6 $\to$ 12 (27 batches) | 189.8 s (1.99 GiB) | **3.46 GiB** (50.0 GiB; **14.4$\times$** less) | **12 / 12** (0.0%) | $2.73 \times 10^{-17}$ / $3.33 \times 10^{-16}$ |
| **HLCA Core Lung (Solid Tissue)** ({cite:p}`Sikkema2023`) | 584,944 | 107 (166; 32 multi-sample) | 4 $\to$ 11 $\to$ 27 $\to$ 51 $\to$ 61 (14 datasets, 11 studies) | 152.5 s (2.08 GiB) | **3.45 GiB** (no v0.9.0 baseline) | **4–61 nodes** across 11 contrasts (0.0%) | $2.78 \times 10^{-17}$ / $5.31 \times 10^{-16}$ |
| **Tabula Muris Senis Spleen** ({cite:p}`TabulaMurisSenis2020`) | 3,619 mouse spleen | 13 mice | 3 lineages (cross-species smoke check) | — | **0.86 GiB** (shared) | **3 / 3** (0.0%) | — / — |

Single-pass streaming cuts curated-analysis peak memory by **19.8$\times$–25.2$\times$** across
the three large human PBMC atlases (1.52–2.72 GiB vs 31.2–54.1 GiB in v0.9.0) and reduces
full-suite peak RAM by **6.1$\times$–14.4$\times$**. Complete-case filtering discards 91.7% of
donors on fine annotations, and flat regressions in v0.9.0 dropped 9/42 sparse subtypes (0.75%
of cells) on Stephenson COVID-19. By pooling low-support subtypes into a residual lineage
category (`P::other`), v1.0.0 retains **100% of donors (1,554/1,554) and 100% of cells** across
every contrast while conserving total inter-donor expression variance identically across coarse
and fine annotations ($\le 2.78 \times 10^{-17}$).

## 2. Dataset-by-Dataset Analysis: What `braidlet` Adds Beyond Standard DE & DA

### 2.1 COVID-19 PBMC cohort (Stephenson et al.; 52,370 baseline cells from 113 donors, plus 10 paired convalescent visits; 6 lineages and 42 subtypes)

- **Resolving disagreements between bulk and cell-type-specific DE:** In head-to-head
  comparisons against `PyDESeq2` (5,522 common genes) and `dreamlet` 1.8.0, genes significant
  only in bulk `PyDESeq2` ($n = 14$, non-significant in every individual lineage) were
  predominantly compositional (median compositional share 50.6%). This set included B-cell
  markers `EAF2` (88.2%), `COBLL1` (86.5%), `PLPP5` (83.8%), `P2RX5` (77.5%), `STAP1` (77.5%),
  and `BLNK` (76.5%), all 6/6 of which were also non-significant in every individual lineage in
  `dreamlet`. In contrast, genes concordant in bulk and lineage DE ($n = 20$; 20/20 replicated
  in `dreamlet`) were almost purely cell-intrinsic (median compositional share 2.7%, including
  interferon genes `IFI44L` at 0.15%, `MX1` at 0.63%, and `IFIT3` at 1.07%). Among lineage DE
  genes missed in bulk ($n = 20$; 20/20 replicated in `dreamlet`), 65.0% had opposing
  compositional and expression signs, and 5/20 reached cell-intrinsic $\text{FDR} < 0.05$
  (`CD82`, `KLF9`, `SRGN`, `LGALS9`, and `NKG7`). On 42 fine subtypes, `dreamlet` dropped
  15/42 sparse subtypes (including `Plasmablast`, `Plasma_cell_IgG`, and `C1_CD16_mono`,
  losing 6.3% of cells), whereas `braidlet` retained 100% of donors and cells through residual
  lineage pooling.
- **Quantifying fine-subtype compositional shifts versus within-subtype expression change:**
  Standard coarse-lineage DE shows nearly identical cytotoxic increases in CD8$^+$ T cells
  ($+0.2155$) and natural killer (NK) cells ($+0.1991$). Hierarchical lineage decomposition
  across 6 lineages and 42 subtypes (retaining sparse myeloid subsets via a residual myeloid
  category with 0% cell loss) attributed **90.8%** of the CD8$^+$ T-cell cytotoxic increase to
  **fine-subtype compositional shifts** (consistent under the DE–DA duality with either shifted
  subtype proportions or transcriptional state transitions across naive-to-effector boundaries;
  flagged `caution_bleed` by the nearest-neighbor audit), whereas **95.6%** of the NK-cell
  cytotoxic increase remained **within-subtype transcriptional upregulation** across fixed NK
  subtypes (audited `clean`). For myeloid alarmin expression ($+0.6798$), 65.7% reflected
  within-subtype transcriptional upregulation and 34.3% reflected fine-subtype compositional
  shift, although the nearest-neighbor audit flagged myeloid alarmin (`artifact_risk`, 4/5
  myeloid signatures) for substantial sibling boundary overlap.
- **Uncovering masked severity trends, longitudinal recovery, and donor coupling:** Across
  clinical severity (Healthy $= 0$ to Critical $= 5$), donor-average cytotoxic scores appeared
  flat (model total $-0.0033$ per step, $\text{FDR} = 0.848$), masking a significant
  cell-intrinsic cytotoxic increase ($+0.0089$ per step, $\text{FDR} = 0.020$) alongside a
  non-significant negative compositional slope ($-0.0121$ per step, $\text{FDR} = 0.737$). In
  the 10 paired acute-to-convalescent patients (day 0 to day 28, repeated-measures mixed model
  with Webb-6 bootstrap), curated cytotoxic recovery was primarily compositional ($+0.239$,
  $\text{FDR} = 0.050$), whereas naive T-cell expression declined intrinsically ($-0.072$,
  $\text{FDR} = 0.030$). Unsupervised program `P1` separated steep cell-intrinsic convalescent
  decline ($-3.498$, $\text{FDR} = 0.015$) from opposing compositional recovery ($+0.808$,
  $\text{FDR} = 0.009$), whereas `P3` rebounded concordantly on both axes (total $+3.227$,
  $\text{FDR} = 0.012$). Within COVID-19 patients, donors with higher proportions of responsive
  immune cells also expressed higher per-cell Type I interferon scores (`P4`: `IFITM1`,
  `IFI6`, `ISG15`, `IFI27`; split-half reproducibility 0.973), with positive donor-level
  abundance–expression coupling accounting for **16.9%** of variance at 6 lineages
  ($p = 0.020$) and **18.3%** at 42 subtypes ($p = 0.040$), versus no significant coupling in
  healthy controls ($p = 0.960$ and $0.695$).
- **Auditing cell-type boundary uncertainty without biasing estimates:** Auditing 275 directed
  sibling edges on the nearest-neighbor graph flagged 11 overlapping boundaries and classified
  the 25 parent-by-signature decompositions as 10 `clean`, 5 `caution_bleed`, and 10
  `artifact_risk`. This confirmed NK and unconventional T-cell results as `clean`, flagged
  CD8$^+$ T-cell cytotoxic fine-subtype shifts as `caution_bleed`, and marked myeloid (4/5
  signatures) and B-lineage (5/5) boundaries as `artifact_risk` without altering point
  estimates.

### 2.2 Population aging PBMC cohort (OneK1K; 1.25 million cells from 981 donors across 75 sequencing pools; 6 lineages and 28 subtypes)

- **Quantifying sequencing-pool variance and annotation-resolution effects:** Random-effects
  batch adjustment across the 75 sequencing pools removed **8.7%–71.2%** of **total
  inter-donor variance ($V_{\text{obs}}$)** attributable to pooling across the six curated
  signatures (naive B 8.7%, cytotoxic/senescent 16.9%, naive T 19.1%, Type I interferon 19.4%,
  plasmablast 52.6%, and myeloid inflammaging 71.2%). Conserving total inter-donor variance
  identically between 6 coarse and 28 fine labels (difference $1.39 \times 10^{-17}$)
  quantified how fine subtyping reallocates variance from apparent cell-intrinsic expression
  into cell-type composition (naive T compositional share increased from 40.8% to 73.7%,
  cytotoxic/senescent from 51.1% to 80.7%, and myeloid inflammaging from 53.2% to 73.6%).
- **Separating compositional aging from cell-intrinsic aging and fine-subtype shifts:**
  Retaining all 28/28 subtypes across sex-adjusted continuous aging and age-adjusted sex
  contrasts, interferon elevation with age ($+0.00346$ per decade, $\text{FDR} = 0.003$) was
  **89.4%** compositional ($+0.00309$, $\text{FDR} = 0.0024$) with no significant
  cell-intrinsic trend ($+0.00037$, $\text{FDR} = 0.588$). Between males and females
  (age-adjusted), donor-average interferon expression appeared null ($+0.00214$,
  $\text{FDR} = 0.262$), concealing a significant compositional shift ($+0.00590$,
  $\text{FDR} = 0.0030$). Hierarchical lineage decomposition of continuous aging (closure error
  0.0) showed that CD8$^+$ T-cell naive loss (84.8%) and CD8$^+$ / CD4$^+$ T-cell
  cytotoxic-senescent gains (78.9% and 78.7%) were predominantly fine-subtype compositional
  shifts (consistent under the DE–DA duality with either shifted subtype proportions or
  naive-to-memory state transitions across subtype boundaries), whereas NK-cell
  cytotoxic-senescent aging was **69.9%** within-subtype transcriptional upregulation.
  *Methodological note:* Donor age is imbalanced across OneK1K's 75 pools (one-way ANOVA
  $F = 3.75$, $p = 3.81 \times 10^{-21}$; sex $\chi^2 = 71.9$, $p = 0.55$), and
  `m.contrast()` currently adjusts fixed covariates rather than `(1|batch)` random effects, so
  OneK1K aging contrasts remain unadjusted for pool random effects and should be interpreted
  with this caveat.
- **Auditing reference-mapping confidence across 1.25 million cells & filtering technical programs:**
  Streaming Azimuth mapping confidence scores across all 1,246,749 cells flagged **27/28
  subtypes** for significant between-pool confidence drift (`cDC1` $R^2 = 0.759$,
  $p = 5.8 \times 10^{-17}$; `CD4 Naive` $R^2 = 0.702$, $p = 1.6 \times 10^{-195}$) and
  **12/28 subtypes** for age-associated confidence shifts at $\text{FDR} < 0.05$ (9 declining,
  led by `CD4 Naive` $-0.0067$ per decade, $\text{FDR} = 2.6 \times 10^{-31}$, and `CD8 Naive`
  $-0.0141$ per decade, $\text{FDR} = 1.5 \times 10^{-22}$; 3 increasing: `CD4 CTL`, `Treg`,
  and `cDC1`; 0/28 exceeding the 0.05 drop-flag threshold). Unsupervised discovery automatically
  flagged immediate-early stress `P2` (`DUSP1`, `FOS`, `CD69`; 40.7% immediate-early mass) and
  depth-correlated `P4–P6` ($|r| = 0.50–0.63$) as technical factors while passing reproducible
  cytotoxic `P1` (reproducibility 0.998) and `P3` (0.994).

### 2.3 Systemic lupus erythematosus PBMC cohort (Perez et al.; 1.25 million cells from 261 donors / 274 samples across 4 cohorts; 10 lineages and 22 subtypes)

- **Resolving opposing plasmablast shifts, isolating ancestry effects, and diagnosing cohort separation:**
  Comparing SLE patients against healthy controls (all 274 samples; 22/22 subtypes retained),
  donor-average plasmablast scores were non-significant (model total $+0.00207$,
  $\text{FDR} = 0.103$), concealing significant cell-intrinsic upregulation ($+0.00353$,
  $\text{FDR} = 0.006$) offset by significant compositional reduction ($-0.00146$,
  $\text{FDR} = 0.0072$; replicated in the 267-sample lymphocyte-subtyped subset). Within SLE
  patients, higher interferon expression in Asian versus European-ancestry donors was purely
  cell-intrinsic ($+0.0585$, $\text{FDR} = 0.012$; compositional contribution $-0.0009$,
  $\text{FDR} = 0.988$). For the flare versus managed SLE contrast across 165 SLE samples,
  design inspection revealed **quasi-complete separation with processing cohort**: processing
  cohort 3 contains all 19/19 flare samples (and 10/10 treated samples) alongside only 1/146
  managed samples (cohorts 2 and 4 contain 105 and 40 managed samples, respectively), leaving
  effective within-cohort overlap $n = 1$ and precluding valid cohort-adjusted flare inference
  ($\text{FDR} = 0.872–0.910$ across all six signatures).
- **Contrasting CD8$^+$ T-cell fine-subtype shifts against NK-cell within-subtype expression change:**
  Replicating the COVID-19 pattern, the SLE-associated `CytoT_GZMH` increase within CD8$^+$ T
  cells was **75.9%–78.9%** accounted for by fine-subtype compositional shifts (all 274 samples
  / 267-sample lymphocyte-subtyped subset), whereas within NK cells it was **98.1%–98.9%**
  within-subtype transcriptional upregulation.
- **Detecting lupus-specific donor-level abundance–expression coupling:** An unsupervised Type I
  interferon program (`P1`: `IFITM3`, `IFI6`, `ISG15`, `IFI44L`; reproducibility 0.989)
  showed significant positive donor-level abundance–expression coupling in SLE patients
  (**17.3%** of variance coarse, $p = 0.010$; **18.9%** fine, $p = 0.005$; longitudinal donor
  correlation 0.389), whereas healthy controls showed no significant coupling ($+8.4\%$,
  $p = 0.405$ coarse; $+5.2\%$, $p = 0.730$ fine). Depth-correlated `P4` ($r = 0.504$) was
  automatically flagged as technical.

### 2.4 Indonesian PBMC diversity cohort (Fachrul et al.; 432,659 cells from 199 donors / 206 samples across 27 batches; 6 lineages and 12 subtypes)

- **Uncovering two opposing shifts masked in donor averages:** Retaining all 12/12 cell types
  across all four contrasts, comparing Papuan versus Balinese donors exposed an exact opposing
  cancellation in plasmablasts: donor-average scores appeared null (model total $+0.00005$,
  $\text{FDR} = 0.966$), concealing a compositional increase ($+0.00808$, $\text{FDR} = 0.004$)
  offset by a cell-intrinsic expression decrease ($-0.00803$, $\text{FDR} = 0.004$). Comparing
  Papuan highland versus lowland communities ($n = 87$), donor-average myeloid alarmin
  expression was non-significant ($+0.0104$, $\text{FDR} = 0.655$), masking a significant
  cell-intrinsic highland elevation ($+0.0236$, $\text{FDR} = 0.008$) that replicated after
  excluding malaria-positive donors ($+0.0230$, $\text{FDR} = 0.008$).
- **Quantifying batch inflation, fine-subtype shifts, and donor coupling:** Random-effects batch
  adjustment across the 27 technical batches reduced median inter-donor variance by 29.2%
  (median adjusted-to-unadjusted variance ratio 0.708). Hierarchical lineage decomposition
  split the highland CD8$^+$ T-cell cytotoxic increase ($+0.3163$) into **54.4%** fine-subtype
  compositional shift (56.4% excluding malaria) and 45.6% within-subtype upregulation.
  Within-community variance partitioning further identified positive donor-level
  abundance–expression coupling in Papuan highland donors (Type I interferon $+17.7\%$,
  $p = 0.010$; cytotoxic $+26.0\%$, $p = 0.045$).

### 2.5 Human Lung Cell Atlas (HLCA) Core solid-tissue reference (Sikkema et al.; 584,944 cells from 107 healthy donors / 166 samples across 14 datasets, 11 studies, and 6 dissociation protocols; 5 nested tiers, 4 $\to$ 11 $\to$ 27 $\to$ 51 $\to$ 61 nodes)

- **Partially resolved 5-tier ontology & exact variance conservation at 2.08 GiB RAM:**
  Streaming HLCA Core directly from disk (`152.5 s`, 2.08 GiB curated RSS; 3.45 GiB full-suite
  peak) automatically resolved 418,277 (71.5%) trailing missing level-5 labels by synthesizing
  three explicit unspecified leaves (`Alveolar macrophages::unspecified`, `AT2::unspecified`,
  `Smooth muscle::unspecified`), retaining 132,912 partially resolved cells (22.7% of the atlas)
  with 0% cell loss. Total inter-donor variance ($V_{\text{obs}}$) was conserved identically
  across all five tiers (maximum discrepancy $2.78 \times 10^{-17}$ under `(1|dataset)`,
  $5.55 \times 10^{-17}$ within lung parenchyma alone). Random-effects batch adjustment removed
  45.2%–90.6% of total inter-donor variance across the 14 multi-region datasets and
  **7.6%–59.7%** strictly within lung parenchyma (66 donors, 8 datasets). From levels 1 to 5,
  compositional shares rose sharply for structured signatures (alveolar surfactant 5.5% $\to$
  43.0%, cytotoxic 31.4% $\to$ 75.7%, myeloid alarmin 24.4% $\to$ 58.0%, epithelial secretory
  44.8% $\to$ 67.3% with donor-level abundance–expression coupling $+12.6\%$, $p = 0.010$),
  whereas pan-compartment stress (`Stress_IEG`, 86.3% $\to$ 79.1% intrinsic) and interferon
  (`ISG_IFN`, 84.2% $\to$ 78.3% intrinsic) remained predominantly cell-intrinsic across all
  five tiers.
- **Anatomical opposing shifts & 5-tier lineage decomposition:** Along the continuous
  proximal-to-distal respiratory tract axis (165 samples / 106 donors, 17 paired multi-region
  donors, adjusted for sex, age, and study; 100% cells retained, closure residual 0.0),
  opposing axes buffered 79% of the epithelial secretory compositional drop (bulk $-0.183$ vs
  composition $-0.855$, $\text{FDR} = 0.006$, expression $+0.181$) and inverted bulk
  `Fibroblast_ECM` (bulk $-0.015$ vs composition $+0.054$, $\text{FDR} = 0.027$). Distal
  `Stress_IEG` elevation was compositional ($+0.134$, $\text{FDR} = 0.006$) rather than
  within-cell stress ($-0.056$, $\text{FDR} = 0.584$). Five-tier lineage decomposition separated
  fine-subtype compositional shifts (`Epithelial` surfactant 95.7%, `Club` secretory 86.9%,
  `Goblet` 74.2%) from purely within-subtype expression shifts (`Fibroblast lineage` ECM 99.9%,
  `Interstitial macrophages` alarmin 100.0%, `EC venous` vascular 99.4%, `Alveolar epithelium`
  stress 97.3%; all `clean`). Paired airway versus nose comparisons (12 within-donor pairs)
  detected all 9/9 curated signatures ($\text{FDR} < 0.05$), whereas healthy-cohort donor-level
  smoking, aging, and sex splits were null after 11 study fixed effects (with localized subtype
  smoking hits in `CD4 T cells` cytotoxic expression, $+0.078$, $\text{FDR} = 5.8 \times 10^{-4}$).
- **5-tier scANVI graph audit, ambient RNA spillover, and dissociation stress:** Auditing
  HLCA's official 584,944-cell scANVI graph (26.1 million edges) completed in **21.9 s** with
  **0.000 GiB** RSS increase: chain-rule entropy increased monotonically from level 1 to level 5
  (0.0057 $\to$ 0.1577 nats), anatomical auditing flagged 13 exposure-bleed edges while marking
  243/279 (87.1%) lineage decompositions `clean`, and smoking auditing flagged 0 bleed edges
  (288/288 `clean`). Compartment diagnostics directly quantified solid-tissue confounders:
  parenchymal `Alveolar_Surfactant` (epithelial 2.245) spilled 15$\times$–150$\times$ into
  non-epithelial parenchyma cells (0.102–0.148 vs 0.000–0.022 in nose/airway), and 1-hour cold
  protease dissociation ($n = 42$ samples) yielded 5.6$\times$–6.8$\times$ lower bulk
  `Stress_IEG` ($0.157 \pm 0.049$) than warm enzymatic protocols (0.880–1.074).

### 2.6 Mouse spleen aging smoke check (Tabula Muris Senis; 13 mice; 3 lineages)

- **Small-cohort cross-species generalization:** Streaming directly from disk with automatic
  mouse technical-gene filtering (`species = "auto"`), `braidlet` completed its unsupervised
  (3-program, `scran`-normalized) variance and age-contrast suite in 41.15 s, retained all
  13/13 mice across 3 lineages (B cells, CD4$^+$ T, CD8$^+$ T) with 0% excluded cells, and
  confirmed that inter-mouse variance was almost entirely cell-intrinsic ($\le 0.03\%$
  compositional share), with non-significant age contrasts at this sample size
  ($\text{FDR} \ge 0.102$). Because the 3 filtered cell types map one-to-one to 3 lineages,
  Tabula Muris Senis serves as a cross-species smoke check rather than a multi-tier hierarchy
  test.

## 3. Cross-Cohort Summary of Hierarchical Lineage Decomposition

Across all four human PBMC cohorts (maximum additive closure residual $\le 3.89 \times 10^{-16}$),
hierarchical lineage decomposition consistently contrasted CD8$^+$ T-cell fine-subtype
compositional shifts (consistent under the DE–DA duality with either shifted fine-subtype
proportions or transcriptional state transitions across expression-defined subtype boundaries)
against NK-cell within-subtype transcriptional upregulation:

| Cohort & Contrast | Broad Lineage | Gene Signature | Broad Lineage Shift | Within-Subtype Expression Change | Fine-Subtype Compositional Shift | Fine-Subtype Share |
|---|---|---|---:|---:|---:|---:|
| **Stephenson COVID-19 vs Healthy** | CD8$^+$ T cells (4 subtypes) | Cytotoxic | $+0.2155$ | $+0.0199$ | **$+0.1956$** | **90.8%** *(caution: overlap)* |
| **Stephenson COVID-19 vs Healthy** | NK cells (5 subtypes) | Cytotoxic | $+0.1991$ | **$+0.1905$** | $+0.0087$ | **4.4%** (95.6% intrinsic; *clean*) |
| **Stephenson COVID-19 vs Healthy** | Myeloid (9 nodes, residual category) | Myeloid alarmin | $+0.6798$ | **$+0.4469$** | $+0.2329$ | 34.3% (65.7% intrinsic; *artifact risk*) |
| **Perez SLE vs Healthy** (all 274 / 267 subtyped) | CD8$^+$ T cells (5 subtypes) | Cytotoxic $GZMH^+$ | $+0.0667$ / $+0.0656$ | $+0.0161$ / $+0.0139$ | **$+0.0506$ / $+0.0518$** | **75.9% / 78.9%** |
| **Perez SLE vs Healthy** (all 274 / 267 subtyped) | NK cells (3 subtypes) | Cytotoxic $GZMH^+$ | $+0.0885$ / $+0.0896$ | **$+0.0868$ / $+0.0886$** | $+0.0017$ / $+0.0010$ | **1.9% / 1.1%** (98.1%–98.9% intrinsic) |
| **OneK1K Aging** (per decade) | CD8$^+$ T cells (4 subtypes) | Naive T | $-0.0226$ | $-0.0034$ | **$-0.0191$** | **84.8%** |
| **OneK1K Aging** (per decade) | CD8$^+$ / CD4$^+$ T cells | Cytotoxic / senescent | $+0.0904$ / $+0.0079$ | $+0.0191$ / $+0.0017$ | **$+0.0714$ / $+0.0062$** | **78.9% / 78.7%** |
| **OneK1K Aging** (per decade) | NK cells (3 subtypes) | Cytotoxic / senescent | $+0.0143$ | **$+0.0100$** | $+0.0043$ | **30.1%** (69.9% intrinsic) |
| **Indonesia Highland vs Lowland** | CD8$^+$ T cells (2 subtypes) | Cytotoxic | $+0.3163$ | $+0.1443$ | **$+0.1720$** | **54.4%** (56.4% malaria-neg.) |
| **HLCA Core Proximal $\to$ Distal** | Epithelial (5-tier lung) | Alveolar surfactant | $+0.9202$ | $-0.0433$ | **$+0.9635$** | **95.7%** *(clean)* |
| **HLCA Core Proximal $\to$ Distal** | Club / Goblet (5-tier lung) | Epithelial secretory | $+3.0889$ / $+1.8575$ | $+0.4032$ / $+0.4790$ | **$+2.6857$ / $+1.3785$** | **86.9% / 74.2%** *(clean)* |
| **HLCA Core Proximal $\to$ Distal** | Fibroblast / EC venous | ECM / Vascular | $-0.5391$ / $+0.5179$ | **$-0.5394$ / $+0.5145$** | $+0.0003$ / $+0.0034$ | **0.06% / 0.65%** (99.4%–99.9% intrinsic; *clean*) |
