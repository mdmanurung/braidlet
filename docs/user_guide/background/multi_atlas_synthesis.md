# Multi-Atlas Cohort Synthesis (2.99 Million PBMCs & Mouse Spleen)

Standard single-cell cohort analyses test **differential expression (DE)** within individual
cell types and **differential abundance (DA)** of cell-type proportions separately. As
highlighted by the **DE–DA duality** in Bioconductor's *Orchestrating Single-Cell Analysis*
(OSCA, {cite:p}`Amezquita2020`), DE and DA are two representations of the same per-cell
expression matrix: refining annotations converts apparent within-lineage DE into
between-subtype DA, and strong transcriptional state transitions crossing a clustering
boundary manifest as DA. `braidlet` turns this qualitative duality into an exact quantitative
framework—conserving total inter-donor expression variance across coarse and fine annotations,
separating unambiguous cross-lineage compositional shifts from within-lineage fine-subtype
shifts, measuring donor-level abundance–expression coupling, and auditing whether fine-subtype
shifts lie on discrete versus overlapping cell boundaries without perturbing hard-label
estimates.

Using unified `braidlet` v1.0.0 (`seed = 0`, single-pass disk-backed streaming directly from
`backed="r"` HDF5 files), we analyzed **four public human peripheral blood mononuclear cell
(PBMC) atlases** totaling **2,987,873 filtered cells across 1,554 independent donors**
({cite:p}`Stephenson2021,Yazar2022,Perez2022,Fachrul2026`), alongside **Tabula Muris Senis
mouse spleen** ({cite:p}`TabulaMurisSenis2020`).

## 1. Cohort Scale, Memory Efficiency & Full Cell Retention

| Cohort | Filtered Cells | Donors (Samples) | Annotation Tiers (Coarse $\to$ Fine) | Curated Stream Time (RAM) | Full-Suite Peak RAM (vs v0.9.0) | Fine Subtypes Retained (Cells Excluded) | Max Tier Variance Difference / Lineage Closure Error |
|---|---:|---:|---|---:|---:|---:|---:|
| **Stephenson COVID-19** ({cite:p}`Stephenson2021`) | 57,146 (`52,370` baseline) | 113 (+10 paired) | `6` $\to$ `42` (`3` sites) | `8.4 s` (`0.51 GiB`) | **`0.86 GiB`** (`3.8 GiB`) | **31–32 nodes** with residual myeloid pool (`0.0%`) | `2.78e-17` / `3.89e-16` |
| **OneK1K Aging** ({cite:p}`Yazar2022`) | 1,246,749 | 981 (981) | `6` $\to$ `28` (`75` pools) | `271.4 s` (`2.72 GiB`) | **`8.93 GiB`** (`54.1 GiB`; **`6.1×`** less) | **28 / 28** (`0.0%`) | `1.39e-17` / `0.0` |
| **Perez SLE** ({cite:p}`Perez2022`) | 1,251,319 | 261 (274; 11 longitudinal) | `10` $\to$ `22` (`4` cohorts) | `273.9 s` (`1.52 GiB`) | **`4.07 GiB`** (`31.2 GiB`; **`7.6×`** less) | **22 / 22** (`0.0%`) | `3.47e-18` / `1.11e-16` |
| **Indonesia PBMC** ({cite:p}`Fachrul2026`) | 432,659 | 199 (206; 7 paired) | `6` $\to$ `12` (`27` batches) | `189.8 s` (`1.99 GiB`) | **`3.46 GiB`** (`50.0 GiB`; **`14.4×`** less) | **12 / 12** (`0.0%`) | `2.73e-17` / `3.33e-16` |
| **Tabula Muris Senis Spleen** ({cite:p}`TabulaMurisSenis2020`) | Mouse spleen | 13 mice | `2` tiers | — | **`0.86 GiB`** (shared) | **All leaves** (`0.0%`) | `0.0` / `0.0` |

Single-pass streaming cuts curated-analysis peak memory by **`19.8×–25.2×`** across the three
large human PBMC atlases (`1.52–2.72 GiB` versus `31.2–54.1 GiB` in v0.9.0; **`6.1×–14.4×`**
full-suite peak RAM reduction). Whereas complete-case filtering discards `91.7%` of donors on
fine annotations and v0.9.0's flat regressions dropped `9/42` sparse subtypes (`0.75%` of
cells) on Stephenson COVID-19, pooling low-support subtypes into a residual lineage category
retains **100% of donors (`1,554/1,554`) and 100% of cells** across every contrast while
keeping total inter-donor expression variance identical across coarse and fine annotations
($\le 2.78 \times 10^{-17}$).

## 2. Dataset-by-Dataset Analysis: What `braidlet` Adds Beyond Standard DE & DA

### 2.1 COVID-19 PBMC cohort (Stephenson et al.; 52,370 baseline cells from 113 donors, plus 10 paired convalescent visits; 6 lineages and 42 subtypes)

- **Resolving disagreements between bulk and cell-type-specific DE:** In head-to-head
  comparisons against `PyDESeq2` (`5,522` common genes), genes significant only in bulk
  (`n = 14`, zero lineage DE hits) were predominantly compositional (median compositional
  share `50.6%`, including B-cell markers `EAF2` at `88.2%`, `COBLL1` at `86.5%`, `PLPP5` at
  `83.8%`, `P2RX5` at `77.5%`, `STAP1` at `77.5%`, and `BLNK` at `76.5%`), whereas genes
  concordant in bulk and lineage DE (`n = 20`) were almost purely cell-intrinsic (median
  compositional share `2.7%`, including interferon genes `IFI44L` at `0.15%`, `MX1` at `0.63%`,
  and `IFIT3` at `1.07%`). Among lineage DE genes missed in bulk (`n = 20`), `65.0%` had
  opposing compositional and expression signs, and `5/20` reached cell-intrinsic `FDR < 0.05`
  (`CD82`, `KLF9`, `SRGN`, `LGALS9`, and `NKG7`).
- **Quantifying fine-subtype compositional shifts versus within-subtype activation:** Standard
  coarse-lineage DE sees nearly identical cytotoxic increases in `CD8+` T cells (`+0.2155`)
  and natural killer (NK) cells (`+0.1991`). Hierarchical lineage decomposition across `6`
  lineages and `42` subtypes (retaining sparse myeloid subsets via a residual myeloid category
  with `0%` cell loss) showed that **`90.8%`** of the `CD8+` T-cell cytotoxic increase was
  accounted for by **fine-subtype compositional shifts** (reflecting either subtype turnover
  or state transition across naive-to-effector boundaries), whereas **`95.6%`** of the NK-cell
  cytotoxic increase remained **transcriptional upregulation within fixed NK subtypes**. For
  myeloid alarmin expression (`+0.6798`), `65.7%` was within-subtype transcriptional activation
  and `34.3%` was fine-subtype compositional shift.
- **Uncovering masked severity trends, longitudinal recovery, and donor coupling:** Across
  clinical severity (`Healthy = 0` to `Critical = 5`), donor-average cytotoxic scores appeared
  flat (`model total = -0.0033` per step, `FDR = 0.848`), masking a significant cell-intrinsic
  cytotoxic increase (`+0.0089` per step, `FDR = 0.020`) alongside a non-significant negative
  compositional slope (`-0.0121` per step, `FDR = 0.737`). In the `10` paired acute-to-convalescent
  patients (day 0 to day 28, repeated-measures mixed model with Webb-6 bootstrap), curated
  cytotoxic recovery was primarily compositional (`+0.239`, `FDR = 0.050`) while naive T-cell
  expression declined intrinsically (`-0.072`, `FDR = 0.030`); unsupervised programme `P1`
  separated steep intrinsic convalescent shutdown (`-3.498`, `FDR = 0.015`) from opposing
  compositional recovery (`+0.808`, `FDR = 0.009`), while `P3` rebounded concordantly on both
  axes (`total = +3.227`, `FDR = 0.012`). Within COVID-19 patients, donors with more responsive
  immune cells also expressed higher per-cell Type I interferon scores (`P4`: `IFITM1`, `IFI6`,
  `ISG15`, `IFI27`; split-half reproducibility `0.973`), with positive donor-level
  abundance–expression coupling accounting for **`16.9%`** of variance at `6` lineages
  ($p = 0.020$) and **`18.3%`** at `42` subtypes ($p = 0.040$), versus no significant coupling
  in healthy controls ($p = 0.960$ and $0.695$).
- **Auditing cell-type boundary uncertainty without biasing estimates:** Auditing `275`
  directed sibling edges on the nearest-neighbor graph flagged `11` overlapping boundaries and
  classified the `25` parent-by-signature decompositions as `10` `clean`, `5` `caution_bleed`,
  and `10` `artifact_risk`—confirming NK and unconventional T-cell results as `clean`, flagging
  `CD8+` T-cell cytotoxic fine-subtype shifts as `caution_bleed` (consistent with continuous
  boundary overlap under the DE–DA duality), and marking myeloid (`4/5` signatures) and
  B-lineage (`5/5`) boundaries as `artifact_risk` without perturbing point estimates.

### 2.2 Population aging PBMC cohort (OneK1K; 1.25 million cells from 981 donors across 75 sequencing pools; 6 lineages and 28 subtypes)

- **Quantifying sequencing-pool variance and annotation-resolution effects:** Random-effects
  batch adjustment across the `75` sequencing pools removed **`8.7%–71.2%`** of inter-donor
  variance across the six curated signatures (`B_Naive` `8.7%`, `Cytotoxic_Senescent` `16.9%`,
  `Naive_T` `19.1%`, `ISG_IFN` `19.4%`, `Plasmablast` `52.6%`, and `Myeloid_Inflammaging`
  `71.2%`). Keeping total inter-donor variance identical between `6` coarse and `28` fine
  labels (difference `1.39e-17`) quantified how fine subtyping shifts variance from apparent
  expression into cell-type composition (`Naive_T` compositional share increased from `40.8%`
  to `73.7%`, `Cytotoxic_Senescent` from `51.1%` to `80.7%`, and `Myeloid_Inflammaging` from
  `53.2%` to `73.6%`).
- **Separating compositional aging from cell-intrinsic aging and fine-subtype shifts:** Across
  continuous aging (`sex`-adjusted contrasts retaining `28/28` subtypes), interferon elevation
  (`+0.00346` per decade, `FDR = 0.003`) was **`89.4%`** compositional (`+0.00309`,
  `FDR = 0.0024`) with no significant cell-intrinsic trend (`+0.00037`, `FDR = 0.588`). Between
  males and females, donor-average interferon expression appeared null (`+0.00214`,
  `FDR = 0.262`), concealing a significant compositional shift (`+0.00590`, `FDR = 0.0030`).
  Hierarchical lineage decomposition of continuous aging (closure error `0.0`) showed that
  `CD8+` T-cell naive loss (`84.8%`) and `CD8+` / `CD4+` T-cell cytotoxic-senescent gains
  (`78.9%` and `78.7%`) were predominantly fine-subtype compositional shifts (turnover or
  naive-to-memory state transitions), whereas NK-cell cytotoxic-senescent aging was
  **`69.9%`** within-subtype transcriptional activation.
- **Auditing reference-mapping confidence across 1.25 million cells & filtering technical programmes:**
  Streaming Azimuth mapping confidence scores across all `1,246,749` cells flagged
  **`27/28` subtypes** for significant between-pool confidence drift (`cDC1` $R^2 = 0.759$,
  $p = 5.8 \times 10^{-17}$; `CD4 Naive` $R^2 = 0.702$, $p = 1.6 \times 10^{-195}$) and
  **`12/28` subtypes** for age-associated confidence shifts at `FDR < 0.05` (`9` declining, led
  by `CD4 Naive` `-0.0067` per decade, `FDR = 2.6e-31`, and `CD8 Naive` `-0.0141` per decade,
  `FDR = 1.5e-22`; `3` increasing: `CD4 CTL`, `Treg`, and `cDC1`; `0/28` exceeding the `0.05`
  drop-flag threshold). Unsupervised discovery automatically flagged immediate-early stress
  `P2` (`DUSP1`, `FOS`, `CD69`; `40.7%` immediate-early mass) and depth-correlated `P4–P6`
  ($|r| = 0.50–0.63$) as technical factors while passing reproducible cytotoxic `P1`
  (`reproducibility = 0.998`) and `P3` (`0.994`).

### 2.3 Systemic lupus erythematosus PBMC cohort (Perez et al.; 1.25 million cells from 261 donors / 274 samples across 4 cohorts; 10 lineages and 22 subtypes)

- **Resolving opposing plasmablast shifts and isolating ancestry effects:** Comparing SLE
  patients against healthy controls (`22/22` subtypes retained), donor-average plasmablast
  scores were non-significant (`model total = +0.00207`, `FDR = 0.103`), concealing significant
  cell-intrinsic upregulation (`+0.00353`, `FDR = 0.006`) offset by significant compositional
  reduction (`-0.00146`, `FDR = 0.0072`). Within SLE patients, higher interferon expression in
  Asian versus European-ancestry donors was purely cell-intrinsic (`+0.0585`, `FDR = 0.012`;
  compositional contribution `-0.0009`, `FDR = 0.988`). By contrast, flare versus managed SLE
  across all `165` SLE samples with `22/22` subtypes retained showed no statistically
  significant differences across all six curated signatures (`Myeloid_Alarmin` expression
  `+0.063`, `FDR = 0.872`; composition `-0.334`, `FDR = 0.910`).
- **Contrasting `CD8+` T-cell fine-subtype shifts against NK-cell within-subtype activation:**
  Replicating the COVID-19 pattern, the SLE-associated `CytoT_GZMH` increase inside `CD8+` T
  cells was **`75.9%–78.9%`** accounted for by fine-subtype compositional shifts, whereas
  inside NK cells it was **`98.1%–98.9%`** within-subtype transcriptional activation.
- **Detecting lupus-specific donor abundance–expression coupling:** An unsupervised Type I
  interferon programme (`P1`: `IFITM3`, `IFI6`, `ISG15`, `IFI44L`; reproducibility `0.989`)
  showed significant positive abundance–expression coupling in SLE patients (**`17.3%`** of
  variance coarse, $p = 0.010$; **`18.9%`** fine, $p = 0.005$; longitudinal donor correlation
  `0.389`), whereas healthy controls showed no significant coupling (`+8.4%`, $p = 0.405$
  coarse; `+5.2%`, $p = 0.730$ fine). Depth-correlated `P4` ($r = 0.504$) was automatically
  flagged as technical.

### 2.4 Indonesian PBMC diversity cohort (Fachrul et al.; 432,659 cells from 199 donors / 206 samples across 27 batches; 6 lineages and 12 subtypes)

- **Uncovering two opposing shifts masked in donor averages:** Retaining all `12/12` cell types
  across all four contrasts, comparing Papuan versus Balinese donors exposed an exact opposing
  cancellation in plasmablasts (`model total = +0.00005`, `FDR = 0.966` null versus
  compositional increase `+0.00808`, `FDR = 0.004`, and intrinsic expression decrease
  `-0.00803`, `FDR = 0.004`). Comparing Papuan highland versus lowland communities (`n = 87`),
  donor-average myeloid alarmin expression was non-significant (`+0.0104`, `FDR = 0.655`),
  masking a significant cell-intrinsic highland elevation (`+0.0236`, `FDR = 0.008`) that
  replicated after excluding malaria-positive donors (`+0.0230`, `FDR = 0.008`).
- **Quantifying batch inflation, fine-subtype shifts, and donor coupling:** Random-effects batch
  adjustment across the `27` technical batches reduced median inter-donor variance by `29.2%`
  (median adjusted-to-unadjusted variance ratio `0.708`). Hierarchical lineage decomposition
  split the highland `CD8+` T-cell cytotoxic increase (`+0.3163`) into **`54.4%`** fine-subtype
  compositional shift (`56.4%` excluding malaria) and `45.6%` within-subtype activation, and
  within-community variance partitioning identified positive abundance–expression coupling in
  Papuan highland donors (`ISG_IFN` `+17.7%`, $p = 0.010$; `Cytotoxic` `+26.0%`, $p = 0.045$).

### 2.5 Mouse spleen aging atlas (Tabula Muris Senis; 13 mice; 2 annotation tiers)

- **Small-cohort retention and cross-species generalization:** Streamed directly from disk with
  automatic mouse technical-gene filtering (`species = "auto"`), `braidlet` completed its
  unsupervised (`3`-programme) variance and age-contrast suite in `41.15 s`, retained all
  `13/13` mice with zero variance discrepancy across annotation levels (`0.0`) and `0%`
  excluded cells, and showed that inter-mouse variance in all three programmes was almost
  entirely cell-intrinsic (`<= 0.03%` compositional share), with non-significant age-group
  contrasts at this sample size (`FDR >= 0.31`).

## 3. Cross-Cohort Summary of Hierarchical Lineage Decomposition

Across all four human PBMC cohorts (maximum additive closure residual $\le 3.89 \times 10^{-16}$),
hierarchical lineage decomposition consistently contrasted `CD8+` T-cell fine-subtype
compositional shifts (reflecting either population turnover or state transitions across
expression-defined subtype boundaries under the DE–DA duality) against NK-cell within-subtype
transcriptional activation:

| Cohort & Contrast | Broad Lineage | Gene Signature | Broad Lineage Shift | Within-Subtype Expression Change | Fine-Subtype Compositional Shift | Fine-Subtype Share |
|---|---|---|---:|---:|---:|---:|
| **Stephenson COVID-19 vs Healthy** | `CD8+` T cells (`4` subtypes) | `Cytotoxic` | `+0.2155` | `+0.0199` | **`+0.1956`** | **`90.8%`** |
| **Stephenson COVID-19 vs Healthy** | NK cells (`5` subtypes) | `Cytotoxic` | `+0.1991` | **`+0.1905`** | `+0.0087` | **`4.4%`** (`95.6%` intrinsic) |
| **Stephenson COVID-19 vs Healthy** | Myeloid (`9` nodes, residual pool) | `Myeloid_Alarmin` | `+0.6798` | **`+0.4469`** | `+0.2329` | `34.3%` (`65.7%` intrinsic) |
| **Perez SLE vs Healthy (`all274` / `ctcov267`)** | `CD8+` T cells (`5` subtypes) | `CytoT_GZMH` | `+0.0667` / `+0.0656` | `+0.0161` / `+0.0139` | **`+0.0506` / `+0.0518`** | **`75.9%` / `78.9%`** |
| **Perez SLE vs Healthy (`all274` / `ctcov267`)** | NK cells (`3` subtypes) | `CytoT_GZMH` | `+0.0885` / `+0.0896` | **`+0.0868` / `+0.0886`** | `+0.0017` / `+0.0010` | **`1.9%` / `1.1%`** (`98.1–98.9%` intrinsic) |
| **OneK1K Aging (per decade)** | `CD8+` T cells (`4` subtypes) | `Naive_T` | `-0.0226` | `-0.0034` | **`-0.0191`** | **`84.8%`** |
| **OneK1K Aging (per decade)** | `CD8+` / `CD4+` T cells | `Cytotoxic_Senescent` | `+0.0904` / `+0.0079` | `+0.0191` / `+0.0017` | **`+0.0714` / `+0.0062`** | **`78.9%` / `78.7%`** |
| **OneK1K Aging (per decade)** | NK cells (`3` subtypes) | `Cytotoxic_Senescent` | `+0.0143` | **`+0.0100`** | `+0.0043` | **`30.1%`** (`69.9%` intrinsic) |
| **Indonesia Highland vs Lowland** | `CD8+` T cells (`2` subtypes) | `Cytotoxic` | `+0.3163` | `+0.1443` | **`+0.1720`** | **`54.4%`** (`56.4%` malaria-neg) |
