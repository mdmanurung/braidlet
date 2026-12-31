# Multi-atlas PBMC case study (2.99M cells)

This walkthrough shows how `braidlet 0.9.0` scales to three million-scale public CZ CELLxGENE
Discover PBMC atlases (**Indonesia PBMC** {cite:p}`Fachrul2026`, **Perez SLE**
{cite:p}`Perez2022`, and **OneK1K** {cite:p}`Yazar2022`; `2,930,727` filtered PBMCs across
`1,441` donors) alongside Stephenson COVID-19 (`2,987,873` cells and `1,554` independent donors
total). Full synthesis tables live in {doc}`/user_guide/background/multi_atlas_synthesis`.

## Reproducing the three atlas pipelines

Each atlas is analysed directly from its CELLxGENE `.h5ad` file in `backed="r"` mode using the
reproducible scripts in `scripts/`:

```bash
# 1. Indonesia PBMC (432,659 cells, 199 donors, 27 batches, 12 fine / 6 coarse subtypes)
python scripts/10_run-indonesia.py

# 2. Perez SLE (1,251,319 cells, 261 donors, 22 fine / 10 coarse subtypes)
python scripts/12_run-perez-sle.py

# 3. OneK1K (1,246,749 cells, 981 donors, 75 pools, 28 fine / 6 coarse subtypes)
python scripts/11_run-onek1k.py

# 4. Render publication multi-atlas figures (Fig M1 - Fig M4)
python scripts/03_render-multi-atlas-figures.py
```

## Key takeaways across all four cohorts

1. **EB retention rescue is essential on fine PBMC ontologies**: Complete-case filtering drops
   `91.7%` of donors (`129/1,554` retained) across 12–42 subtypes, whereas
   `rare_identity_strategy="shrink"` retains **100%** (`1,554/1,554`) and evaluates 100% of
   EB batch-sensitivity rows (`56/56`).
2. **Annotation granularity governs apparent intrinsic aging and SLE cytotoxicity**:
   Refining from coarse to fine ontologies shifts composition share by `+49.4 pp` for OneK1K
   `Cytotoxic_Senescent` (`38.4% → 87.8%`), `+54.0 pp` for OneK1K out-of-fold `P1` (`44.1% →
   98.1%`, activity becoming null `FDR=0.745`), and `+70.4 pp` for Perez SLE `CytoT_GZMH` on
   the exact matched `ct_cov267` cohort (`2.4% → 72.8%`).
3. **Simpson's cancellation recurs across independent diseases and populations**:
   Bulk `total` is non-significant while `direct_ref` or `indirect_ref` is strongly significant
   in Indonesia Highland `Myeloid_Alarmin` (`total FDR=0.437` vs `direct_ref=+0.0234, FDR=0.008`),
   Perez SLE Flare `Myeloid_Alarmin` (`total FDR=0.679` vs `direct_ref=+0.1060, FDR=0.004`),
   Perez Asian vs European SLE `ISG_IFN` (`total FDR=0.072` vs `direct_ref=+0.0589, FDR=0.024`),
   and OneK1K `P3` (HLA-II) sex and aging contrasts.
4. **Compositional edges dominate bulk donor co-variation (`48%–87%`)**:
   In OneK1K, `86.6%` (`181/209`) of strong bulk edges are compositional `r_C`, and quadratic
   depth adjustment + in-fold jackknife refits eliminate all `17` spurious pre-refactor aging
   rewiring hits (`0` hits at `FDR < 0.05`). In Perez SLE, `27/28` (`96.4%`) of all
   `diff_r_Delta (FDR < 0.05)` edges reflect SLE-specific `ISG ↔ T4_naive` abundance–activity
   coupling (`IFI44L–LEF1` `diff_r_Delta=-0.412, FDR=0.013`).
5. **Automated QC catches technical stress and cross-fit instability**:
   Immediate-early stress (`FOS/DUSP1/JUNB`) is auto-flagged in Stephenson (`P5`), Perez (`P3`),
   and OneK1K (`P2`), while fold-screened `reproducibility()` and `crossfit_min_cosine` catch
   unstable factors (`OneK1K P4` `0.207/0.030`; `Perez P4` `0.901/0.783 < 0.8`).
