# braidlet

**Donor-level gene programme discovery and composition / activity / pairing variance decomposition for single-cell RNA-seq.**

`braidlet` (v0.9.0) is a NumPy/SciPy/pandas/AnnData package for **donor-level variance decomposition**, **two-group and continuous Shapley + Kitagawa–Oaxaca 3-way contrasts** (marginal-null Rademacher/Webb wild-cluster bootstrap, closed-form Satterthwaite df, and exact `pairing_cov_shift` bulk closure), **Empirical-Bayes rare-subtype shrinkage**, **composition-deconfounded donor co-variation** (within-identity depth residualization, SNR/PSD-safe correlations, jackknife FDR, identity attribution, and edge-list input), and **DE/DA/Milo/`miloDE`/`LEMUR` bridging**. See [CHANGELOG.md](CHANGELOG.md).

## What It Answers

For each gene programme and donor stratum, `braidlet` splits between-donor variance of mean cell scores into four exact, noise-corrected terms:

$$V_{\text{obs}} = \text{composition} + \text{activity} + \text{interaction} + \Delta$$

- **composition**: spread from donor cell-type mixtures alone, at the mean activity profile.
- **activity**: spread from within-identity expression alone, at the mean mixture.
- **interaction**: extra spread from mixture × activity combinations under independent pairing.
- **Δ (pairing gap)**: difference between observed donor pairing and all $D^2$ independent mixture × profile pairings.

For two-group, continuous-exposure (e.g. age, severity, longitudinal visit day), or repeated-measures comparisons, it computes a leak-free precision-weighted, covariate-adjusted, **zero-fill-free** Shapley & Kitagawa–Oaxaca 3-way split (`composition`, `activity`, `direct_ref`, `indirect_ref`, `interaction_shift`, `interaction_share`, plus `bulk_shift = total + pairing_cov_shift`) with leave-one-subject-out jackknife SEs and single-GEMM marginal-null wild-cluster bootstrap $p$-values/FDR. For gene pairs and pathways, `bl.coexpression()` extends the exact same polarized identity to **composition-deconfounded donor co-variation**:

$$\operatorname{Cov}_{\text{obs}}(Y_g, Y_h) = C_{gh} + \underbrace{A^{\text{intra}}_{gh} + A^{\text{inter}}_{gh}}_{A_{gh}} + I_{gh} + \Delta_{gh}$$

separating compositional Simpson's paradox ($C_{gh}$) from within-lineage co-variation ($A^{\text{intra}}_{gh}$), cross-lineage donor co-variation ($A^{\text{inter}}_{gh}$), and abundance–activity coupling ($\Delta_{gh}$).

## Installation

Requires Python ≥ 3.10. `matplotlib` is an optional `[plot]` extra.

```bash
pip install -e ".[plot]"   # include headless plotting suite
pip install -e ".[dev]"    # development & testing
```

## Quickstart

### CLI
```bash
# Run the built-in longitudinal or two-group demo with baselines and figures
braidlet demo --scenario longitudinal --out results_long --baselines --plots
braidlet demo --scenario two_group --out results_demo --baselines --plots

# Analyse a real AnnData file (use --rare-identity-strategy shrink for sparse fine subtypes)
braidlet analyse counts.h5ad \
  --donor donor_id \
  --stratum condition \
  --identity-key cell_type \
  --batch-key batch \
  --covariates batch sex age \
  --rare-identity-strategy shrink \
  --species auto \
  --baselines \
  --plots \
  --out results_run

# Decompose a decoupler CollecTRI or LIANA edge-list CSV/TSV directly from CLI
braidlet coexpression counts.h5ad \
  --donor donor_id \
  --identity-key cell_type \
  --stratum condition \
  --batch-key batch \
  --pairs-csv collectri_edges.csv \
  --plots \
  --out results_grn
```

### Python
```python
import braidlet as bl

adata = bl.simulate("two_group", n_donors=40, cells_per_donor=120, seed=0)
res = bl.analyse(
    adata,
    donor_key="donor",
    stratum_key="stratum",
    identity_key="identity",
    batch_key="batch",
    covariate_keys=["batch"],
    rare_identity_strategy="drop_donors",  # or "collapse_other" | "shrink" (within-stratum EB)
    baselines=True,
)
co = bl.coexpression(
    adata,
    list(adata.var_names[:20]),
    donor_key="donor",
    identity_key="identity",
    stratum_key="stratum",
    batch_key="batch",  # defaults to batch_mode="pool" when batch_key is set
)
res.write("results_run")
co.write("results_run/coexpression")
res.plot("results_run/figures", coexpression=co)
```

## Output Directory

| File | Contents |
|---|---|
| `components.csv` | Variance terms (`_raw` and corrected), shares, $t_{U-1}$ 95% jackknife CIs for all components/shares, and exact batch-blocked permutation $p$-values (`delta_perm_p`, `delta_vs_perm`). |
| `coverage.csv`, `retention.csv` | Donor eligibility, batch assignment, and cell-yield comparison between included and excluded donors. |
| `donors.csv`, `profiles.csv` | Per-donor observed/standardised programme scores and per-donor-identity cell counts, fractions, and mean scores. |
| `reference.csv`, `stratum_reference.csv` | Common and stratum-specific mean identity fractions. |
| `support.csv`, `batch_sensitivity.csv` | `min_cells` threshold sweep and unadjusted vs donor-weighted batch-stratified decomposition (`batch_key`). |
| `programme_checks.csv`, `genes.csv`, `gene_screen.csv`, `rank_choice.csv` | Split-half reproducibility, explained variance, species-aware technical gene QC, depth $|\rho|$, gene loadings, variance screen, and rank curve. |
| `programmes.npz` | Persisted `DonorProgrammes` weights, scaling, and discovery pseudo-cell reference (`DonorProgrammes.load()`). |
| `contrast/` | Precision-weighted zero-fill-free Shapley & Kitagawa–Oaxaca 3-way split (`contrast_split.csv`: `bulk_shift`, `pairing_cov_shift`, `total`, `composition`, `activity`, `direct_ref`, `indirect_ref`, `interaction_shift`, `interaction_share`), adjusted per-identity contributions (`contrast_adjusted.csv`), CLR abundance (`contrast_composition.csv`), per-identity shifts (`contrast_shift.csv`), and diagnostics (`contrast_diagnostics.json`). |
| `coexpression/` | Optional (`co.write(...)`) composition-deconfounded bilinear donor co-variation: pair table (`coexpression_pairs.csv`), summary (`coexpression_summary.csv`), between-stratum differential co-variation (`coexpression_differential.csv`), per-stratum correlation component matrices (`matrices/*.csv`), and `coexpression_diagnostics.json`. |
| `baselines/` | Optional (`--baselines`) pseudobulk DE (`de.csv`), CLR+Wilcoxon DA (`da.csv`), and integrated interpretation tables (`interpretation.csv`, `programme_de_overlap.csv`, `identity_de_coverage.csv`, `identity_da_bridge.csv`); external dreamlet/PyDESeq2/crumblr/Milo/`miloDE`/`LEMUR` tables attach via `res.bridge_with(...)`. |
| `figures/` | `braidlet.pl` headless PDF/PNG suite (up to 5 figures: `decomposition`, `pairing`, `contrast`, `coexpression`, `bridge`) + `source_data/*.csv`. |
| `diagnostics.json`, `run.json` | Settings, versions, `support_mode` (`complete_case` \| `eb_shrunk`), cross-fit correlations, warnings, CLI arguments, and optional `scored.h5ad` (`--save-h5ad`). |

## Real-Data Validation (`Stephenson 2021`, `TMS Spleen` & `4-Atlas PBMC Synthesis`)

Validated end-to-end (`braidlet 0.9.0`, single-core, `135.6s`) on Stephenson et al. (2021) COVID-19 PBMCs (**57,146 cells × 16,299 genes**, **113 independent donors**: 90 Covid, 23 Healthy, adjusted for `Site` and `sex`, plus **10 paired longitudinal `D0`/`D28` patients**), `backed="r"` Tabula Muris Senis Mouse Spleen (**3,619 cells**, **13 mice**), and three million-scale CELLxGENE PBMC atlases (**Indonesia PBMC**, **Perez SLE**, and **OneK1K** — **2,987,873 PBMCs across 1,554 independent donors** total):

- **Coarse 6 PBMC lineages (`106/113` donors retained)**: Auto-rank (`10`) recovered cross-fit reproduced **P1 (Type I IFN / ISG, `repro=0.976`)**, **P2 (`0.829`)**, and **P4 (Cytotoxic effector, `0.959`)**, while auto-flagging immediate-early stress **P5** (`38.6%` IEG) as technical. In Covid ($n=85$), **P4** shows positive pairing amplification (`delta_share=+29.5%`, site-blocked `delta_perm_p=0.002`); `Healthy − Covid` contrasts are dominated by within-lineage transcriptional shifts (**P1** `direct_ref=-4.155`, **P2** `direct_ref=-1.979`, **P4** `direct_ref=-1.427`).
- **Paired longitudinal human LMM (`D0` Acute → `D28` Convalescent, `10` paired patients, `13.7s`)**: Woodbury `(1|donor)` GLS + Webb-6 wild-cluster bootstrap resolves direct IFN transcriptional shutdown (**P1** `direct_ref=-2.071, FDR=0.024`) and combined intrinsic + compositional cytotoxic rebound (**P3** `total=+1.013, FDR=0.024`, missed by univariate paired CLR DA `0/6` hits at `FDR < 0.05`), while paired depth-adjusted co-variation isolates 3 within-lineage IFN decoupling pairs (`IRF7–OAS1`, `IFI6–MX1`, `MX1–OAS1`, all `FDR <= 0.026`).
- **Continuous & categorical severity (`0 = Healthy → 5 = Critical`, `113` donors)**: Exact product-rule slope splitting detects within-lineage escalation in `Myeloid_Alarmin` (`activity_fdr=0.002`), joint expansion + induction in `Plasmablast` (`composition_fdr=0.048`, `activity_fdr=0.002`), and **Simpson's cancellation** in `Cytotoxic` (bulk `total_fdr=0.751`, masked by opposing activity `+0.0186/step`, `activity_fdr=0.0053` vs lymphopenia `-0.0130/step`).
- **Sparse fine-subtype EB shrinkage (`12–42` subtypes across `4` atlases)**: Complete-case filtering discards `91.7%` of donors (`129/1,554` retained); `rare_identity_strategy="shrink"` retains **100% of donors (`1,554/1,554`)** with zero cross-stratum leakage and `100%` EB batch-sensitivity coverage.
- **Depth-adjusted co-variation (`45` immune genes)**: Separates lineage-marker Simpson's paradox (`CD3D–CD3E` `r_C=+0.889`, `MS4A1–CD79A` `r_C=+0.930`) from intrinsic donor co-variation (`IRF7–ISG15` `r_A=+0.950`, `FOS–JUNB` `r_A=+0.854`), while quadratic depth residualization and in-fold jackknife refits eliminate all `17` spurious aging rewiring hits in OneK1K (`0` hits at `FDR < 0.05`).

## Documentation

Full hosted documentation (with model schematics and CI-executed tutorials) is available at
**[https://mdmanurung.github.io/braidlet/](https://mdmanurung.github.io/braidlet/)**:

- [docs/index.md](docs/index.md) — Documentation portal
- [docs/installation.md](docs/installation.md) — Installation, optional extras, and backed HDF5 HPC setup
- [docs/tutorials/index.md](docs/tutorials/index.md) — Executed quick-start and core workflow notebooks
- [docs/user_guide/index.md](docs/user_guide/index.md) — Mathematical formulations, model schematics, math-to-code mappings, and interpretation guides
- [docs/api/index.md](docs/api/index.md) — User API, Developer (`bl.tl`) API, Plotting (`bl.pl`), and CLI reference
- [docs/faq.md](docs/faq.md) — Frequently asked questions
- [docs/user_guide/background/benchmarks_and_validation.md](docs/user_guide/background/benchmarks_and_validation.md) — NB calibration, Python competitor benchmarks, and 500k backed `scran` scaling
- [docs/user_guide/background/multi_atlas_synthesis.md](docs/user_guide/background/multi_atlas_synthesis.md) — 4-atlas PBMC synthesis (`2.99M` cells, `1,554` donors)
- [CHANGELOG.md](CHANGELOG.md) — Version history

Build the HTML documentation locally:

```bash
pip install -e ".[docs]"
sphinx-build -W --keep-going -b html docs docs/_build/html
```

## License

MIT License. See [LICENSE](LICENSE).
