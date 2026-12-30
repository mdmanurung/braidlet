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
    batch_key="batch",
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

## Real-Data Validation (`Stephenson 2021` & `TMS Spleen`)

Validated end-to-end (`braidlet 0.9.0`, single-core) on the multi-centre human COVID-19 PBMC scRNA-seq cohort from Stephenson et al. (2021) (**57,146 cells × 16,299 genes**, **113 independent donors**: 90 Covid, 23 Healthy, adjusted for `Site` and `sex`, plus **10 paired longitudinal `D0`/`D28` patients**) and the `backed="r"` Tabula Muris Senis Mouse Spleen cohort (**3,619 cells**, **13 mice**, default `size_factors="scran"`):

- **Coarse 6 PBMC lineages (`106/113` donors retained, `204.7s`)**: Auto-rank (`8`) recovered **P1 (Type I IFN / ISG, split-half cosine `0.969`)**, **P2 (Myeloid alarmin, `0.921`)**, and **P4 (Cytotoxic effector, `0.922`)**, while auto-flagging immediate-early stress **P5** as technical. In Covid ($n=85$), **P4** shows significant positive pairing amplification (`delta_share=32.2%`, site-blocked `delta_perm_p=0.005`); VanderWeele `Healthy − Covid` contrasts are overwhelmingly direct transcriptional effects (**P1** `pnde=-4.13`, **P2** `pnde=-2.00`, **P4** `pnde=-1.49`, all `total_fdr <= 0.04`).
- **Paired longitudinal human LMM (`D0` Acute → `D28` Convalescent, `10` paired patients, `20` samples, `29.1s`)**: Exact Satterthwaite `dof` (`9.00–9.15`) + Webb-6 wild-cluster bootstrap resolves direct IFN transcriptional shutdown (**P1** `pnde=-2.04, p=0.010`, partially offset by myeloid recovery `pie=+0.52, p=0.030`) and NK/CD8 compositional cytotoxic rebound (**P3** `pie=+1.46, p=0.012`, `pnde=+0.37, p=0.046`, missed by univariate paired DA `0/6` hits at `FDR < 0.05`), while paired longitudinal GRN (`1.01s`) isolates acute-to-convalescent IFN regulatory decoupling (`ISG15–IFIT3` `diff_r_A=-0.89, p=0.0067`; `ISG15–MX1` `diff_r_A=-0.77, p=0.011`).
- **Continuous clinical severity (`0 = Healthy → 5 = Critical`, `113` donors, `0.53s`)**: Exact quotient-rule slope splitting detects pure activity escalation in `Myeloid_Alarmin` (`activity_fdr=0.002`), joint expansion + activation in `Plasmablast` (`composition_fdr=0.040`, `activity_fdr=0.002`), and a **Simpson's cancellation** in `Cytotoxic` (bulk `total_fdr=0.751`, masked by opposing activity `+0.0186/step`, `activity_fdr=0.005` vs lymphopenia `-0.0130/step`).
- **Unsupervised 42-subtype EB posterior shrinkage (`113/113` donors retained, `0` negative components, `254.0s`)**: Complete-case `drop_donors` retains `0/113` donors on sparse `author_cell_type` subtypes; `rare_identity_strategy="shrink"` retains **100% of donors** end-to-end with zero cross-stratum leakage and auto-discovers the ISG programme (**P2** `pnde=-3.96`, `pie=-0.44`).
- **Full-matrix GRN jackknife FDR & identity attribution (`45` genes, `1,980` stratum-pairs, `6.14s`)**: Identifies `367` `r_A` and `296` `r_Delta` edges (`FDR < 0.05`) in Covid plus `6` `diff_r_A` rewired edges (`Covid` vs `Healthy`, `FDR < 0.05`), separating compositional Simpson's paradox (`CD3D–CD3E` `r_C=0.906`) from regulatory GRNs (`FOS–JUNB` `r_A=0.953`, `r_A_fdr=8.7e-36`, `top_intra=CD4_T`, `top_inter=CD4_T <-> CD8_T`).

See [docs/REAL_DATA_VALIDATION.md](docs/REAL_DATA_VALIDATION.md) for the full validation report, tables, and figures.

## Documentation
- [docs/MODEL.md](docs/MODEL.md) — step-by-step pipeline overview
- [docs/THEORY.md](docs/THEORY.md) — mathematical definitions and bias corrections
- [docs/INTERPRETING.md](docs/INTERPRETING.md) — reading Δ, shares, CIs, and flags
- [docs/API.md](docs/API.md) — Python API and CLI reference
- [docs/REAL_DATA_VALIDATION.md](docs/REAL_DATA_VALIDATION.md) — Stephenson et al. (2021) COVID-19 PBMC & TMS validation report
- [docs/MULTI_ATLAS_VALIDATION.md](docs/MULTI_ATLAS_VALIDATION.md) — cross-cohort synthesis across Indonesia PBMC, Perez SLE, and OneK1K (`2.93M` cells, `1,441` donors)
- [CHANGELOG.md](CHANGELOG.md) — version history

## License

MIT License. See [LICENSE](LICENSE).
