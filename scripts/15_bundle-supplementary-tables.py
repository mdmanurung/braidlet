#!/usr/bin/env python3
"""Assemble clean, numbered Supplementary Tables (S00-S25) + MANIFEST.md for submission.

Cleans legacy all-NaN placeholder columns/rows (v09_* in S01 and S02), converts the
falsification-gates JSON (F1b, F2, F3_scale) into Table_S00_falsification_gates.csv,
and bundles every primary simulation, head-to-head (Python + R/Bioconductor), scaling,
and multi-atlas (PBMC, mouse spleen, and HLCA Core solid-tissue) table into one clean
directory with a reproducible MANIFEST.md index.

Run:
  .venv/bin/python scripts/15_bundle-supplementary-tables.py runs/v1_supplementary_tables
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd


def _write_s00(out_dir: Path) -> list[dict]:
    src = Path("runs/v1_validation/gates/falsification_gates_summary.json")
    if not src.exists():
        return []
    raw = json.loads(src.read_text())
    rows = []
    for gate in ("F1b", "F2", "F3_scale"):
        block = raw.get(gate, {})
        for k, v in block.items():
            rows.append(
                {
                    "gate": gate,
                    "metric": k,
                    "value": v,
                    "braidlet_version": raw.get("braidlet_version", "1.0.0"),
                    "infer_tree_status": raw.get("infer_tree_status", ""),
                }
            )
    df = pd.DataFrame(rows)
    dest = out_dir / "Table_S00_falsification_gates.csv"
    df.to_csv(dest, index=False)
    return [
        {
            "table": "S00",
            "file": dest.name,
            "source": str(src),
            "rows": len(df),
            "cols": df.shape[1],
            "description": (
                "Falsification gates F1b (cross-arm leakage), F2 (boundary-bleed "
                "separation), and F3_scale (1.25M-cell kNN audit scaling)"
            ),
        }
    ]


def _copy_csv(
    table_id: str,
    dest_name: str,
    src_path: str,
    description: str,
    out_dir: Path,
    *,
    drop_all_nan_cols: bool = False,
    drop_all_nan_data_rows: bool = False,
) -> list[dict]:
    src = Path(src_path)
    if not src.exists():
        return []
    dest = out_dir / dest_name
    if drop_all_nan_cols or drop_all_nan_data_rows:
        df = pd.read_csv(src)
        if drop_all_nan_cols:
            df = df.dropna(axis=1, how="all")
        if drop_all_nan_data_rows and df.shape[1] > 1:
            df = df.dropna(subset=list(df.columns[1:]), how="all")
        df.to_csv(dest, index=False)
        rows, cols = df.shape
    else:
        shutil.copy2(src, dest)
        df = pd.read_csv(dest)
        rows, cols = df.shape
    return [
        {
            "table": table_id,
            "file": dest.name,
            "source": str(src),
            "rows": rows,
            "cols": cols,
            "description": description,
        }
    ]


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/v1_supplementary_tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("Table_S*.csv"):
        old.unlink()

    entries: list[dict] = []
    entries.extend(_write_s00(out_dir))

    # S01-S08: Raw Gamma-Poisson NB simulation suite
    entries.extend(
        _copy_csv(
            "S01",
            "Table_S01_nb_s1_sparsity_closure.csv",
            "runs/v1_validation/nb_suite/s1_sparsity_closure.csv",
            (
                "NB simulation S1: sparsity closure, 95% jackknife CI coverage, "
                "attenuation-corrected coupling, and null FPR (empty legacy cols stripped)"
            ),
            out_dir,
            drop_all_nan_cols=True,
        )
    )
    entries.extend(
        _copy_csv(
            "S02",
            "Table_S02_nb_s2_sparse_contrasts.csv",
            "runs/v1_validation/nb_suite/s2_sparse_contrasts.csv",
            (
                "NB simulation S2: zero-leakage sparse contrasts and 100% cell retention "
                "vs multivariate pooling control (empty legacy row stripped)"
            ),
            out_dir,
            drop_all_nan_data_rows=True,
        )
    )
    entries.extend(
        _copy_csv(
            "S03",
            "Table_S03_nb_s3_cell_variance_exogeneity.csv",
            "runs/v1_validation/nb_suite/s3_level1_endogeneity.csv",
            "NB simulation S3: cell-level mean-variance confounding null FPR and power",
            out_dir,
        )
    )
    entries.extend(
        _copy_csv(
            "S04",
            "Table_S04_nb_s4_lineage_decomposition.csv",
            "runs/v1_validation/nb_suite/s4_telescoping.csv",
            "NB simulation S4: hierarchical lineage decomposition accuracy and closure",
            out_dir,
        )
    )
    entries.extend(
        _copy_csv(
            "S05",
            "Table_S05_nb_s5_sibling_composition.csv",
            "runs/v1_validation/nb_suite/s5_tln_vs_dm.csv",
            "NB simulation S5: tree logistic-normal vs Dirichlet-Multinomial and CLR",
            out_dir,
        )
    )
    entries.extend(
        _copy_csv(
            "S06",
            "Table_S06_nb_s6_multilevel_attribution.csv",
            "runs/v1_validation/nb_suite/s6_attribution_heywood.csv",
            "NB simulation S6: three-level variance attribution and small-D stability",
            out_dir,
        )
    )
    entries.extend(
        _copy_csv(
            "S07",
            "Table_S07_nb_s7_longitudinal_continuous.csv",
            "runs/v1_validation/nb_suite/s7_longitudinal_cont.csv",
            "NB simulation S7: longitudinal (Webb-6) and continuous contrast calibration",
            out_dir,
        )
    )
    entries.extend(
        _copy_csv(
            "S08",
            "Table_S08_nb_s8_annotation_audit.csv",
            "runs/v1_validation/nb_suite/s8_annotation_audit.csv",
            "NB simulation S8: non-destructive boundary audit vs soft/filtered bias",
            out_dir,
        )
    )

    # S09-S14: Real-count calibration, Python H2H, and disk-backed scran scaling
    entries.extend(
        _copy_csv(
            "S09",
            "Table_S09_r_null1_stephenson_permutations.csv",
            "runs/v1_validation/r1_null/r_null1_within_site_perms.csv",
            "Real-count calibration (R-Null-1): 100 within-Site Stephenson permutations",
            out_dir,
        )
    )
    entries.extend(
        _copy_csv(
            "S10",
            "Table_S10_h2h_python_factor_recovery.csv",
            "runs/v1_validation/h2h/h2h_factor_recovery.csv",
            "Head-to-head Track 1: braidlet v1.0.0 vs MOFA2 factor recovery",
            out_dir,
        )
    )
    entries.extend(
        _copy_csv(
            "S11",
            "Table_S11_h2h_python_cancellation.csv",
            "runs/v1_validation/h2h/h2h_cancellation_contrast.csv",
            "Head-to-head Track 2: Python Simpson's cancellation NB benchmark",
            out_dir,
        )
    )
    entries.extend(
        _copy_csv(
            "S12",
            "Table_S12_h2h_stephenson_discordance.csv",
            "runs/v1_validation/h2h/h2h_stephenson_discordance.csv",
            "Head-to-head Track 3: Stephenson bulk vs lineage PyDESeq2 discordance",
            out_dir,
        )
    )
    entries.extend(
        _copy_csv(
            "S13",
            "Table_S13_h2h_stephenson_lineage_bridge.csv",
            "runs/v1_validation/h2h/h2h_stephenson_lineage_bridge.csv",
            "Head-to-head Track 3: Stephenson Milo vs braidlet CLR and PyDESeq2 bridge",
            out_dir,
        )
    )
    entries.extend(
        _copy_csv(
            "S14",
            "Table_S14_onek1k_backed_scran_scaling.csv",
            "runs/v1_validation/backed_scran/backed_scran_scaling.csv",
            "Disk-backed scran vs library scaling on 500,000 and 1,246,749 OneK1K cells",
            out_dir,
        )
    )

    # S15-S24: Multi-atlas PBMC, mouse spleen, and R/Bioconductor H2H tables
    multi_specs = [
        (
            "S15a",
            "Table_S15a_stephenson_curated_variance.csv",
            "runs/v1_proof_figures/tables/fig1_curated_variance_tiers.csv",
            "Stephenson COVID-19 multi-tier (6->42) curated variance decomposition",
        ),
        (
            "S15b",
            "Table_S15b_stephenson_unsupervised_variance.csv",
            "runs/v1_proof_figures/tables/fig3_unsupervised_variance.csv",
            "Stephenson COVID-19 multi-tier (6->42) unsupervised variance decomposition",
        ),
        (
            "S16a",
            "Table_S16a_stephenson_covid_contrast.csv",
            "runs/v1_proof_figures/tables/fig1_covid_contrast.csv",
            "Stephenson COVID-19 binary contrast (Site + sex adjusted, 31 nodes)",
        ),
        (
            "S16b",
            "Table_S16b_stephenson_severity_slopes.csv",
            "runs/v1_proof_figures/tables/fig1_severity_slopes.csv",
            "Stephenson COVID-19 continuous severity 0-5 slopes (32 nodes)",
        ),
        (
            "S16c",
            "Table_S16c_stephenson_severity_categorical.csv",
            "runs/v1_proof_figures/tables/fig1_severity_categorical.csv",
            "Stephenson COVID-19 categorical severity vs Healthy contrasts",
        ),
        (
            "S16d",
            "Table_S16d_stephenson_covid_celltypes.csv",
            "runs/v1_proof_figures/tables/fig1_covid_celltypes.csv",
            "Stephenson COVID-19 42-subtype adaptive frontier cell-type results",
        ),
        (
            "S17a",
            "Table_S17a_stephenson_covid_lineage_decomp.csv",
            "runs/v1_proof_figures/tables/fig1_covid_telescoping.csv",
            "Stephenson COVID-19 6->42 hierarchical lineage decomposition (binary)",
        ),
        (
            "S17b",
            "Table_S17b_stephenson_severity_lineage_decomp.csv",
            "runs/v1_proof_figures/tables/fig1_severity_telescoping.csv",
            "Stephenson COVID-19 6->42 hierarchical lineage decomposition (severity)",
        ),
        (
            "S17c",
            "Table_S17c_stephenson_audit_qc.csv",
            "runs/v1_proof_figures/tables/fig4_telescoping_qc.csv",
            "Stephenson COVID-19 non-destructive kNN boundary audit QC flags",
        ),
        (
            "S17d",
            "Table_S17d_stephenson_audit_nodes.csv",
            "runs/v1_proof_figures/tables/fig4_audit_nodes.csv",
            "Stephenson COVID-19 kNN annotation audit node statistics",
        ),
        (
            "S17e",
            "Table_S17e_stephenson_audit_edges.csv",
            "runs/v1_proof_figures/tables/fig4_audit_edges.csv",
            "Stephenson COVID-19 kNN annotation audit directed sibling edges (275)",
        ),
        (
            "S18a",
            "Table_S18a_stephenson_paired_curated.csv",
            "runs/v1_proof_figures/tables/fig2_paired_curated.csv",
            "Stephenson paired Day 0->Day 28 curated longitudinal contrasts (U = 10)",
        ),
        (
            "S18b",
            "Table_S18b_stephenson_paired_unsupervised.csv",
            "runs/v1_proof_figures/tables/fig2_paired_unsupervised.csv",
            "Stephenson paired Day 0->Day 28 unsupervised longitudinal contrasts",
        ),
        (
            "S18c",
            "Table_S18c_stephenson_paired_lineage_decomp.csv",
            "runs/v1_proof_figures/tables/fig2_paired_telescoping.csv",
            "Stephenson paired Day 0->Day 28 hierarchical lineage decomposition",
        ),
        (
            "S18d",
            "Table_S18d_stephenson_paired_programme_checks.csv",
            "runs/v1_proof_figures/tables/fig2_paired_programme_checks.csv",
            "Stephenson paired unsupervised programme quality checks",
        ),
        (
            "S19a",
            "Table_S19a_stephenson_programme_checks.csv",
            "runs/v1_proof_figures/tables/fig3_programme_checks.csv",
            "Stephenson baseline unsupervised programme quality checks",
        ),
        (
            "S19b",
            "Table_S19b_stephenson_programme_top_genes.csv",
            "runs/v1_proof_figures/tables/fig3_programme_top_genes.csv",
            "Stephenson baseline unsupervised programme top 50 gene loadings",
        ),
        (
            "S19c",
            "Table_S19c_stephenson_donor_coords.csv",
            "runs/v1_proof_figures/tables/fig3_donor_coords.csv",
            "Stephenson 42-subtype donor composition and expression coordinates",
        ),
        (
            "S20a",
            "Table_S20a_tms_spleen_variance.csv",
            "runs/v1_proof_figures/tables/fig5_tms_variance.csv",
            "Tabula Muris Senis mouse spleen cross-species smoke check variance (n = 13)",
        ),
        (
            "S20b",
            "Table_S20b_tms_spleen_age_group.csv",
            "runs/v1_proof_figures/tables/fig5_tms_age_group.csv",
            "Tabula Muris Senis mouse spleen age-group contrasts",
        ),
        (
            "S20c",
            "Table_S20c_tms_spleen_age_months.csv",
            "runs/v1_proof_figures/tables/fig5_tms_age_months.csv",
            "Tabula Muris Senis mouse spleen continuous age contrasts",
        ),
        (
            "S20d",
            "Table_S20d_tms_spleen_programme_checks.csv",
            "runs/v1_proof_figures/tables/fig5_tms_programme_checks.csv",
            "Tabula Muris Senis mouse spleen unsupervised programme checks",
        ),
        # S21: OneK1K
        (
            "S21a",
            "Table_S21a_onek1k_curated_variance.csv",
            "runs/v1_onek1k_2022/curated_variance_tiers.csv",
            "OneK1K (1.25M cells, 981 donors, 75 pools): multi-tier REML variance",
        ),
        (
            "S21b",
            "Table_S21b_onek1k_aging_curated_contrast.csv",
            "runs/v1_onek1k_2022/aging_curated_split.csv",
            "OneK1K sex-adjusted continuous aging contrasts (28/28 subtypes)",
        ),
        (
            "S21c",
            "Table_S21c_onek1k_aging_curated_lineage_decomp.csv",
            "runs/v1_onek1k_2022/aging_curated_telescoping.csv",
            "OneK1K continuous aging 6->28 hierarchical lineage decomposition",
        ),
        (
            "S21d",
            "Table_S21d_onek1k_sex_curated_contrast.csv",
            "runs/v1_onek1k_2022/sex_curated_split.csv",
            "OneK1K age-adjusted sex contrasts (28/28 subtypes)",
        ),
        (
            "S21e",
            "Table_S21e_onek1k_audit_confidence_nodes.csv",
            "runs/v1_onek1k_2022/audit_confidence_nodes.csv",
            "OneK1K 1.25M-cell Azimuth mapping confidence audit (pool R2 and age drift)",
        ),
        (
            "S21f",
            "Table_S21f_onek1k_programme_checks.csv",
            "runs/v1_onek1k_2022/programme_checks.csv",
            "OneK1K unsupervised programme quality checks",
        ),
        (
            "S21g",
            "Table_S21g_onek1k_programme_top_genes.csv",
            "runs/v1_onek1k_2022/programme_top_genes.csv",
            "OneK1K unsupervised programme top 50 gene loadings",
        ),
        # S22: Perez SLE
        (
            "S22a",
            "Table_S22a_perez_sle_curated_variance.csv",
            "runs/v1_perez_sle_2022/curated_variance_tiers.csv",
            "Perez SLE (1.25M cells, 261 donors): multi-tier curated variance",
        ),
        (
            "S22b",
            "Table_S22b_perez_sle_unsupervised_variance.csv",
            "runs/v1_perez_sle_2022/unsupervised_variance_tiers.csv",
            "Perez SLE multi-tier unsupervised variance (Type I IFN P1 coupling)",
        ),
        (
            "S22c",
            "Table_S22c_perez_sle_curated_contrasts.csv",
            "runs/v1_perez_sle_2022/curated_contrasts.csv",
            "Perez SLE curated contrasts (with cohort_3 flare-separation diagnostic)",
        ),
        (
            "S22d",
            "Table_S22d_perez_sle_curated_lineage_decomp.csv",
            "runs/v1_perez_sle_2022/curated_telescoping.csv",
            "Perez SLE 10->22 hierarchical lineage decomposition",
        ),
        (
            "S22e",
            "Table_S22e_perez_sle_programme_checks.csv",
            "runs/v1_perez_sle_2022/programme_checks.csv",
            "Perez SLE unsupervised programme quality checks",
        ),
        (
            "S22f",
            "Table_S22f_perez_sle_programme_top_genes.csv",
            "runs/v1_perez_sle_2022/programme_top_genes.csv",
            "Perez SLE unsupervised programme top 50 gene loadings",
        ),
        # S23: Indonesia PBMC
        (
            "S23a",
            "Table_S23a_indonesia_curated_variance.csv",
            "runs/v1_indonesia_2026/curated_variance_tiers.csv",
            "Indonesia PBMC (433k cells, 199 donors, 27 batches): curated variance",
        ),
        (
            "S23b",
            "Table_S23b_indonesia_unsupervised_variance.csv",
            "runs/v1_indonesia_2026/unsupervised_variance_tiers.csv",
            "Indonesia PBMC multi-tier unsupervised variance decomposition",
        ),
        (
            "S23c",
            "Table_S23c_indonesia_curated_contrasts.csv",
            "runs/v1_indonesia_2026/curated_contrasts.csv",
            "Indonesia PBMC ecological and ancestry contrasts (12/12 subtypes)",
        ),
        (
            "S23d",
            "Table_S23d_indonesia_curated_lineage_decomp.csv",
            "runs/v1_indonesia_2026/curated_telescoping.csv",
            "Indonesia PBMC 6->12 hierarchical lineage decomposition",
        ),
        (
            "S23e",
            "Table_S23e_indonesia_programme_checks.csv",
            "runs/v1_indonesia_2026/programme_checks.csv",
            "Indonesia PBMC unsupervised programme quality checks",
        ),
        (
            "S23f",
            "Table_S23f_indonesia_programme_top_genes.csv",
            "runs/v1_indonesia_2026/programme_top_genes.csv",
            "Indonesia PBMC unsupervised programme top 50 gene loadings",
        ),
        # S24: R/Bioconductor head-to-head
        (
            "S24a",
            "Table_S24a_r_h2h_track2_cancellation.csv",
            "runs/v1_validation/r_h2h/track2_r_vs_braidlet.csv",
            "R/Bioconductor Track 2: dreamlet 1.8.0, crumblr 1.2.0, braidlet NB cancel",
        ),
        (
            "S24b",
            "Table_S24b_r_h2h_crumblr_6lin.csv",
            "runs/v1_validation/r_h2h/crumblr_6lin.csv",
            "R/Bioconductor: crumblr 1.2.0 vs braidlet on Stephenson 6 lineages",
        ),
        (
            "S24c",
            "Table_S24c_r_h2h_crumblr_42sub.csv",
            "runs/v1_validation/r_h2h/crumblr_42sub.csv",
            "R/Bioconductor: crumblr 1.2.0 vs braidlet flat & sibling CLR (42 subtypes)",
        ),
        (
            "S24d",
            "Table_S24d_r_h2h_dreamlet_6lin.csv",
            "runs/v1_validation/r_h2h/dreamlet_6lin.csv",
            "R/Bioconductor: dreamlet 1.8.0 6-lineage DE on Stephenson (28,338 tests)",
        ),
        (
            "S24e",
            "Table_S24e_r_h2h_lemur_nhoods.csv",
            "runs/v1_validation/r_h2h/lemur_nhoods.csv",
            "R/Bioconductor: LEMUR 1.11.1 3,000-HVG neighborhood DE on Stephenson",
        ),
    ]
    for tid, dname, spath, desc in multi_specs:
        entries.extend(_copy_csv(tid, dname, spath, desc, out_dir))

    # S25: HLCA Core solid-tissue validation (auto-discovered when runs/v1_solid_tissue/ exists)
    hlca_dir = Path("runs/v1_solid_tissue")
    if hlca_dir.exists():
        hlca_csvs = sorted(p for p in hlca_dir.glob("*.csv") if not p.name.startswith("_"))
        for idx, p in enumerate(hlca_csvs):
            suffix = chr(ord("a") + idx) if idx < 26 else str(idx + 1)
            label = p.stem.replace("_", " ")
            entries.extend(
                _copy_csv(
                    f"S25{suffix}",
                    f"Table_S25{suffix}_hlca_{p.name}",
                    str(p),
                    f"HLCA Core solid-tissue validation (584k cells, 5 tiers): {label}",
                    out_dir,
                )
            )

    # Write MANIFEST.md
    lines = [
        "# Supplementary Tables Manifest (`braidlet` v1.0.0)",
        "",
        f"Total bundled tables: **{len(entries)}**",
        "",
        "| Table | Bundled File | Rows | Cols | Description |",
        "|---|---|---:|---:|---|",
    ]
    for e in entries:
        row_line = (
            f"| **{e['table']}** | `{e['file']}` | {e['rows']:,} | {e['cols']} "
            f"| {e['description']} |"
        )
        lines.append(row_line)
    manifest_path = out_dir / "MANIFEST.md"
    manifest_path.write_text("\n".join(lines) + "\n")
    print(f"[DONE] Bundled {len(entries)} supplementary tables -> {out_dir} ({manifest_path})")


if __name__ == "__main__":
    main()
