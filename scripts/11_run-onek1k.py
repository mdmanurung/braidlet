#!/usr/bin/env python3
"""Atlas-scale braidlet v1.0.0 analysis of OneK1K (Yazar et al. 2022, Science).

Purpose:
  Stream 1,246,749 clean PBMCs (981 donors, 75 pools, 6 -> 28 hierarchy with self-parent NK:NK)
  directly from backed='r' HDF5 using braidlet v1.0.0 Tree-BHDM (zero full-matrix RAM load):
    1. Multi-tier tier-invariant variance with REML (1|pool_number) BLUP batch_mode='adjust'.
    2. Continuous immune aging (age per decade, sex + pool adjusted) & sex contrasts with
       adaptive frontier F + P::other (100% mass conservation) and exact bottom-up telescoping.
    3. Non-destructive chunked scalar-confidence annotation audit on predicted.celltype.l2.score.
    4. Unsupervised 6-programme discovery with automatic IEG technical QC.

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
      scripts/11_run-onek1k.py runs/v1_onek1k_2022
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

import braidlet as bl
from braidlet._core import BackedRowView

# Parameters -------------------------------------------------------------------
INPUT_H5AD = (
    Path("data/atlases/onek1k.h5ad")
    if Path("data/atlases/onek1k.h5ad").exists()
    else Path("/tmp/braidlet_datasets/onek1k.h5ad")
)
SEED = 0
N_PROG = 6
N_GENES = 2000
N_PERM_VAR = 99
N_PERM_CONTRAST = 499
CHUNK_SIZE = 16_384

EXCLUDE_SUBTYPES = frozenset({"Platelet", "Eryth", "Doublet"})

COARSE_MAP_6: dict[str, str] = {
    "CD4 Naive": "CD4_T",
    "CD4 TCM": "CD4_T",
    "CD4 TEM": "CD4_T",
    "CD4 CTL": "CD4_T",
    "CD4 Proliferating": "CD4_T",
    "Treg": "CD4_T",
    "CD8 Naive": "CD8_T",
    "CD8 TCM": "CD8_T",
    "CD8 TEM": "CD8_T",
    "CD8 Proliferating": "CD8_T",
    "NK": "NK",
    "NK_CD56bright": "NK",
    "NK Proliferating": "NK",
    "B naive": "B_lineage",
    "B intermediate": "B_lineage",
    "B memory": "B_lineage",
    "Plasmablast": "B_lineage",
    "CD14 Mono": "Myeloid",
    "CD16 Mono": "Myeloid",
    "cDC1": "Myeloid",
    "cDC2": "Myeloid",
    "pDC": "Myeloid",
    "ASDC": "Myeloid",
    "gdT": "Other_T_HSPC",
    "MAIT": "Other_T_HSPC",
    "dnT": "Other_T_HSPC",
    "ILC": "Other_T_HSPC",
    "HSPC": "Other_T_HSPC",
}

CURATED_AGING_SIGS: dict[str, list[str]] = {
    "Naive_T": ["CCR7", "SELL", "TCF7", "LEF1", "IL7R", "MAL"],
    "Cytotoxic_Senescent": ["NKG7", "GNLY", "GZMB", "GZMH", "PRF1", "CST7", "FGFBP2", "KLRD1"],
    "Myeloid_Inflammaging": ["S100A8", "S100A9", "LYZ", "VCAN", "CD14", "IL1B", "NFKBIA"],
    "ISG_IFN": ["ISG15", "IFI6", "IFIT1", "IFIT3", "IFI44L", "MX1", "OAS1", "IFITM1", "IFITM3"],
    "B_Naive": ["TCL1A", "IGHD", "FCER2", "MS4A1", "CD79A"],
    "Plasmablast": ["MZB1", "JCHAIN", "IGKC", "XBP1", "TXNDC5"],
}


class _BackedSubset:
    def __init__(self, x_view: BackedRowView, obs: pd.DataFrame, var: pd.DataFrame) -> None:
        self.X = x_view
        self.obs = obs
        self.var = var
        self.var_names = var.index
        self.layers: dict = {}
        self.obsm: dict = {}
        self.obsp: dict = {}
        self.raw = None
        self.n_obs = int(len(obs))
        self.n_vars = int(len(var))


def _peak_rss_gib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _disambiguate_var(var_df: pd.DataFrame, col: str = "feature_name") -> pd.DataFrame:
    var = var_df.copy()
    raw_sym = var[col].astype(str).to_numpy()
    vst = (
        var["vst.mean"].to_numpy(dtype=float)
        if "vst.mean" in var.columns
        else np.zeros(len(raw_sym), dtype=float)
    )
    counts = pd.Series(raw_sym).value_counts()
    new_sym = raw_sym.copy()
    for sym in sorted(counts[counts > 1].index.tolist()):
        idxs = np.flatnonzero(raw_sym == sym)
        order = idxs[np.argsort(-vst[idxs], kind="mergesort")]
        for sec in order[1:]:
            new_sym[int(sec)] = f"{sym}__{var.index[int(sec)]}"
    var[col] = new_sym
    return var


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/v1_onek1k_2022")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    raw_ad = ad.read_h5ad(INPUT_H5AD, backed="r")
    try:
        obs_raw = raw_ad.obs[
            [
                "donor_id",
                "sex",
                "age",
                "pool_number",
                "predicted.celltype.l2",
                "predicted.celltype.l2.score",
            ]
        ].copy()
        keep_mask = ~obs_raw["predicted.celltype.l2"].astype(str).isin(EXCLUDE_SUBTYPES).to_numpy()
        obs = obs_raw.loc[keep_mask].copy()
        for col in ("donor_id", "sex", "pool_number", "predicted.celltype.l2"):
            obs[col] = obs[col].astype(str)
        obs["coarse_lineage"] = obs["predicted.celltype.l2"].map(COARSE_MAP_6).astype(str)
        obs["age_decade"] = pd.to_numeric(obs["age"], errors="raise").astype(float) / 10.0

        var_clean = _disambiguate_var(raw_ad.var, "feature_name")
        sub_ad = _BackedSubset(BackedRowView(raw_ad.X, keep_mask), obs, var_clean)
        meta_cols = ("sex", "age_decade", "pool_number")

        # 1. Stream curated aging signatures + in-pass chunked confidence audit
        t_st = time.perf_counter()
        m_cur = bl.fit(
            sub_ad,
            donor_key="donor_id",
            identity_key=["coarse_lineage", "predicted.celltype.l2"],
            batch_key="pool_number",
            gene_sets=CURATED_AGING_SIGS,
            gene_symbol_col="feature_name",
            meta_cols=meta_cols,
            size_factors="library",
            chunk_size=CHUNK_SIZE,
            audit_conf_obs={"predicted.celltype.l2": "predicted.celltype.l2.score"},
            audit_exposure="age_decade",
            seed=SEED,
        )
        dt_cur = time.perf_counter() - t_st
        rss_cur = _peak_rss_gib()
        print(
            f"[OneK1K] Streamed curated {len(obs):,} cells in {dt_cur:.1f}s "
            f"(RSS={rss_cur:.2f} GiB) | {m_cur}",
            flush=True,
        )

        # 2. Stream unsupervised 6 programmes
        t_u = time.perf_counter()
        m_unsup = bl.fit(
            sub_ad,
            donor_key="donor_id",
            identity_key=["coarse_lineage", "predicted.celltype.l2"],
            batch_key="pool_number",
            programmes=N_PROG,
            n_genes_screen=N_GENES,
            gene_symbol_col="feature_name",
            meta_cols=meta_cols,
            size_factors="library",
            chunk_size=CHUNK_SIZE,
            seed=SEED,
        )
        dt_unsup = time.perf_counter() - t_u
        print(
            f"[OneK1K] Streamed unsupervised {N_PROG} programmes in {dt_unsup:.1f}s "
            f"(RSS={_peak_rss_gib():.2f} GiB)",
            flush=True,
        )
    finally:
        raw_ad.file.close()

    m_cur.save(out_dir / "curated_fit")
    m_unsup.save(out_dir / "unsupervised_fit")
    if m_cur.audit is not None:
        m_cur.audit.nodes.to_csv(out_dir / "audit_confidence_nodes.csv", index=False)

    # 3. Multi-tier variance with 75-pool REML (1|pool_number) BLUP adjustment
    t_v = time.perf_counter()
    v_cur = m_cur.variance(
        tier="all",
        batch_mode="adjust",
        n_permutations=N_PERM_VAR,
        max_exact_loo=0,
        n_delete_d_folds=0,
        seed=SEED,
    )
    v_cur.to_csv(out_dir / "curated_variance_tiers.csv", index=False)
    dt_var = time.perf_counter() - t_v
    print(f"[OneK1K] 75-pool REML variance done in {dt_var:.1f}s", flush=True)

    if m_unsup.programme_checks is not None:
        m_unsup.programme_checks.to_csv(out_dir / "programme_checks.csv", index=False)
    if m_unsup.genes is not None:
        m_unsup.genes.to_csv(out_dir / "programme_top_genes.csv", index=False)

    # 4. Continuous immune aging (per decade) + sex contrast + bottom-up telescoping
    con_age_cur = m_cur.contrast(
        "age_decade",
        covariates=("sex",),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED,
    )
    con_age_cur.donor_split.to_csv(out_dir / "aging_curated_split.csv", index=False)
    con_age_cur.celltypes.to_csv(out_dir / "aging_curated_celltypes.csv", index=False)
    tele_age_cur = m_cur.telescoping()
    tele_age_cur.to_csv(out_dir / "aging_curated_telescoping.csv", index=False)

    con_age_u = m_unsup.contrast(
        "age_decade",
        covariates=("sex",),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED + 1,
    )
    con_age_u.donor_split.to_csv(out_dir / "aging_unsupervised_split.csv", index=False)
    m_unsup.telescoping().to_csv(out_dir / "aging_unsupervised_telescoping.csv", index=False)

    con_sex = m_cur.contrast(
        "sex",
        ref="female",
        covariates=("age_decade",),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED + 2,
    )
    con_sex.donor_split.to_csv(out_dir / "sex_curated_split.csv", index=False)
    m_cur.telescoping().to_csv(out_dir / "sex_curated_telescoping.csv", index=False)

    tier_diff = float(
        max(
            abs(float(sub["observed"].iloc[0]) - float(sub["observed"].iloc[-1]))
            for _, sub in v_cur.groupby("feature")
        )
    )
    v_fine = v_cur[v_cur["tier"] == m_cur.tree.tier_names[-1]]
    summary = {
        "braidlet_version": str(bl.__version__),
        "atlas": "OneK1K_2022",
        "n_cells_filtered": int(m_cur.stats.diagnostics.get("n_cells", 0)),
        "n_donors": int(m_cur.n_donors),
        "n_leaves": int(m_cur.tree.n_leaves),
        "tiers": list(m_cur.tree.tier_names),
        "curated_stream_sec": round(dt_cur, 2),
        "unsupervised_stream_sec": round(dt_unsup, 2),
        "variance_75pool_sec": round(dt_var, 2),
        "total_sec": round(time.perf_counter() - t_all, 2),
        "peak_rss_gib": round(_peak_rss_gib(), 3),
        "rss_after_curated_stream_gib": round(rss_cur, 3),
        "max_tier_v_obs_diff": tier_diff,
        "max_excluded_fraction_mass": float(
            max(
                con_age_cur.donor_split["excluded_fraction_mass"].max(),
                con_sex.donor_split["excluded_fraction_mass"].max(),
            )
        ),
        "max_telescoping_residual": float(tele_age_cur["closure_residual"].abs().max()),
        "pool_adj_v_obs_ratio": {
            str(r.feature): round(float(r.observed / r.v_obs_unadjusted), 3)
            for r in v_fine.itertuples(index=False)
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[DONE] OneK1K v1.0.0 complete in {summary['total_sec']}s "
        f"(RSS={summary['peak_rss_gib']} GiB)"
    )


if __name__ == "__main__":
    main()
