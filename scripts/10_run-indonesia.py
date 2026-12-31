#!/usr/bin/env python3
"""Indonesian Ancestral & Environmental Immune Diversity PBMC analysis (braidlet v1.0.0).

Purpose:
  Stream Fachrul & Gallego Romero et al. (2026) directly from backed='r' HDF5 raw UMI counts
  (432,659 singlet non-platelet PBMCs, 199 donors / 206 donor_batch samples, 27 balanced
  8-plex batches, 6 -> 12 hierarchy including self-parent NK:NK) using braidlet v1.0.0
  Tree-BHDM (extract-and-detach, zero full-matrix RAM load):
    1. Multi-tier tier-invariant variance partitioning (batch_mode='adjust' across 27 batches)
       on curated signatures & unsupervised programmes with automatic IEG technical QC.
    2. Covariate-adjusted contrasts + exact bottom-up branch telescoping:
       - Balinese rural vs Balinese urban
       - Papuan highland vs Papuan lowland (all + malaria-negative sensitivity)
       - Papuan vs Balinese ancestry
    3. Offline detached bundles saved under <out_dir>/curated_fit and unsupervised_fit.

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
      scripts/10_run-indonesia.py runs/v1_indonesia_2026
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
    Path("data/atlases/indonesia_pbmc.h5ad")
    if Path("data/atlases/indonesia_pbmc.h5ad").exists()
    else Path("/tmp/braidlet_datasets/indonesia_pbmc.h5ad")
)
SEED = 0
N_PROG = 6
N_GENES = 2000
N_PERM_VAR = 199
N_PERM_CONTRAST = 499
CHUNK_SIZE = 16_384

COVARIATES_PRIMARY = ("sex", "age", "Duration_of_Sample_Processing_hours", "batch")

COARSE_MAP: dict[str, str] = {
    "CD4+ T": "CD4_T",
    "CD8+ T": "CD8_T",
    "Naïve CD8+ T": "CD8_T",
    "NK": "NK",
    "Memory B": "B_lineage",
    "Naïve B": "B_lineage",
    "Plasma": "B_lineage",
    "CD14+ Monocyte": "Myeloid",
    "CD16+ Monocyte": "Myeloid",
    "DC": "Myeloid",
    "pDC": "Myeloid",
    "Proliferating T/NK": "Prolif",
}

CURATED_SIGNATURES: dict[str, list[str]] = {
    "ISG_IFN": [
        "ISG15",
        "IFI6",
        "IFIT1",
        "IFIT3",
        "IFI44L",
        "MX1",
        "OAS1",
        "IFITM1",
        "IFITM3",
    ],
    "Myeloid_Alarmin": ["S100A8", "S100A9", "S100A12", "LYZ", "VCAN", "FCGR1A", "CD14"],
    "Cytotoxic": ["NKG7", "GNLY", "GZMB", "GZMH", "PRF1", "CST7", "CCL5"],
    "Plasmablast": ["MZB1", "JCHAIN", "IGKC", "XBP1", "TXNDC5", "IGHG1"],
    "Stress_IEG": [
        "FOS",
        "FOSB",
        "JUN",
        "JUNB",
        "DUSP1",
        "NFKBIA",
        "TNFAIP3",
        "NR4A2",
        "ZFP36",
        "HSPA1A",
    ],
    "Antigen_Presentation": [
        "HLA-DRA",
        "HLA-DRB1",
        "HLA-DPA1",
        "HLA-DPB1",
        "HLA-DQA1",
        "HLA-DQB1",
        "CD74",
        "CIITA",
        "HLA-E",
        "B2M",
    ],
}


class _BackedSubset:
    """Zero-copy backed AnnData facade over BackedRowView for single-pass streaming."""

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
    seen: dict[str, int] = {}
    out = []
    for idx_nm, sym in zip(var.index.astype(str), raw_sym, strict=True):
        if sym in seen:
            seen[sym] += 1
            out.append(f"{sym}__{idx_nm}")
        else:
            seen[sym] = 1
            out.append(sym)
    var[col] = out
    return var


def _subset_model(m: bl.Braidlet, mask: np.ndarray) -> bl.Braidlet:
    return bl.Braidlet(
        m.stats.subset_samples(mask),
        donor_key=m.donor_key,
        sample_key=m.sample_key,
        identity_key=m.identity_key,
        batch_key=m.batch_key,
        genes=m.genes,
        programmes=m.programmes,
        programme_checks=m.programme_checks,
        metadata=dict(m.metadata),
    )


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/v1_indonesia_2026")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    raw_ad = ad.read_h5ad(INPUT_H5AD, backed="r")
    try:
        obs_raw = raw_ad.obs.copy()
        keep = (obs_raw["final.doublet_type"].astype(str) == "Singlet") & (
            obs_raw["author_cell_type"].astype(str) != "Platelet"
        )
        keep_mask = keep.to_numpy()
        obs = obs_raw.loc[keep_mask].copy()
        obs["donor_id"] = obs["donor_id"].astype(str)
        obs["batch"] = obs["batch"].astype(str)
        obs["donor_batch"] = obs["donor_id"] + "_" + obs["batch"]
        obs["sex"] = obs["sex"].astype(str)
        obs["pop_eth_env"] = obs["pop_eth_env"].astype(str)
        obs["Parents_Ethnicity"] = obs["Parents_Ethnicity"].astype(str)
        obs["author_cell_type"] = obs["author_cell_type"].astype(str)
        obs["malaria_pos"] = obs["Malaria"].astype(str).str.startswith("Pos")
        obs["age"] = (
            obs["development_stage"].astype(str).str.extract(r"(\d+)-year-old")[0].astype(float)
        )
        obs["Duration_of_Sample_Processing_hours"] = pd.to_numeric(
            obs["Duration_of_Sample_Processing_hours"], errors="raise"
        ).astype(float)
        obs["coarse_lineage"] = obs["author_cell_type"].map(COARSE_MAP).astype(str)

        raw_x = raw_ad.raw.X if raw_ad.raw is not None else raw_ad.X
        raw_var = raw_ad.raw.var if raw_ad.raw is not None else raw_ad.var
        var_clean = _disambiguate_var(raw_var, "feature_name")
        sub_ad = _BackedSubset(BackedRowView(raw_x, keep_mask), obs, var_clean)

        meta_cols = (
            "sex",
            "age",
            "Duration_of_Sample_Processing_hours",
            "batch",
            "pop_eth_env",
            "Parents_Ethnicity",
            "malaria_pos",
        )
        t_st = time.perf_counter()
        m_cur = bl.fit(
            sub_ad,
            donor_key="donor_id",
            sample_key="donor_batch",
            identity_key=["coarse_lineage", "author_cell_type"],
            batch_key="batch",
            gene_sets=CURATED_SIGNATURES,
            gene_symbol_col="feature_name",
            meta_cols=meta_cols,
            size_factors="library",
            chunk_size=CHUNK_SIZE,
            seed=SEED,
        )
        dt_cur_stream = time.perf_counter() - t_st
        rss_cur = _peak_rss_gib()
        print(
            f"[Indonesia] Streamed curated {len(obs):,} cells in {dt_cur_stream:.1f}s "
            f"(RSS={rss_cur:.2f} GiB) | {m_cur}",
            flush=True,
        )

        t_u = time.perf_counter()
        m_unsup = bl.fit(
            sub_ad,
            donor_key="donor_id",
            sample_key="donor_batch",
            identity_key=["coarse_lineage", "author_cell_type"],
            batch_key="batch",
            programmes=N_PROG,
            n_genes_screen=N_GENES,
            gene_symbol_col="feature_name",
            meta_cols=meta_cols,
            size_factors="library",
            chunk_size=CHUNK_SIZE,
            seed=SEED,
        )
        dt_unsup_stream = time.perf_counter() - t_u
        print(
            f"[Indonesia] Streamed unsupervised {N_PROG} programmes in {dt_unsup_stream:.1f}s "
            f"(RSS={_peak_rss_gib():.2f} GiB)",
            flush=True,
        )
    finally:
        raw_ad.file.close()

    m_cur.save(out_dir / "curated_fit")
    m_unsup.save(out_dir / "unsupervised_fit")

    # 1. Multi-tier variance with REML (1|batch) BLUP adjustment across 27 batches
    v_cur = m_cur.variance(
        tier="all",
        by="pop_eth_env",
        batch_mode="adjust",
        n_permutations=N_PERM_VAR,
        max_exact_loo=0,
        n_delete_d_folds=0,
        seed=SEED,
    )
    v_cur.to_csv(out_dir / "curated_variance_tiers.csv", index=False)

    v_unsup = m_unsup.variance(
        tier="all",
        batch_mode="adjust",
        n_permutations=N_PERM_VAR,
        max_exact_loo=0,
        n_delete_d_folds=0,
        seed=SEED,
    )
    v_unsup.to_csv(out_dir / "unsupervised_variance_tiers.csv", index=False)
    if m_unsup.programme_checks is not None:
        m_unsup.programme_checks.to_csv(out_dir / "programme_checks.csv", index=False)
    if m_unsup.genes is not None:
        m_unsup.genes.to_csv(out_dir / "programme_top_genes.csv", index=False)

    # 2. Primary ecological & ancestral contrasts + exact bottom-up telescoping
    contrasts_spec = [
        ("bali_rural_vs_urban", "pop_eth_env", ("Balinese urban", "Balinese rural"), False),
        ("papuan_highland_vs_lowland", "pop_eth_env", ("Papuan lowland", "Papuan highland"), False),
        (
            "papuan_highland_vs_lowland_nomalaria",
            "pop_eth_env",
            ("Papuan lowland", "Papuan highland"),
            True,
        ),
        ("papuan_vs_balinese", "Parents_Ethnicity", ("Balinese", "Papuan"), False),
    ]
    split_all, tele_all = [], []
    for label, col, grps, no_mal in contrasts_spec:
        m_use = m_cur
        if no_mal:
            keep_s = (~m_cur.stats.sample_obs["malaria_pos"].astype(bool)).to_numpy()
            m_use = _subset_model(m_cur, keep_s)
        con = m_use.contrast(
            col,
            contrast_groups=grps,
            covariates=COVARIATES_PRIMARY,
            n_permutations=N_PERM_CONTRAST,
            seed=SEED,
        )
        sp = con.donor_split.copy()
        sp.insert(0, "contrast", label)
        split_all.append(sp)
        tl = m_use.telescoping().copy()
        tl.insert(0, "contrast", label)
        tele_all.append(tl)
        print(
            f"  [Contrast {label}] frontier={int(sp['n_frontier_nodes'].iloc[0])}, "
            f"excl_mass={float(sp['excluded_fraction_mass'].max()):.2e}, "
            f"tele_res={float(tl['closure_residual'].abs().max()):.2e}",
            flush=True,
        )

    sp_df = pd.concat(split_all, ignore_index=True)
    tl_df = pd.concat(tele_all, ignore_index=True)
    sp_df.to_csv(out_dir / "curated_contrasts.csv", index=False)
    tl_df.to_csv(out_dir / "curated_telescoping.csv", index=False)

    tier_diff = float(
        max(
            abs(float(sub["observed"].iloc[0]) - float(sub["observed"].iloc[-1]))
            for _, sub in v_cur.groupby(["stratum", "feature"])
        )
    )
    v_fine = v_unsup[v_unsup["tier"] == m_unsup.tree.tier_names[-1]]
    summary = {
        "braidlet_version": str(bl.__version__),
        "atlas": "Indonesia_PBMC_2026",
        "n_cells_filtered": int(m_cur.stats.diagnostics.get("n_cells", 0)),
        "n_donors": int(m_cur.n_donors),
        "n_samples": int(m_cur.n_samples),
        "n_leaves": int(m_cur.tree.n_leaves),
        "tiers": list(m_cur.tree.tier_names),
        "curated_stream_sec": round(dt_cur_stream, 2),
        "unsupervised_stream_sec": round(dt_unsup_stream, 2),
        "total_sec": round(time.perf_counter() - t_all, 2),
        "peak_rss_gib": round(_peak_rss_gib(), 3),
        "rss_after_curated_stream_gib": round(rss_cur, 3),
        "max_tier_v_obs_diff": tier_diff,
        "max_excluded_fraction_mass": float(sp_df["excluded_fraction_mass"].max()),
        "max_telescoping_residual": float(tl_df["closure_residual"].abs().max()),
        "batch_adj_v_obs_ratio_median": round(
            float((v_fine["observed"] / v_fine["v_obs_unadjusted"]).median()), 3
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[DONE] Indonesia v1.0.0 complete in {summary['total_sec']}s "
        f"(RSS={summary['peak_rss_gib']} GiB)"
    )


if __name__ == "__main__":
    main()
