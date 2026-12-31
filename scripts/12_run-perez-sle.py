#!/usr/bin/env python3
"""Perez et al. (2022, Science) Systemic Lupus Erythematosus braidlet v1.0.0 analysis.

Purpose:
  Stream 1,251,319 clean PBMCs (excluding Progen; 261 donors / 274 samples including
  11 longitudinal repeated-visit SLE donors; 10 -> 22 hierarchy with multi-self-parents
  T4:T4, T8:T8, NK:NK, B:B, PB:PB) directly from backed='r' raw/X (zero 12-GB RAM load):
    1. Multi-tier tier-invariant variance partitioning (by='disease', batch_mode='adjust'
       across Processing_Cohort) on curated SLE signatures & unsupervised 6 programmes.
    2. Covariate-adjusted contrasts & exact bottom-up branch telescoping:
       - SLE vs Healthy (all 274 samples, (1|donor_id) longitudinal Matrix Tree-BP)
       - SLE Flare vs Managed (within SLE, (1|donor_id) -> Myeloid_Alarmin cancellation)
       - Asian vs European American SLE ancestry contrast
    3. Offline detached model bundles saved under <out_dir>/curated_fit and unsupervised_fit.

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
      scripts/12_run-perez-sle.py runs/v1_perez_sle_2022
"""

from __future__ import annotations

import json
import re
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
DATA_PATH = (
    Path("data/atlases/perez_sle.h5ad")
    if Path("data/atlases/perez_sle.h5ad").exists()
    else Path("/tmp/braidlet_datasets/perez_sle.h5ad")
)
SEED = 0
N_PROG = 6
N_GENES = 2000
N_PERM_VAR = 199
N_PERM_CONTRAST = 499
CHUNK_SIZE = 16_384

COARSE_MAP: dict[str, str] = {
    "T4_naive": "T4",
    "T4_em": "T4",
    "T4_reg": "T4",
    "T4": "T4",
    "T8_naive": "T8",
    "CytoT_GZMH+": "T8",
    "CytoT_GZMK+": "T8",
    "T_mait": "T8",
    "T8": "T8",
    "NK_dim": "NK",
    "NK_bright": "NK",
    "NK": "NK",
    "B_naive": "B",
    "B_mem": "B",
    "B_atypical": "B",
    "B": "B",
    "PB": "PB",
    "cM": "cM",
    "ncM": "ncM",
    "cDC": "cDC",
    "pDC": "pDC",
    "Prolif": "Prolif",
}

CURATED_SIGS: dict[str, list[str]] = {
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
        "STAT1",
        "IRF7",
        "XAF1",
        "RSAD2",
        "LY6E",
    ],
    "CytoT_GZMH": [
        "GZMH",
        "GZMB",
        "NKG7",
        "GNLY",
        "PRF1",
        "CST7",
        "FGFBP2",
        "KLRD1",
        "GZMA",
        "CTSW",
    ],
    "Naive_CD4_T": ["CCR7", "LEF1", "TCF7", "SELL", "IL7R", "MAL"],
    "Myeloid_Alarmin": [
        "S100A8",
        "S100A9",
        "S100A12",
        "LYZ",
        "VCAN",
        "CD14",
        "FCGR1A",
        "CD68",
    ],
    "Plasmablast": [
        "MZB1",
        "JCHAIN",
        "XBP1",
        "TXNDC5",
        "SDC1",
        "TNFRSF17",
        "PRDM1",
        "IRF4",
        "DERL3",
        "SSR4",
    ],
    "B_Atypical": [
        "ITGAX",
        "TBX21",
        "FCRL5",
        "ZEB2",
        "FGR",
        "SOX5",
        "FCRL3",
        "ENC1",
    ],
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


def _parse_age(series: pd.Series) -> np.ndarray:
    vals = series.astype(str).to_numpy()
    pat = re.compile(r"^(\d+(?:\.\d+)?)-year-old stage$")
    cache: dict[str, float] = {}
    out = np.empty(len(vals), dtype=np.float64)
    for i, s in enumerate(vals):
        if s not in cache:
            m = pat.match(s.strip())
            if not m:
                raise ValueError(f"Cannot parse age from {s!r}")
            cache[s] = float(m.group(1))
        out[i] = cache[s]
    return out


def _disambiguate_var(var_df: pd.DataFrame, col: str = "feature_name") -> pd.DataFrame:
    var = var_df.copy()
    raw_sym = var[col].astype(str).to_numpy()
    seen: dict[str, int] = {}
    fixed = []
    for idx_nm, sym in zip(var.index.astype(str), raw_sym, strict=True):
        if sym in seen:
            seen[sym] += 1
            fixed.append(f"{sym}__{idx_nm}")
        else:
            seen[sym] = 1
            fixed.append(sym)
    var[col] = fixed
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
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/v1_perez_sle_2022")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    raw_ad = ad.read_h5ad(DATA_PATH, backed="r")
    try:
        obs_raw = raw_ad.obs[
            [
                "donor_id",
                "sample_uuid",
                "disease",
                "disease_state",
                "sex",
                "self_reported_ethnicity",
                "development_stage",
                "Processing_Cohort",
                "ct_cov",
                "author_cell_type",
            ]
        ].copy()
        is_progen = (obs_raw["ct_cov"].astype(str) == "Progen") | (
            obs_raw["author_cell_type"].astype(str) == "Progen"
        )
        keep_mask = (~is_progen).to_numpy()
        obs = obs_raw.loc[keep_mask].copy()

        ct_nonnull = obs["ct_cov"].notna()
        fine = (
            obs["ct_cov"]
            .astype("object")
            .where(ct_nonnull, obs["author_cell_type"].astype("object"))
            .replace({"B_plasma": "PB"})
            .astype(str)
        )
        obs["fine_cell_type"] = fine
        obs["coarse_lineage"] = fine.map(COARSE_MAP).astype(str)
        obs["age"] = _parse_age(obs["development_stage"])

        s_uuid = obs["sample_uuid"].astype(str)
        cohort_mode = (
            obs.groupby("sample_uuid", observed=True)["Processing_Cohort"]
            .agg(lambda s: f"cohort_{int(float(s.value_counts().index[0]))}")
            .to_dict()
        )
        obs["cohort_primary"] = s_uuid.map(cohort_mode).astype(str)
        for col in (
            "donor_id",
            "sample_uuid",
            "disease",
            "disease_state",
            "sex",
            "self_reported_ethnicity",
        ):
            obs[col] = obs[col].astype(str)
        obs["ancestry_3grp"] = np.where(
            obs["self_reported_ethnicity"].isin(["Asian", "European American"]),
            obs["self_reported_ethnicity"],
            "Other",
        )
        # Flag samples with lymphocyte ct_cov subtyping
        lymph_mask = (
            obs["author_cell_type"].astype(str).isin(["T4", "T8", "B", "NK", "PB", "Prolif"])
        )
        lymph_frac = (
            obs.loc[lymph_mask]
            .groupby("sample_uuid", observed=True)["ct_cov"]
            .apply(lambda s: float(s.notna().mean()))
            .to_dict()
        )
        obs["has_ct_cov"] = s_uuid.map(lambda u: lymph_frac.get(u, 0.0) > 0.0).astype(bool)

        raw_x = raw_ad.raw.X if raw_ad.raw is not None else raw_ad.X
        raw_var = raw_ad.raw.var if raw_ad.raw is not None else raw_ad.var
        var_clean = _disambiguate_var(raw_var, "feature_name")
        sub_ad = _BackedSubset(BackedRowView(raw_x, keep_mask), obs, var_clean)
        meta_cols = (
            "disease",
            "disease_state",
            "sex",
            "age",
            "ancestry_3grp",
            "self_reported_ethnicity",
            "cohort_primary",
            "has_ct_cov",
        )

        t_st = time.perf_counter()
        m_cur = bl.fit(
            sub_ad,
            donor_key="donor_id",
            sample_key="sample_uuid",
            identity_key="fine_cell_type",
            identity_tree=COARSE_MAP,
            batch_key="cohort_primary",
            gene_sets=CURATED_SIGS,
            gene_symbol_col="feature_name",
            meta_cols=meta_cols,
            size_factors="library",
            chunk_size=CHUNK_SIZE,
            seed=SEED,
        )
        dt_cur = time.perf_counter() - t_st
        rss_cur = _peak_rss_gib()
        print(
            f"[Perez SLE] Streamed curated {len(obs):,} cells in {dt_cur:.1f}s "
            f"(RSS={rss_cur:.2f} GiB) | {m_cur}",
            flush=True,
        )

        t_u = time.perf_counter()
        m_unsup = bl.fit(
            sub_ad,
            donor_key="donor_id",
            sample_key="sample_uuid",
            identity_key="fine_cell_type",
            identity_tree=COARSE_MAP,
            batch_key="cohort_primary",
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
            f"[Perez SLE] Streamed unsupervised {N_PROG} programmes in {dt_unsup:.1f}s "
            f"(RSS={_peak_rss_gib():.2f} GiB)",
            flush=True,
        )
    finally:
        raw_ad.file.close()

    m_cur.save(out_dir / "curated_fit")
    m_unsup.save(out_dir / "unsupervised_fit")

    # 1. Multi-tier variance with REML (1|cohort_primary) BLUP adjustment
    v_cur = m_cur.variance(
        tier="all",
        by="disease",
        batch_mode="adjust",
        n_permutations=N_PERM_VAR,
        max_exact_loo=0,
        n_delete_d_folds=0,
        seed=SEED,
    )
    v_cur.to_csv(out_dir / "curated_variance_tiers.csv", index=False)

    v_unsup = m_unsup.variance(
        tier="all",
        by="disease",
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

    # 2. Primary SLE contrasts + exact bottom-up branch telescoping
    splits, teles = [], []

    # (a) SLE vs Normal (all 274 samples, (1|donor_id) longitudinal Matrix Tree-BP)
    con_sle = m_cur.contrast(
        "disease",
        contrast_groups=("normal", "systemic lupus erythematosus"),
        covariates=("sex", "age", "ancestry_3grp", "cohort_primary"),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED,
    )
    sp = con_sle.donor_split.copy()
    sp.insert(0, "contrast", "sle_vs_normal_all274")
    splits.append(sp)
    tl = m_cur.telescoping().copy()
    tl.insert(0, "contrast", "sle_vs_normal_all274")
    teles.append(tl)

    # (b) SLE vs Normal matched ct_cov267 subset
    m_ct = _subset_model(m_cur, m_cur.stats.sample_obs["has_ct_cov"].astype(bool).to_numpy())
    con_ct = m_ct.contrast(
        "disease",
        contrast_groups=("normal", "systemic lupus erythematosus"),
        covariates=("sex", "age", "ancestry_3grp", "cohort_primary"),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED + 1,
    )
    sp = con_ct.donor_split.copy()
    sp.insert(0, "contrast", "sle_vs_normal_ctcov267")
    splits.append(sp)
    tl = m_ct.telescoping().copy()
    tl.insert(0, "contrast", "sle_vs_normal_ctcov267")
    teles.append(tl)

    # (c) Within-SLE Flare vs Managed (longitudinal (1|donor_id))
    sle_mask = (
        m_cur.stats.sample_obs["disease"].astype(str) == "systemic lupus erythematosus"
    ).to_numpy()
    m_sle = _subset_model(m_cur, sle_mask)
    con_fl = m_sle.contrast(
        "disease_state",
        contrast_groups=("managed", "flare"),
        covariates=("sex", "age", "ancestry_3grp", "cohort_primary"),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED + 2,
    )
    sp = con_fl.donor_split.copy()
    sp.insert(0, "contrast", "sle_flare_vs_managed")
    splits.append(sp)
    tl = m_sle.telescoping().copy()
    tl.insert(0, "contrast", "sle_flare_vs_managed")
    teles.append(tl)

    # (d) Within-SLE Ancestry: Asian vs European American
    con_anc = m_sle.contrast(
        "self_reported_ethnicity",
        contrast_groups=("European American", "Asian"),
        covariates=("sex", "age", "cohort_primary"),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED + 3,
    )
    sp = con_anc.donor_split.copy()
    sp.insert(0, "contrast", "sle_asian_vs_european")
    splits.append(sp)
    tl = m_sle.telescoping().copy()
    tl.insert(0, "contrast", "sle_asian_vs_european")
    teles.append(tl)

    sp_df = pd.concat(splits, ignore_index=True)
    tl_df = pd.concat(teles, ignore_index=True)
    sp_df.to_csv(out_dir / "curated_contrasts.csv", index=False)
    tl_df.to_csv(out_dir / "curated_telescoping.csv", index=False)

    tier_diff = float(
        max(
            abs(float(sub["observed"].iloc[0]) - float(sub["observed"].iloc[-1]))
            for _, sub in v_cur.groupby(["stratum", "feature"])
        )
    )
    summary = {
        "braidlet_version": str(bl.__version__),
        "atlas": "Perez_SLE_2022",
        "n_cells_filtered": int(m_cur.stats.diagnostics.get("n_cells", 0)),
        "n_donors": int(m_cur.n_donors),
        "n_samples": int(m_cur.n_samples),
        "n_leaves": int(m_cur.tree.n_leaves),
        "tiers": list(m_cur.tree.tier_names),
        "curated_stream_sec": round(dt_cur, 2),
        "unsupervised_stream_sec": round(dt_unsup, 2),
        "total_sec": round(time.perf_counter() - t_all, 2),
        "peak_rss_gib": round(_peak_rss_gib(), 3),
        "rss_after_curated_stream_gib": round(rss_cur, 3),
        "max_tier_v_obs_diff": tier_diff,
        "max_excluded_fraction_mass": float(sp_df["excluded_fraction_mass"].max()),
        "max_telescoping_residual": float(tl_df["closure_residual"].abs().max()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[DONE] Perez SLE v1.0.0 complete in {summary['total_sec']}s "
        f"(RSS={summary['peak_rss_gib']} GiB)"
    )


if __name__ == "__main__":
    main()
