"""Tests for zero-dependency HDProVI DRVI decoder compatibility and bridges."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import braidlet as bl


def _make_mock_consensus_drvi(adata: ad.AnnData, *, seed: int = 0) -> dict[str, object]:
    """Build a synthetic dict matching ``hdprovi.consensus_drvi_programs()`` schema."""
    rng = np.random.default_rng(seed)
    n_cells = adata.n_obs
    genes = [str(g) for g in adata.var_names]
    sc = np.asarray(adata.obsm["true_scores"], dtype=np.float64)

    # P1: reproducible broad program (non-negative heavy-tailed knockout nats)
    p1_u = np.maximum(sc[:, 0] - np.quantile(sc[:, 0], 0.35), 0.0) * 1.8
    # P2: reproducible ultra-sparse cell-type-exclusive program (exact 0.0 on 5/6 cell types!)
    id_vals = adata.obs["identity"].astype(str).to_numpy()
    target_ct = sorted(np.unique(id_vals))[0]
    p2_u = np.where(id_vals == target_ct, np.exp(np.clip(sc[:, 1], -2.0, 2.5)), 0.0)
    # P3: reproducible but technically flagged (high batch_eta2 and single-sample share)
    p3_u = np.where(
        adata.obs["donor"].astype(str).to_numpy() == str(adata.obs["donor"].iloc[0]),
        rng.uniform(0.5, 2.5, size=n_cells),
        0.0,
    )
    # P4: partial-tier program
    p4_u = np.maximum(rng.normal(0.0, 0.4, size=n_cells), 0.0)
    # P5: singleton-tier program (filtered out by default)
    p5_u = np.maximum(rng.normal(0.0, 0.2, size=n_cells), 0.0)

    prog_ids = pd.Index(["P1", "P2", "P3", "P4", "P5"], name="program")
    usage_df = pd.DataFrame(
        np.column_stack([p1_u, p2_u, p3_u, p4_u, p5_u]).astype(np.float32),
        index=adata.obs_names.copy(),
        columns=prog_ids,
    )

    g_mat = np.zeros((len(genes), 5), dtype=np.float32)
    g_mat[:12, 0] = np.linspace(2.4, 0.4, 12)
    g_mat[12:24, 1] = np.linspace(2.1, 0.3, 12)
    g_mat[24:32, 2] = np.linspace(1.5, 0.2, 8)
    g_mat[32:40, 3] = np.linspace(1.2, 0.2, 8)
    g_mat[40:46, 4] = np.linspace(0.9, 0.1, 6)
    gene_scores_df = pd.DataFrame(g_mat, index=pd.Index(genes, name="gene"), columns=prog_ids)

    programs_df = pd.DataFrame(
        {
            "tier": ["reproducible", "reproducible", "reproducible", "partial", "singleton"],
            "n_seeds": [5, 4, 4, 2, 1],
            "n_seeds_total": [5, 5, 5, 5, 5],
            "seed_fraction": [1.0, 0.8, 0.8, 0.4, 0.2],
            "mean_usage": usage_df.mean(axis=0).to_numpy(float),
            "max_usage": usage_df.max(axis=0).to_numpy(float),
            "active_cells": (usage_df > 0).sum(axis=0).to_numpy(int),
            "active_fraction": (usage_df > 0).mean(axis=0).to_numpy(float),
            "mean_usage_l1": usage_df.mean(axis=0).to_numpy(float) * 1.3,
            "soft_to_l1_ratio": [0.75, 0.82, 0.65, 0.35, 0.15],
            "mean_similarity": [0.91, 0.86, 0.83, 0.62, np.nan],
            "mean_usage_corr": [0.93, 0.88, 0.84, 0.60, np.nan],
            "mean_gene_corr": [0.90, 0.85, 0.82, 0.64, np.nan],
            "mean_gene_cos": [0.92, 0.87, 0.85, 0.66, np.nan],
            "usage_between_seed_sd": [0.04, 0.06, 0.08, 0.18, np.nan],
            "donor_var_fraction": [0.42, 0.12, 0.91, 0.15, 0.05],
            "u_r2": [0.55, 0.88, 0.04, 0.58, 0.20],
            "batch_eta2": [0.02, 0.03, 0.32, 0.04, 0.01],
            "sample_eta2": [0.22, 0.14, 0.95, 0.08, 0.03],
            "max_sample_share": [0.11, 0.14, 0.99, 0.16, 0.20],
            "top_sample": [str(adata.obs["donor"].iloc[0])] * 5,
            "n_active_samples": [20, 18, 1, 12, 5],
            "library_corr": [0.08, -0.05, 0.12, 0.55, 0.03],
            "top_genes": [
                ", ".join(genes[:5]),
                ", ".join(genes[12:17]),
                ", ".join(genes[24:29]),
                ", ".join(genes[32:37]),
                ", ".join(genes[40:45]),
            ],
            "members": ["0:dim_0+, 1:dim_2+"] * 5,
        },
        index=prog_ids,
    )
    return {
        "programs": programs_df,
        "usage": usage_df,
        "gene_scores": gene_scores_df,
        "members": pd.DataFrame(),
        "summary": {"n_seeds": 5, "n_reproducible": 3, "n_partial": 1, "n_singleton": 1},
    }


def _make_mock_single_seed_split_effects(adata: ad.AnnData) -> dict[str, object]:
    """Build a synthetic dict matching ``HDProVI.get_split_effects()`` schema."""
    genes = [str(g) for g in adata.var_names]
    stats = pd.DataFrame(
        {
            "title": ["DR 1", "DR 2", "DR 3"],
            "original_dim_id": [0, 1, 2],
            "reconstruction_effect": [3.2, 2.1, 0.05],
            "donor_var_fraction": [0.38, 0.14, 0.01],
            "vanished": [False, False, True],
            "max_abs_z": [4.1, 3.0, 0.12],
        }
    )
    scores = pd.DataFrame(
        {
            "DR 1+": np.r_[np.linspace(2.5, 0.5, 10), np.zeros(len(genes) - 10)],
            "DR 1-": np.r_[np.zeros(10), np.linspace(1.8, 0.4, 8), np.zeros(len(genes) - 18)],
            "DR 2+": np.r_[np.zeros(18), np.linspace(2.0, 0.5, 10), np.zeros(len(genes) - 28)],
            "DR 3+": np.r_[np.zeros(28), np.linspace(0.3, 0.1, 5), np.zeros(len(genes) - 33)],
        },
        index=pd.Index(genes, name="gene"),
    )
    top_genes = pd.DataFrame(
        {
            "split_title": ["DR 1+", "DR 1-", "DR 2+"],
            "title": ["DR 1", "DR 1", "DR 2"],
            "direction": ["+", "-", "+"],
            "original_dim_id": [0, 0, 1],
            "vanished": [False, False, False],
            "top_genes": [", ".join(genes[:5]), ", ".join(genes[10:15]), ", ".join(genes[18:23])],
        }
    )
    return {"stats": stats, "scores": scores, "raw_scores": {}, "top_genes": top_genes}


class _DuckMuData:
    """Minimal zero-dependency duck-typed MuData stand-in."""

    def __init__(self, rna: ad.AnnData, prot: ad.AnnData, obs: pd.DataFrame) -> None:
        self.mod = {"rna": rna, "protein": prot}
        self.obs = obs
        self.obs_names = obs.index
        self.obsm: dict[str, object] = {}
        self.obsp: dict[str, object] = {}


def test_consensus_drvi_usage_tier_conservation_sparse_stress_and_save_load(tmp_path: Path):
    adata = bl.simulate("hierarchical", n_donors=20, cells_per_donor=120, seed=5)
    cons = _make_mock_consensus_drvi(adata, seed=5)

    # Shuffle usage rows to verify barcode alignment against adata.obs_names!
    cons_shuf = dict(cons)
    cons_shuf["usage"] = cons["usage"].iloc[::-1].copy()

    with pytest.warns(UserWarning, match="score_source='usage'"):
        m = bl.fit(
            adata,
            donor_key="donor",
            identity_key=["lineage", "identity"],
            batch_key="batch",
            drvi=cons_shuf,
            drvi_score_source="usage",
            drvi_transform="log1p",
            drvi_tiers=("reproducible",),
        )
    assert m.feature_names == ("P1", "P2", "P3")
    assert m.genes is not None and set(m.genes["feature"]) == {"P1", "P2", "P3"}
    assert m.programme_checks is not None
    assert "depth_spearman" not in m.programme_checks.columns
    assert list(m.programme_checks["technical_checked"]) == [True, True, True]
    # P3 has batch_eta2=0.32 and max_sample_share=0.99 -> technical_flag True; P1/P2 False.
    flags = m.programme_checks.set_index("programme")["technical_flag"].to_dict()
    assert flags == {"P1": False, "P2": False, "P3": True}
    assert m.metadata["hdprovi_drvi"]["posterior_caveat"] is True
    assert "technical_thresholds" in m.metadata["hdprovi_drvi"]

    # Verify exact multi-tier V_obs conservation and finite jackknife CIs even on ultra-sparse P2
    # (exact 0.0 across 5/6 cell types, sse == 0 in all inactive leaves!).
    vdf = m.variance(tier="all", n_permutations=19, max_exact_loo=20, seed=0)
    assert np.isfinite(vdf["observed"]).all()
    assert np.isfinite(vdf["composition"]).all()
    assert np.isfinite(vdf["activity"]).all()
    for feat in m.feature_names:
        sub = vdf[vdf["feature"] == feat]
        np.testing.assert_allclose(sub["observed"].iloc[0], sub["observed"].iloc[1], atol=1e-11)

    con = m.contrast("stratum", ref="control", covariates=("batch",), n_permutations=29, seed=1)
    assert np.isfinite(con.donor_split["total"]).all()
    assert (con.donor_split["excluded_fraction_mass"] < 1e-12).all()
    tele = m.telescoping()
    assert np.isfinite(tele["closure_residual"]).all()
    np.testing.assert_allclose(tele["closure_residual"].to_numpy(), 0.0, atol=1e-12)

    # Verify raw transform="none" also succeeds and produces distinct scale vs log1p
    with pytest.warns(UserWarning, match="score_source='usage'"):
        m_raw_nats = bl.Braidlet.from_hdprovi_drvi(
            adata,
            cons,
            donor_key="donor",
            identity_key=["lineage", "identity"],
            batch_key="batch",
            score_source="usage",
            transform="none",
            tiers=("reproducible",),
        )
    assert not np.allclose(m.stats.sums, m_raw_nats.stats.sums)

    # Offline save/load round-trip preserves genes, checks, and NumPy scalars in summary
    cons_np = dict(cons)
    cons_np["summary"] = {"n_seeds": np.int64(5), "mean_corr": np.float32(0.9)}
    m.metadata["hdprovi_drvi"]["hdprovi_summary"] = cons_np["summary"]
    sdir = tmp_path / "drvi_fit"
    m.save(sdir)
    m_rt = bl.Braidlet.load(sdir)
    assert m_rt.feature_names == ("P1", "P2", "P3")
    assert m_rt.genes is not None and len(m_rt.genes) == len(m.genes)
    assert m_rt.programme_checks is not None and "donor_var_fraction" in m_rt.programme_checks


def test_consensus_drvi_raw_counts_projection_backed_h5ad(tmp_path: Path):
    adata = bl.simulate("hierarchical", n_donors=18, cells_per_donor=100, seed=14)
    cons = _make_mock_consensus_drvi(adata, seed=14)
    h5_path = tmp_path / "drvi_backed.h5ad"
    adata.write_h5ad(h5_path)

    m = bl.Braidlet.from_hdprovi_drvi(
        h5_path,
        cons,
        donor_key="donor",
        identity_key=["lineage", "identity"],
        batch_key="batch",
        score_source="auto",  # defaults to shrinkage-free raw_counts
        tiers=("reproducible", "partial"),
        size_factors="scran",
        feature_names=("IFN_DRVI", "Lineage_DRVI", "Outlier_DRVI", "Partial_DRVI"),
    )
    assert m.feature_names == ("IFN_DRVI", "Lineage_DRVI", "Outlier_DRVI", "Partial_DRVI")
    assert m.programmes is not None
    assert m.programmes.feature_names == m.feature_names
    # Exogenous inverse-library sufficient stats populated from raw UMI counts!
    assert m.stats.sum_inv_lib is not None
    assert m.metadata["hdprovi_drvi"]["score_source"] == "raw_counts"
    assert m.metadata["hdprovi_drvi"]["posterior_caveat"] is False
    assert set(m.genes["feature"]) == set(m.feature_names)
    assert list(m.programme_checks["programme"]) == list(m.feature_names)

    vdf = m.variance(tier="all", n_permutations=19, max_exact_loo=0, n_delete_d_folds=0, seed=0)
    for feat in m.feature_names:
        sub = vdf[vdf["feature"] == feat]
        np.testing.assert_allclose(sub["observed"].iloc[0], sub["observed"].iloc[1], atol=1e-11)


def test_single_seed_split_effects_raw_counts_and_z_warning():
    adata = bl.simulate("two_group", n_donors=16, cells_per_donor=90, seed=8)
    rng = np.random.default_rng(8)
    adata.obsm["X_hdprovi_z"] = np.column_stack(
        [
            adata.obsm["true_scores"][:, 0],
            adata.obsm["true_scores"][:, 1],
            rng.normal(0.0, 0.02, size=adata.n_obs),
        ]
    )
    split_eff = _make_mock_single_seed_split_effects(adata)

    # 1. Default score_source="auto" selects "raw_counts" and drops vanished DR 3+
    m_rc = bl.Braidlet.from_hdprovi_drvi(
        adata,
        split_eff,
        donor_key="donor",
        identity_key="identity",
        size_factors="library",
    )
    assert m_rc.feature_names == ("DR 1+", "DR 1-", "DR 2+")
    assert m_rc.stats.sum_inv_lib is not None

    # 2. score_source="z" drops vanished dim 2 and emits UserWarning on MoG inactive offsets
    with pytest.warns(UserWarning, match="non-zero inactive offsets"):
        m_z = bl.Braidlet.from_hdprovi_drvi(
            adata,
            split_eff,
            donor_key="donor",
            identity_key="identity",
            score_source="z",
        )
    assert m_z.feature_names == ("DR 1", "DR 2")
    assert set(m_z.genes["feature"]) == {"DR 1", "DR 2"}

    # 3. score_source="usage" on single-seed split_effects raises informative ValueError
    with pytest.raises(ValueError, match="consensus_drvi_programs"):
        bl.Braidlet.from_hdprovi_drvi(
            adata,
            split_eff,
            donor_key="donor",
            identity_key="identity",
            score_source="usage",
        )


def test_duck_typed_mudata_and_hdprovi_u_knn_audit():
    adata = bl.simulate("hierarchical", n_donors=18, cells_per_donor=100, seed=19)
    cons = _make_mock_consensus_drvi(adata, seed=19)

    prot_x = sparse.csr_matrix(np.ones((adata.n_obs, 4), dtype=np.float32))
    prot_ad = ad.AnnData(
        X=prot_x,
        obs=pd.DataFrame(index=adata.obs_names.copy()),
        var=pd.DataFrame(index=["CD3_PROT", "CD4_PROT", "CD8_PROT", "CD14_PROT"]),
    )
    # Put donor/stratum/batch on top-level MuData.obs and lineage/identity on rna.obs
    top_obs = adata.obs[["donor", "stratum", "batch"]].copy()
    rna_ad = adata.copy()
    rna_ad.obs = adata.obs[["lineage", "identity"]].copy()
    mdata = _DuckMuData(rna=rna_ad, prot=prot_ad, obs=top_obs)

    # Exposure-blind kNN connectivities (as built on X_hdprovi_u) on top-level mdata.obsp
    n = adata.n_obs
    rows = np.arange(n, dtype=np.int64)
    cols = (rows + 1) % n
    w = sparse.csr_matrix((np.ones(n, dtype=np.float32), (rows, cols)), shape=(n, n))
    mdata.obsp["connectivities"] = 0.5 * (w + w.T)

    with pytest.warns(UserWarning, match="score_source='usage'"):
        m = bl.Braidlet.from_hdprovi_drvi(
            mdata,
            cons,
            donor_key="donor",
            identity_key=["lineage", "identity"],
            batch_key="batch",
            score_source="usage",
            tiers=("reproducible",),
            audit_connectivities_obsp="connectivities",
            audit_exposure="stratum",
            audit_ref="control",
        )
    assert m.n_donors == 18
    assert m.audit is not None and not m.audit.nodes.empty
    con = m.contrast("stratum", ref="control", covariates=("batch",), n_permutations=19, seed=0)
    tele_qc = m.telescoping(audit=True)
    assert "telescoping_qc_status" in tele_qc.columns
    assert not con.donor_split.empty


def test_bridge_hdprovi_de_da_and_split_tests():
    adata = bl.simulate("hierarchical", n_donors=18, cells_per_donor=100, seed=21)
    cons = _make_mock_consensus_drvi(adata, seed=21)
    m = bl.fit(
        adata,
        donor_key="donor",
        identity_key=["lineage", "identity"],
        batch_key="batch",
        drvi=cons,
        drvi_tiers=("reproducible",),
    )
    m.variance(tier="identity", n_permutations=0, max_exact_loo=0, n_delete_d_folds=0)
    m.contrast("stratum", ref="control", covariates=("batch",), n_permutations=19, seed=0)

    # HDProVI differential_expression() schema: eb_lfc, eb_fdr, eb_pvalue
    hd_de = {
        "CD14_Mono": pd.DataFrame(
            {
                "eb_lfc": [1.6, 1.2, -0.1],
                "eb_t_stat": [4.5, 3.8, -0.3],
                "eb_pvalue": [1e-4, 5e-4, 0.7],
                "eb_fdr": [0.002, 0.006, 0.85],
                "is_de_eb": [True, True, False],
            },
            index=[adata.var_names[0], adata.var_names[1], adata.var_names[50]],
        ),
        "CD8_Eff": pd.DataFrame(
            {
                "eb_lfc": [1.8],
                "eb_pvalue": [2e-4],
                "eb_fdr": [0.003],
            },
            index=[adata.var_names[12]],
        ),
    }
    # HDProVI differential_abundance_test() schema: lowercase log2fc, F_stat, pvalue, padj
    hd_da = pd.DataFrame(
        {
            "log2fc": [0.85, -0.60, 0.12],
            "F_stat": [11.2, 8.4, 0.4],
            "pvalue": [0.002, 0.009, 0.55],
            "padj": [0.006, 0.014, 0.55],
            "is_complete_separation": [False, False, False],
        },
        index=["CD8_Eff", "CD8_Naive", "CD14_Mono"],
    )

    # HDProVI differential_expression() raw {"rna": df, "protein": df} dict auto-unwraps!
    hd_de_wrapped = {
        "CD14_Mono": {
            "rna": hd_de["CD14_Mono"],
            "protein": pd.DataFrame({"eb_lfc": [0.2], "eb_fdr": [0.4]}, index=["ADT_0"]),
        },
        "CD8_Eff": hd_de["CD8_Eff"],
    }
    br = m.bridge(de=hd_de_wrapped, da=hd_da)
    assert not br.programme_de.empty
    assert not br.identity_da.empty
    assert set(br.identity_da["identity"]) == {"CD8_Eff", "CD8_Naive", "CD14_Mono"}
    assert float(br.programme_de["de_overlap_frac"].max()) > 0.0
    # Raw DA pvalue is preserved in clr_p (not overwritten by padj!)
    da_adapted = bl.tl.adapt_da_table(hd_da)
    np.testing.assert_allclose(da_adapted["clr_p"].to_numpy(), [0.002, 0.009, 0.55])
    np.testing.assert_allclose(da_adapted["clr_fdr"].to_numpy(), [0.006, 0.014, 0.55])

    # HDProVI test_split_effects() adapter: explicit fdr_cutoff, string booleans, RangeIndex guard
    split_tests = pd.DataFrame(
        {
            "original_dim_id": [0, 1, 2],
            "reconstruction_effect": [3.2, 2.1, 0.05],
            "donor_var_fraction": [0.40, 0.15, 0.01],
            "vanished": ["False", np.nan, "True"],
            "eb_effect": [0.95, -0.40, 0.01],
            "eb_t_stat": [4.1, -1.9, 0.1],
            "eb_pvalue": [0.001, 0.07, 0.92],
            "eb_fdr": [0.003, 0.10, 0.92],
            "is_sig": ["True", "False", "False"],
            "top_genes_pos": ["G0, G1", "G12, G13", ""],
            "top_genes_neg": ["", "", ""],
        },
        index=pd.Index(["DR 1", "DR 2", "DR 3"], name="split"),
    )
    ad_st = bl.tl.adapt_hdprovi_split_tests(split_tests)
    assert list(ad_st["feature"]) == ["DR 1", "DR 2"]
    assert list(ad_st["hdprovi_sig"]) == [True, False]
    # Explicit fdr_cutoff overrides precomputed is_sig!
    ad_st_loose = bl.tl.adapt_hdprovi_split_tests(split_tests, fdr_cutoff=0.15)
    assert list(ad_st_loose["hdprovi_sig"]) == [True, True]
    # Unnamed RangeIndex without split/title column raises ValueError
    with pytest.raises(ValueError, match="non-RangeIndex"):
        bl.tl.adapt_hdprovi_split_tests(split_tests.reset_index(drop=True))


def test_drvi_conflict_validation():
    adata = bl.simulate("two_group", n_donors=12, cells_per_donor=60, seed=1)
    cons = _make_mock_consensus_drvi(adata, seed=1)
    with pytest.raises(ValueError, match="without conflicting feature sources"):
        bl.fit(
            adata,
            donor_key="donor",
            identity_key="identity",
            drvi=cons,
            scores_obsm="true_scores",
        )


def test_mudata_permuted_and_subset_row_alignment():
    """Regression: permuted or subset MuData.obs aligns X, layers, obsm, and obsp."""
    adata = bl.simulate("hierarchical", n_donors=16, cells_per_donor=80, seed=31)
    cons = _make_mock_consensus_drvi(adata, seed=31)

    # Permute top-level obs and drop 10% of cells relative to mod["rna"]
    rng = np.random.default_rng(31)
    keep_pos = rng.permutation(adata.n_obs)[: int(adata.n_obs * 0.9)]
    sub_adata = adata[keep_pos].copy()

    prot_ad = ad.AnnData(
        X=sparse.csr_matrix(np.ones((adata.n_obs, 2), dtype=np.float32)),
        obs=pd.DataFrame(index=adata.obs_names.copy()),
        var=pd.DataFrame(index=["P0", "P1"]),
    )
    rna_ad = adata.copy()
    rna_ad.obs = adata.obs[["lineage", "identity"]].copy()
    top_obs = sub_adata.obs[["donor", "stratum", "batch"]].copy()
    mdata = _DuckMuData(rna=rna_ad, prot=prot_ad, obs=top_obs)

    m_direct = bl.Braidlet.from_hdprovi_drvi(
        sub_adata,
        cons,
        donor_key="donor",
        identity_key=["lineage", "identity"],
        batch_key="batch",
        score_source="raw_counts",
        size_factors="library",
        tiers=("reproducible",),
    )
    m_mdata = bl.Braidlet.from_hdprovi_drvi(
        mdata,
        cons,
        donor_key="donor",
        identity_key=["lineage", "identity"],
        batch_key="batch",
        score_source="raw_counts",
        size_factors="library",
        tiers=("reproducible",),
    )
    np.testing.assert_allclose(m_mdata.stats.counts, m_direct.stats.counts)
    np.testing.assert_allclose(m_mdata.stats.sums, m_direct.stats.sums, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_mdata.stats.sse, m_direct.stats.sse, rtol=1e-10, atol=1e-10)


def test_weighted_programmes_partial_overlap_duplicates_and_symbol_col():
    """Regression: missing genes warn & renormalize; duplicate/inf gene scores stay L1."""
    adata = bl.simulate("two_group", n_donors=14, cells_per_donor=70, seed=41)
    cons = _make_mock_consensus_drvi(adata, seed=41)
    # Use Ensembl var_names with gene_symbol_col mapping
    orig_symbols = list(adata.var_names)
    adata.var["symbol"] = orig_symbols
    adata.var_names = [f"ENSG{i:06d}" for i in range(adata.n_vars)]

    # Inject duplicate gene symbol (lower duplicate after higher), +inf, and missing genes
    gs = cons["gene_scores"].copy()
    extra = pd.DataFrame(
        [[0.1, 0.0, 0.0, 0.0, 0.0], [np.inf, 0.0, 0.0, 0.0, 0.0], [3.0, 2.5, 1.5, 0.0, 0.0]],
        index=[orig_symbols[0], orig_symbols[1], "MISSING_GENE_XYZ"],
        columns=gs.columns,
    )
    cons_mod = dict(cons)
    cons_mod["gene_scores"] = pd.concat([gs, extra], axis=0)

    spec = bl.tl.adapt_hdprovi_drvi(cons_mod, score_source="raw_counts", tiers=("reproducible",))
    assert spec.weighted_programmes is not None
    np.testing.assert_allclose(spec.weighted_programmes.weights.sum(axis=1), 1.0, atol=1e-12)
    # Highest loading kept for duplicate gene_000 (2.4, not overwritten by 0.1)
    g0_load = spec.genes_df.loc[
        (spec.genes_df["feature"] == "P1") & (spec.genes_df["gene"] == orig_symbols[0]), "loading"
    ]
    assert len(g0_load) == 1 and float(g0_load.iloc[0]) == pytest.approx(2.4)

    with pytest.warns(UserWarning, match="partial gene overlap"):
        m = bl.Braidlet.from_hdprovi_drvi(
            adata,
            cons_mod,
            donor_key="donor",
            identity_key="identity",
            score_source="raw_counts",
            tiers=("reproducible",),
            gene_symbol_col="symbol",
            size_factors="library",
        )
    assert "gene_set_match" in m.stats.diagnostics
    assert m.stats.diagnostics["gene_set_match"]["P1"]["match_frac"] < 1.0


def test_variance_form_tree_bp_extreme_zero_leaf_and_longitudinal_empty_branch():
    """Regressions: exact-zero atlas leaves, longitudinal empty branch, and excluded mass."""
    from braidlet._model import fit_activity_tree, fit_tree_contrast
    from braidlet._stream import CellTypeTree, SufficientStats, compute_level1_variance

    # 1. High-scale active leaf (U ~ 50) + exact-zero inactive leaves at atlas N=2000/donor
    tree_obs = pd.DataFrame(
        {
            "lineage": ["LinA", "LinA", "LinB", "LinB", "LinC", "LinC"],
            "leaf": ["A1", "A2", "B1", "B2", "C1", "C2"],
        }
    )
    tree, _ = CellTypeTree.from_obs(tree_obs, ["lineage", "leaf"])
    rng = np.random.default_rng(7)
    s_n, l_n = 24, 6
    y = np.zeros((s_n, l_n), dtype=np.float64)
    v_l1 = np.full((s_n, l_n), 1e-12 / 2000.0, dtype=np.float64)  # prec_obs = 2e15!
    y[:, 0] = rng.uniform(20.0, 80.0, size=s_n)
    v_l1[:, 0] = 0.25 / 2000.0
    pi_bar = np.full(l_n, 1.0 / l_n)

    fit_ind = fit_activity_tree(tree, y, v_l1, pi_bar, allow_global=True)
    assert np.isfinite(fit_ind.loglik) and np.isfinite(fit_ind.mu_hat).all()
    assert np.isfinite(fit_ind.v_mu).all()
    # Inactive exact-zero leaves stay near 1e-8 (not inflated to active leaf's ~30 scale!)
    assert float(fit_ind.tau_sq[1:].max()) < 1e-4

    # Grouped (longitudinal) matrix Tree-BP under the same prec_obs = 2e15
    dc = np.repeat(np.arange(s_n // 2), 2)
    fit_grp = fit_activity_tree(tree, y, v_l1, pi_bar, allow_global=True, donor_codes=dc)
    assert np.isfinite(fit_grp.loglik) and np.isfinite(fit_grp.mu_hat).all()
    assert np.isfinite(fit_grp.v_mu).all()
    assert float(fit_grp.tau_sq[1:].max()) < 1e-4

    # Nonzero-singleton guard in compute_level1_variance
    cnt = np.array([[5, 5], [5, 1], [5, 5], [5, 5]], dtype=np.int64)
    sse = np.array([[[2.0], [0.0]], [[2.0], [0.0]], [[2.0], [0.0]], [[2.0], [0.0]]])
    sums = np.array([[[5.0], [0.0]], [[6.0], [3.5]], [[4.0], [0.0]], [[5.0], [0.0]]])
    v_s, _, b_s = compute_level1_variance(cnt, sse, normalized=True, sums=sums)
    assert float(b_s[1, 0]) > 1e-3  # inherited from informative node, not 1e-12!
    # Truly constant zero leaf keeps 1e-12 (no bleeding!)
    sums_zero = np.array([[[5.0], [0.0]], [[6.0], [0.0]], [[4.0], [0.0]], [[5.0], [0.0]]])
    _, _, b_z = compute_level1_variance(cnt, sse, normalized=True, sums=sums_zero)
    assert float(b_z[1, 0]) == pytest.approx(1e-12)

    # 2. Longitudinal cohort (U < S) with empty top-level branch (n_act == 0 & excl_mass)
    ad_h = bl.simulate("hierarchical", n_donors=12, cells_per_donor=80, seed=11)
    # Convert 12 donors into 6 longitudinal subjects x 2 visits (control vs case), empty B_lineage
    donors_sorted = sorted(ad_h.obs["donor"].astype(str).unique().tolist())
    subj_map = {d: f"SUBJ_{i % 6}" for i, d in enumerate(donors_sorted)}
    ad_h.obs["sample"] = ad_h.obs["donor"].astype(str)
    ad_h.obs["subject"] = ad_h.obs["sample"].map(subj_map)
    ad_h.obs["cont_exp"] = ad_h.obs["sample"].map(
        {d: float(i) for i, d in enumerate(donors_sorted)}
    )
    m_long = bl.fit(
        ad_h,
        donor_key="subject",
        sample_key="sample",
        identity_key=["lineage", "identity"],
        scores_obsm="true_scores",
    )
    # Zero out B_lineage (leaves 4, 5) to trigger both n_act==0 on internal node & excl_mass > 0
    b_idx = [i for i, nm in enumerate(m_long.tree.leaf_names) if nm in ("B_Naive", "Plasmablast")]
    cnt_z = m_long.stats.counts.copy()
    sums_z = m_long.stats.sums.copy()
    sse_z = m_long.stats.sse.copy()
    cnt_z[:, b_idx] = 0
    sums_z[:, b_idx, :] = 0.0
    sse_z[:, b_idx, :] = 0.0
    st_z = SufficientStats(
        tree=m_long.tree,
        sample_ids=m_long.stats.sample_ids,
        donor_ids=m_long.stats.donor_ids,
        feature_names=m_long.stats.feature_names,
        counts=cnt_z,
        sums=sums_z,
        sse=sse_z,
        sum_inv_lib=None,
        sample_obs=m_long.stats.sample_obs,
        normalized=True,
    )
    # Binary longitudinal contrast with empty branch
    con_bin = fit_tree_contrast(st_z, "stratum", reference="control", n_permutations=19, seed=0)
    assert np.isfinite(con_bin.donor_split["total"]).all()
    # Continuous longitudinal contrast with excluded mass (shift-invariant indirect_ref)
    con_cont = fit_tree_contrast(
        st_z, "cont_exp", exposure_type="continuous", n_permutations=19, seed=0
    )
    assert np.isfinite(con_cont.donor_split["total"]).all()
    # Shift y -> y + 100 must leave indirect_ref unchanged (proves sum(dq_f) == 0!)
    st_shift = SufficientStats(
        tree=st_z.tree,
        sample_ids=st_z.sample_ids,
        donor_ids=st_z.donor_ids,
        feature_names=st_z.feature_names,
        counts=st_z.counts,
        sums=st_z.sums + 100.0 * st_z.counts[:, :, None],
        sse=st_z.sse,
        sum_inv_lib=None,
        sample_obs=st_z.sample_obs,
        normalized=True,
    )
    con_cont2 = fit_tree_contrast(
        st_shift, "cont_exp", exposure_type="continuous", n_permutations=19, seed=0
    )
    np.testing.assert_allclose(
        con_cont.donor_split["indirect_ref"].to_numpy(),
        con_cont2.donor_split["indirect_ref"].to_numpy(),
        atol=1e-9,
    )


def test_single_seed_guards_and_negative_usage_rejection():
    """Regressions: directional vanished, empty pole skip, z program ordering, neg usage."""
    adata = bl.simulate("two_group", n_donors=14, cells_per_donor=70, seed=17)
    adata.obsm["X_hdprovi_z"] = np.column_stack(
        [adata.obsm["true_scores"][:, 0], adata.obsm["true_scores"][:, 1], np.zeros(adata.n_obs)]
    )
    split_eff = _make_mock_single_seed_split_effects(adata)
    # Add directional vanished flag on DR 1- and an empty pole DR 2-
    split_eff["stats"]["vanished_positive_direction"] = [False, False, True]
    split_eff["stats"]["vanished_negative_direction"] = [True, False, True]
    split_eff["scores"]["DR 2-"] = 0.0
    # Duplicate gene across DR 1+ and DR 1- to test deduplication in z mode
    split_eff["scores"].iloc[0, split_eff["scores"].columns.get_loc("DR 1-")] = 0.9

    with pytest.warns(UserWarning, match="Skipping 1 empty"):
        spec_rc = bl.tl.adapt_hdprovi_drvi(split_eff, score_source="raw_counts", hide_vanished=True)
    # DR 1- dropped via vanished_negative_direction, DR 2- skipped as empty pole
    assert spec_rc.feature_names == ("DR 1+", "DR 2+")

    # z mode: explicit programs order preserved & missing raises KeyError
    with pytest.warns(UserWarning, match="non-zero inactive offsets"):
        spec_z = bl.tl.adapt_hdprovi_drvi(
            split_eff, adata=adata, score_source="z", programs=["DR 2", "DR 1"]
        )
    assert spec_z.feature_names == ("DR 2", "DR 1")
    # Deduplicated (feature, gene) rows in z mode
    assert not spec_z.genes_df.duplicated(subset=["feature", "gene"]).any()

    with pytest.raises(KeyError, match="NO_SUCH_SPLIT"):
        with pytest.warns(UserWarning, match="non-zero inactive offsets"):
            bl.tl.adapt_hdprovi_drvi(
                split_eff, adata=adata, score_source="z", programs=["DR 1", "NO_SUCH_SPLIT"]
            )

    # Negative usage rejected under transform="log1p"
    cons = _make_mock_consensus_drvi(adata, seed=17)
    cons_neg = dict(cons)
    cons_neg["usage"] = cons["usage"].copy()
    cons_neg["usage"].iloc[0, 0] = -2.0
    with pytest.raises(ValueError, match="negative values"):
        with pytest.warns(UserWarning, match="score_source='usage'"):
            bl.tl.adapt_hdprovi_drvi(cons_neg, adata=adata, score_source="usage", transform="log1p")

    # Duplicate feature_names rejected
    with pytest.raises(ValueError, match="unique names"):
        bl.Braidlet.from_hdprovi_drvi(
            adata,
            cons,
            donor_key="donor",
            identity_key="identity",
            score_source="raw_counts",
            size_factors="library",
            tiers=("reproducible",),
            feature_names=("DUP", "DUP", "X"),
        )


def test_audit_nan_covariate_drops_only_missing_samples():
    """Regression: NaN covariate on 1 donor warns & drops that donor, keeping covariates."""
    adata = bl.simulate("two_group", n_donors=14, cells_per_donor=60, seed=55)
    donors = sorted(adata.obs["donor"].astype(str).unique().tolist())
    age_map = {d: float(30 + i) for i, d in enumerate(donors)}
    age_map[donors[0]] = np.nan
    adata.obs["age"] = adata.obs["donor"].astype(str).map(age_map)
    n = adata.n_obs
    rows = np.arange(n, dtype=np.int64)
    cols = (rows + 1) % n
    w = sparse.csr_matrix((np.ones(n, dtype=np.float32), (rows, cols)), shape=(n, n))
    adata.obsp["connectivities"] = 0.5 * (w + w.T)

    m = bl.fit(adata, donor_key="donor", identity_key="identity", scores_obsm="true_scores")
    with pytest.warns(UserWarning, match="dropped 1 sample"):
        aud = m.annotation_audit(
            adata,
            connectivities_obsp="connectivities",
            exposure="stratum",
            ref="control",
            batch_key="batch",
            covariates=("age",),
        )
    assert not aud.nodes.empty
    assert aud.nodes["batch_conf_fdr"].notna().any()
