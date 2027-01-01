"""End-to-end tests for the unified braidlet v1.0 6-export API, CLI, and ecosystem bridge."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import braidlet as bl


def test_six_exports_and_lazy_imports():
    assert bl.__all__ == ["Braidlet", "DonorProgrammes", "fit", "pl", "simulate", "tl"]
    code = (
        "import sys, braidlet; "
        "forbidden = {'numpy', 'scipy', 'pandas', 'matplotlib', 'anndata', "
        "'torch', 'hdprovi', 'mudata'}; "
        "assert not (forbidden & set(sys.modules)), forbidden & set(sys.modules); "
        "import braidlet.cli; "
        "assert not (forbidden & set(sys.modules)), forbidden & set(sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_fit_hierarchical_end_to_end_and_save_load(tmp_path: Path):
    adata = bl.simulate("hierarchical", n_donors=24, cells_per_donor=150, seed=7)
    h5_path = tmp_path / "hier.h5ad"
    adata.write_h5ad(h5_path)

    # Stream directly from backed='r' .h5ad path + detach cleanly!
    m = bl.fit(
        h5_path,
        "donor",
        ["lineage", "identity"],
        batch_key="batch",
        scores_obsm="true_scores",
        feature_names=("ISG_Global", "Cyto_Mixed"),
    )
    assert m.n_donors == 24
    assert m.tree.tier_names == ("lineage", "identity")
    assert "Braidlet(" in repr(m)

    # Multi-tier variance: exact V_obs conservation across lineage vs identity + 4-term transfer!
    vdf = m.variance(tier="all", n_permutations=29, max_exact_loo=0, n_delete_d_folds=0, seed=1)
    assert set(vdf["tier"].unique()) == {"lineage", "identity"}
    for feat in m.feature_names:
        sub = vdf[vdf["feature"] == feat]
        np.testing.assert_allclose(sub["observed"].iloc[0], sub["observed"].iloc[1], atol=1e-11)
    tr_sum = (
        vdf["delta_comp_from_coarse"]
        + vdf["delta_act_from_coarse"]
        + vdf["delta_int_from_coarse"]
        + vdf["delta_delta_from_coarse"]
    )
    np.testing.assert_allclose(tr_sum.to_numpy(), 0.0, atol=1e-11)

    # Within-stratum variance by='stratum'
    v_by = m.variance(
        by="stratum", tier="identity", n_permutations=0, max_exact_loo=0, n_delete_d_folds=0
    )
    assert set(v_by["stratum"].unique()) == {"control", "case"}

    # Zero-leakage contrast + bottom-up telescoping: CD8_T turnover vs Myeloid intrinsic!
    con = m.contrast("stratum", ref="control", covariates=("batch",), n_permutations=99, seed=2)
    assert con.diagnostics["excluded_fraction_mass"] < 1e-12
    tele = m.telescoping()
    np.testing.assert_allclose(tele["closure_residual"].to_numpy(), 0.0, atol=1e-12)
    cd8_cyto = tele[(tele["parent"] == "CD8_T") & (tele["feature"] == "Cyto_Mixed")].iloc[0]
    mye_cyto = tele[(tele["parent"] == "Myeloid") & (tele["feature"] == "Cyto_Mixed")].iloc[0]
    assert float(cd8_cyto["turnover_abs_share"]) > 0.65
    assert float(mye_cyto["turnover_abs_share"]) < 0.25
    assert float(mye_cyto["child_intrinsic_shift"]) > 0.3

    # Celltypes, donors, summary tables
    ct_fine = m.celltypes(tier="identity")
    assert len(ct_fine) == 6 * 2
    ddf = m.donors()
    assert len(ddf) == 24 * 2
    summ = m.summary()
    assert {"feature", "observed", "contrast_comp", "contrast_act"}.issubset(summ.columns)

    # Save / Load offline round-trip without touching h5ad!
    sdir = tmp_path / "saved_model"
    m.save(sdir)
    assert (sdir / "manifest.json").exists()
    assert (sdir / "braidlet_meta.json").exists()
    m_rt = bl.Braidlet.load(sdir)
    con_rt = m_rt.contrast(
        "stratum", ref="control", covariates=("batch",), n_permutations=99, seed=2
    )
    pd.testing.assert_frame_equal(con.donor_split, con_rt.donor_split)


def test_fit_stage1_programmes_gene_sets_scores_obs_and_genes():
    adata = bl.simulate("two_group", n_donors=18, cells_per_donor=80, seed=4)
    adata.obs["s1"] = adata.obsm["true_scores"][:, 0]

    # 1. Stage-1 decoupled programme discovery
    m_prog = bl.fit(adata, "donor", "identity", programmes=2, n_genes_screen=80, seed=0)
    assert len(m_prog.feature_names) == 2
    assert m_prog.genes is not None and not m_prog.genes.empty

    # 2. Curated gene sets
    gsets = {"SetA": list(adata.var_names[:10]), "SetB": list(adata.var_names[10:20])}
    m_gs = bl.fit(adata, "donor", "identity", gene_sets=gsets)
    assert m_gs.feature_names == ("SetA", "SetB")

    # 3. scores_obs (1D column in obs)
    m_obs = bl.fit(adata, "donor", "identity", scores_obs="s1")
    assert m_obs.feature_names == ("s1",)

    # 4. Individual genes
    m_g = bl.fit(adata, "donor", "identity", genes=[adata.var_names[0], adata.var_names[1]])
    assert len(m_g.feature_names) == 2

    # 5. from_scores directly
    m_sc = bl.Braidlet.from_scores(
        adata.obsm["true_scores"], adata.obs, "donor", "identity", feature_names=("P1", "P2")
    )
    assert m_sc.n_donors == 18


def test_longitudinal_and_detach_aware_annotation_audit():
    adata = bl.simulate("longitudinal", n_donors=24, cells_per_donor=90, seed=11)
    rng = np.random.default_rng(11)
    leaves = sorted(adata.obs["identity"].astype(str).unique().tolist())
    lc = np.array([leaves.index(v) for v in adata.obs["identity"].astype(str)])
    probs = np.full((len(adata), len(leaves)), 0.02 / (len(leaves) - 1))
    for i, c_i in enumerate(lc):
        conf = 0.62 if (adata.obs["stratum"].iloc[i] == "Post" and c_i == 0) else 0.96
        probs[i, :] = (1.0 - conf) / (len(leaves) - 1)
        probs[i, c_i] = conf
    adata.obsm["ct_probs"] = pd.DataFrame(
        probs[:, ::-1], columns=leaves[::-1], index=adata.obs_names
    )

    m = bl.fit(
        adata,
        "donor",
        "identity",
        sample_key="sample",
        batch_key="batch",
        scores_obsm="true_scores",
        feature_names=("P1", "P2"),
    )
    assert m.is_longitudinal
    con = m.contrast("stratum", ref="Pre", n_permutations=49, seed=3)
    assert con.diagnostics["model"] == "lmm_random_intercept"

    aud = m.annotation_audit(
        adata,
        probs_obsm="ct_probs",
        exposure="stratum",
        ref="Pre",
        batch_key="batch",
        cell_scores=rng.normal(0.0, 1.0, size=(len(adata), 2)),
    )
    assert aud.diagnostics["mode"] == "leaf_probs"
    assert bool(aud.nodes.loc[aud.nodes["node"] == leaves[0], "differential_drop_flag"].iloc[0])


def test_bridge_all_external_schemas_b11():
    adata = bl.simulate("hierarchical", n_donors=20, cells_per_donor=120, seed=9)
    gsets = {
        "ISG_Global": list(adata.var_names[:12]),
        "Cyto_Mixed": list(adata.var_names[12:24]),
    }
    m = bl.fit(adata, "donor", ["lineage", "identity"], gene_sets=gsets, batch_key="batch")
    m.variance(tier="identity", n_permutations=0, max_exact_loo=0, n_delete_d_folds=0)
    m.contrast("stratum", ref="control", covariates=("batch",), n_permutations=29, seed=0)

    # 1. PyDESeq2 dict[cell_type, DataFrame] with unnamed string gene index
    pydeseq_dict = {
        "CD14_Mono": pd.DataFrame(
            {"log2FoldChange": [1.5, -0.2], "padj": [0.001, 0.4], "pvalue": [0.0001, 0.2]},
            index=[adata.var_names[0], adata.var_names[1]],
        ),
        "CD8_Eff": pd.DataFrame(
            {"log2FoldChange": [2.0], "padj": [0.002], "pvalue": [0.0002]},
            index=[adata.var_names[12]],
        ),
    }
    # 2. crumblr DA table with UNNAMED string index!
    crumblr_da = pd.DataFrame(
        {"logFC": [0.9, -0.8, 0.1], "adj.P.Val": [0.005, 0.01, 0.7]},
        index=["CD8_Eff", "CD8_Naive", "CD14_Mono"],
    )
    # 3. Milo nhood_adata.obs
    milo_obs = pd.DataFrame(
        {
            "nhood_annotation": ["CD8_Eff", "CD8_Eff", "CD14_Mono", "Mixed"],
            "logFC": [1.8, 1.4, 0.1, 2.0],
            "SpatialFDR": [0.01, 0.02, 0.8, 0.01],
            "nhood_annotation_frac": [0.9, 0.8, 0.85, 0.4],
        }
    )
    br = m.bridge(de=pydeseq_dict, da=crumblr_da, milo=milo_obs)
    assert not br.programme_de.empty
    assert not br.identity_da.empty
    assert set(br.identity_da["identity"]) == {"CD8_Eff", "CD8_Naive", "CD14_Mono"}
    assert br.milo_activity is not None and not br.milo_activity.empty

    # 4. PyDESeq2 / dreamlet MultiIndex (identity, gene)
    mi_df = pd.DataFrame(
        {"log2FoldChange": [1.2, 0.3], "padj": [0.01, 0.5]},
        index=pd.MultiIndex.from_tuples(
            [("CD14_Mono", adata.var_names[0]), ("CD8_Eff", adata.var_names[12])]
        ),
    )
    de_mi = bl.tl.adapt_de(mi_df)
    assert set(de_mi["identity"]) == {"CD14_Mono", "CD8_Eff"}

    # 5. scanpy rank_genes_groups_df with "group"
    sc_df = pd.DataFrame(
        {
            "group": ["CD14_Mono", "CD8_Eff"],
            "names": [adata.var_names[0], adata.var_names[12]],
            "logfoldchanges": [1.4, -1.1],
            "pvals_adj": [0.002, 0.03],
        }
    )
    de_sc = bl.tl.adapt_de(sc_df)
    assert set(de_sc["identity"]) == {"CD14_Mono", "CD8_Eff"}

    # 6. scCODA Inclusion probability
    sccoda_da = pd.DataFrame(
        {"Cell Type": ["CD8_Eff"], "Final Parameter": [0.8], "Inclusion probability": [0.98]}
    )
    da_sc = bl.tl.adapt_da(sccoda_da)
    assert float(da_sc["clr_fdr"].iloc[0]) == pytest.approx(0.02, abs=1e-9)


def test_cli_demo_and_fit(tmp_path: Path):
    from braidlet.cli import main

    out_demo = tmp_path / "cli_demo"
    main(
        [
            "demo",
            "--scenario",
            "hierarchical",
            "--n-donors",
            "16",
            "--n-permutations",
            "19",
            "--out",
            str(out_demo),
        ]
    )
    assert (out_demo / "manifest.json").exists()
    assert (out_demo / "variance.csv").exists()
    assert (out_demo / "run.json").exists()

    adata = bl.simulate("hierarchical", n_donors=16, cells_per_donor=100, seed=3)
    h5 = tmp_path / "in.h5ad"
    adata.write_h5ad(h5)
    out_fit = tmp_path / "cli_fit"
    main(
        [
            "fit",
            str(h5),
            "--donor",
            "donor",
            "--identity-key",
            "lineage",
            "identity",
            "--scores-obsm",
            "true_scores",
            "--batch-key",
            "batch",
            "--exposure",
            "stratum",
            "--ref",
            "control",
            "--covariates",
            "batch",
            "--n-permutations",
            "19",
            "--out",
            str(out_fit),
        ]
    )
    assert (out_fit / "contrast_split.csv").exists()
    assert (out_fit / "contrast_telescoping.csv").exists()
