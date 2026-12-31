"""Tests for pseudobulk DE, differential abundance, external adapters, and bridging."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import braidlet as bl


def test_baselines_de_da_bridge_and_use_raw(tmp_path):
    adata = bl.simulate("two_group", n_donors=32, cells_per_donor=80, seed=1)
    res = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        batch_key="batch",
        covariate_keys=["batch"],
        n_programmes=2,
        species="none",
        baselines=True,
        n_permutations=19,
        seed=1,
    )
    assert res.de is not None and len(res.de) > 0
    assert res.da is not None and len(res.da) == adata.obs["identity"].nunique()
    assert res.bridge is not None
    for col in ("identity", "gene", "log2fc", "se", "t", "p", "fdr", "mean_logcpm", "n_donors"):
        assert col in res.de.columns
    assert ((res.de["fdr"] >= 0.0) & (res.de["fdr"] <= 1.0)).all()

    out = tmp_path / "one_call"
    res.write(out)
    for fname in (
        "de.csv",
        "da.csv",
        "interpretation.csv",
        "programme_de_overlap.csv",
        "identity_de_coverage.csv",
        "identity_da_bridge.csv",
    ):
        assert (out / "baselines" / fname).exists()

    if importlib.util.find_spec("matplotlib") is not None:
        written = res.plot(out / "figures", formats=("png",))
        assert {"decomposition.png", "pairing.png", "contrast.png", "bridge.png"}.issubset(
            {p.name for p in written}
        )

    de2 = bl.pseudobulk_de(
        adata, "donor", "identity", stratum_key="stratum", covariate_keys=["batch"], min_counts=1
    )
    da2 = bl.differential_abundance(
        adata, "donor", "identity", stratum_key="stratum", covariate_keys=["batch"]
    )
    br2 = bl.tl.bridge_interpretation(res, de=de2, da=da2)
    assert len(br2.summary) == len(res.components)

    raw_a = adata.copy()
    raw_a.raw = raw_a.copy()
    raw_a.X = sparse.csr_matrix(np.log1p(raw_a.X.toarray().astype(np.float64)))
    res_raw = bl.analyse(
        raw_a,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        use_raw=True,
        n_programmes=1,
        species="none",
        baselines=True,
        n_permutations=9,
        seed=1,
    )
    assert res_raw.de is not None and len(res_raw.de) > 0


def test_identity_key_required():
    adata = bl.simulate("two_group", n_donors=16, cells_per_donor=60, seed=0)
    with pytest.raises(ValueError, match="identity_key"):
        bl.analyse(adata, donor_key="donor", identity_key=None, n_programmes=1, species="none")


def test_external_de_da_and_sccoda_adapters():
    dreamlet_df = pd.DataFrame(
        {
            "assay": ["T", "T"],
            "ID": ["ISG15", "MX1"],
            "logFC": [2.1, 1.8],
            "adj.P.Val": [1e-4, 2e-3],
        }
    )
    de = bl.tl.adapt_de_table(dreamlet_df)
    assert list(de.columns[:4]) == ["identity", "gene", "log2fc", "fdr"]
    assert de.loc[0, "gene"] == "ISG15"

    crumblr_df = pd.DataFrame(
        {
            "cell_type": ["T", "B"],
            "logFC": [-0.4, 0.5],
            "SE": [0.1, 0.15],
            "adj.P.Val": [0.01, 0.02],
        }
    )
    da = bl.tl.adapt_da_table(crumblr_df)
    assert {"identity", "clr_shift", "clr_se", "clr_fdr"}.issubset(da.columns)
    assert np.isclose(da.loc[0, "clr_shift"], -0.4)

    sccoda = pd.DataFrame(
        {
            "Cell Type": ["T", "B"],
            "Final Parameter": [0.8, 0.0],
            "Inclusion probability": [0.98, 0.05],
        }
    )
    da_sc = bl.tl.adapt_da_table(sccoda)
    np.testing.assert_allclose(da_sc["clr_fdr"].to_numpy(), [0.02, 0.95], atol=1e-12)
    empty_da = bl.tl.adapt_da_table(
        pd.DataFrame(columns=["identity", "clr_shift", "clr_fdr", "reference", "comparison"])
    )
    assert len(empty_da) == 0

    ad_2g = bl.simulate("two_group", n_donors=16, cells_per_donor=50, seed=0)
    res2 = bl.analyse(
        ad_2g,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        n_programmes=1,
        species="none",
        n_permutations=9,
    )
    top_g = str(res2.genes.iloc[0]["gene"])
    dup_de = pd.DataFrame(
        {
            "identity": ["A", "A", "B"],
            "gene": [top_g, top_g, top_g],
            "log2fc": [1.5, 0.2, -0.8],
            "fdr": [0.001, 0.4, 0.02],
        }
    )
    br = bl.tl.bridge_interpretation(res2, de=dup_de)
    assert len(br.programme_de) == 2

    dup_da = pd.concat([da_sc, da_sc], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate identity"):
        bl.tl.bridge_interpretation(res2, da=dup_da)


def test_milo_da_and_milode_adapters_bridge_and_plot(tmp_path):
    adata = bl.simulate("two_group", n_donors=24, cells_per_donor=60, seed=9)
    res = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        n_programmes=1,
        species="none",
        n_permutations=19,
        seed=9,
    )
    top_genes = (
        res.genes.reindex(res.genes["loading"].abs().sort_values(ascending=False).index)["gene"]
        .head(5)
        .astype(str)
        .tolist()
    )

    milo_obs = pd.DataFrame(
        {
            "nhood_annotation": ["A", "A", "A", "A", "B", "B", "B", "Mixed"],
            "nhood_annotation_frac": [0.9, 0.85, 0.92, 0.8, 0.95, 0.88, 0.9, 0.3],
            "logFC": [2.1, -1.9, 0.2, 1.5, 0.1, -0.1, 0.05, 3.0],
            "SpatialFDR": [0.01, 0.02, 0.8, 0.03, 0.7, 0.8, 0.9, 0.001],
        }
    )
    milo_da = bl.tl.adapt_milo_da(milo_obs)
    assert set(milo_da["identity"]) == {"A", "B"}
    row_a = milo_da.set_index("identity").loc["A"]
    assert bool(row_a["bidirectional_shift"]) is True
    assert int(row_a["n_nhoods_up"]) == 2 and int(row_a["n_nhoods_down"]) == 1

    md_rows = []
    for g in top_genes:
        for nh in range(4):
            md_rows.append(
                {
                    "identity": "B",
                    "nhood": f"B_{nh}",
                    "gene": g,
                    "logFC": 1.6,
                    "pval_corrected_across_nhoods": 0.005,
                }
            )
            md_rows.append(
                {
                    "identity": "A",
                    "nhood": f"A_{nh}",
                    "gene": g,
                    "logFC": 0.05,
                    "pval_corrected_across_nhoods": 0.85,
                }
            )
    milode = bl.tl.adapt_milode(pd.DataFrame(md_rows))
    assert (milode.loc[milode["identity"] == "B", "uniform_de"]).all()

    mb = bl.tl.bridge_milo(res, milo_da_df=milo_da, milode_df=milode)
    mech = mb.set_index("identity")["activity_mechanism"].to_dict()
    assert mech["A"] == "substate_abundance_shift"
    assert mech["B"] == "uniform_transcriptional_shift"

    fig, out_d = bl.pl.bridge(res, milo_bridge=mb)
    out_png = tmp_path / "bridge.png"
    fig.savefig(out_png, dpi=150)
    assert out_png.stat().st_size > 1000
    assert len(out_d["summary"]) == len(res.components)


def test_adapt_lemur_and_unified_bridge_with_lemur(tmp_path):
    adata = bl.simulate("two_group", n_donors=20, cells_per_donor=80, seed=9)
    res = bl.analyse(
        adata,
        "donor",
        stratum_key="stratum",
        identity_key="identity",
        n_programmes=2,
        n_genes=100,
        n_permutations=29,
        seed=0,
    )
    top_p1 = (
        res.genes[res.genes["programme"] == "P1"]
        .reindex(
            res.genes[res.genes["programme"] == "P1"]["loading"]
            .abs()
            .sort_values(ascending=False)
            .index
        )
        .head(5)["gene"]
        .tolist()
    )

    cells_a = adata.obs_names[adata.obs["identity"] == "A"][:20].tolist()
    cells_b = adata.obs_names[adata.obs["identity"] == "B"][:20].tolist()
    lemur_raw = pd.DataFrame(
        {
            "name": [top_p1[0], top_p1[1], top_p1[0]],
            "neighborhood": [cells_a, cells_a, cells_b],
            "n_cells": [20, 20, 20],
            "lfc": [1.8, 1.4, 0.2],
            "adj_pval": [1e-4, 2e-3, 0.6],
            "did_lfc": [1.1, 0.1, 0.05],
            "did_adj_pval": [0.005, 0.4, 0.9],
        }
    )
    adapted = bl.tl.adapt_lemur(lemur_raw, cell_identities=adata.obs["identity"])
    assert {"identity", "gene", "log2fc", "fdr", "frac_nhoods_de", "localized_did_de"}.issubset(
        adapted.columns
    )
    row_a0 = adapted[(adapted["identity"] == "A") & (adapted["gene"] == top_p1[0])].iloc[0]
    assert bool(row_a0["localized_did_de"]) is True
    assert bool(row_a0["uniform_de"]) is False

    res.bridge_with(lemur=lemur_raw, cell_identities=adata.obs["identity"])
    assert res.bridge is not None
    assert res.milo_bridge is not None
    assert len(res.milo_bridge) > 0

    co = bl.coexpression(
        adata,
        list(adata.var_names[:6]),
        "donor",
        "identity",
        stratum_key="stratum",
        n_permutations=19,
        seed=0,
    )
    if importlib.util.find_spec("matplotlib") is not None:
        written = res.plot(tmp_path / "figs", formats=("png",), coexpression=co)
        assert any(p.name == "coexpression.png" for p in written)
