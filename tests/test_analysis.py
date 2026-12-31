"""End-to-end tests for analyse, estimate, EB shrinkage, batch sensitivity, and public API."""

from __future__ import annotations

import importlib.util
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

import braidlet as bl


def test_lazy_imports_for_package_and_cli():
    has_mpl = importlib.util.find_spec("matplotlib") is not None
    pl_check = "assert hasattr(braidlet, 'pl')" if has_mpl else "assert 'pl' in braidlet.__all__"
    for code in (
        f"import sys, braidlet; assert 'matplotlib' not in sys.modules; {pl_check}",
        "import sys, braidlet.cli; assert 'numpy' not in sys.modules "
        "and 'anndata' not in sys.modules",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, proc.stderr


def test_analyse_two_group_with_batch_and_contrast(tmp_path):
    adata = bl.simulate("two_group", n_donors=24, cells_per_donor=90, seed=3)
    res = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        batch_key="batch",
        covariate_keys=["batch"],
        n_programmes=2,
        n_genes=100,
        store=True,
        seed=0,
    )
    assert "braidlet_identity" in adata.obs
    assert "braidlet_scores" in adata.obsm
    assert res.batch_sensitivity is not None and len(res.batch_sensitivity) > 0
    assert res.contrast is not None
    assert {"composition_share", "composition_se", "delta_share_low"}.issubset(
        res.components.columns
    )

    out_dir = tmp_path / "run_out"
    res.write(out_dir)
    for rel in (
        "components.csv",
        "batch_sensitivity.csv",
        "contrast/contrast_split.csv",
        "diagnostics.json",
    ):
        assert (out_dir / rel).exists()


def test_estimate_batch_sensitivity_and_regime_orthogonality():
    rng = np.random.default_rng(14)
    d = 24
    donors = np.repeat([f"D{i:02d}" for i in range(d)], 30)
    identities = np.tile(["A", "B", "C"], d * 10)
    batches = np.repeat(["B0" if i < d // 2 else "B1" for i in range(d)], 30)
    scores = rng.normal(0.0, 0.2, size=(len(donors), 1))
    scores[(batches == "B1") & (identities == "A"), 0] += 3.0
    res_est = bl.estimate(scores, donors, identities, batches=batches)
    assert res_est.batch_sensitivity is not None
    assert res_est.diagnostics["batch_stratified"] is True

    adata = bl.simulate("two_group", n_donors=32, cells_per_donor=80, seed=7)
    res = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        batch_key="batch",
        covariate_keys=["batch"],
        n_programmes=2,
        species="none",
        n_permutations=49,
        seed=7,
    )
    assert {"delta_perm_p", "delta_vs_perm"}.issubset(res.components.columns)
    sp = res.contrast.split[res.contrast.split["resolution"] == "identity"]
    np.testing.assert_allclose(sp["composition"] + sp["activity"], sp["total"], atol=1e-10)

    da = bl.differential_abundance(adata, "donor", "identity", "stratum", covariates=["batch"])
    bridge = bl.tl.bridge_interpretation(res, da_df=da)
    assert "batch_attenuated" not in set(bridge.summary["regime"])
    for prog, sub in bridge.identity_da_bridge.groupby("programme"):
        sp_val = float(sp.loc[sp["programme"] == prog, "composition"].iloc[0])
        assert np.isclose(sub["shapley_composition_contrib"].sum(), sp_val, atol=1e-10)


def test_rare_identity_strategies_three_group_contrast_and_raw_count_guard():
    adata = bl.simulate("two_group", n_donors=30, cells_per_donor=80, seed=3)
    ident = adata.obs["identity"].astype(str).to_numpy()
    donors = adata.obs["donor"].astype(str).to_numpy()
    first_two = np.unique(donors)[:2]
    rare_mask = np.isin(donors, first_two) & (ident == ident[0])
    ident[rare_mask] = "RareType"
    adata.obs["identity_rare"] = ident

    st = adata.obs["stratum"].astype(str).to_numpy()
    st[donors == np.unique(donors)[-1]] = "ThirdGroup"
    adata.obs["stratum3"] = st

    res = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum3",
        identity_key="identity_rare",
        rare_identity_strategy="collapse_other",
        min_donor_frac=0.5,
        contrast_groups=("control", "case"),
        n_programmes=1,
        species="none",
        n_permutations=19,
        seed=3,
    )
    assert "RareType" in res.diagnostics["rare_identities"]["rare_identities"]
    assert res.contrast is not None
    assert set(res.contrast.diagnostics["groups"].keys()) == {"control", "case"}

    bad = adata.copy()
    bad.X = np.log1p(bad.X.toarray() if hasattr(bad.X, "toarray") else bad.X)
    with pytest.raises(ValueError, match="log-normalised"):
        bl.analyse(
            bad,
            donor_key="donor",
            stratum_key="stratum",
            identity_key="identity",
            n_programmes=1,
            species="none",
        )


def test_eb_shrink_retains_all_donors_without_cross_stratum_leakage():
    rng = np.random.default_rng(11)
    n_d = 30
    donors, idents, strata, scores = [], [], [], []
    for i in range(n_d):
        is_case = i >= 15
        strat = "case" if is_case else "control"
        c_d = 15 if is_case else (0 if i < 12 else 4)
        cnts = [40, 35, 25, c_d]
        base_m = [1.0, 0.8, 0.6, 5.0 if is_case else 1.0]
        for k, (nm, nk) in enumerate(zip(["A", "B", "C", "D_rare"], cnts, strict=True)):
            if nk == 0:
                continue
            donors.extend([f"D{i:02d}"] * nk)
            idents.extend([nm] * nk)
            strata.extend([strat] * nk)
            scores.extend(rng.normal(base_m[k], 0.25, size=nk))

    scores_2d = np.asarray(scores)[:, None]
    res_drop = bl.estimate(scores_2d, donors, idents, strata=strata, min_donors=5, n_permutations=0)
    res_eb = bl.estimate(
        scores_2d,
        donors,
        idents,
        strata=strata,
        min_donors=5,
        eb_shrink=True,
        n_permutations=49,
        seed=0,
    )
    assert "control" not in set(res_drop.components["stratum"])
    assert res_eb.diagnostics["retained"] == n_d
    assert res_eb.diagnostics["support_mode"] == "eb_shrunk"
    assert set(res_eb.components["stratum"]) == {"case", "control"}
    for _, row in res_eb.components.iterrows():
        v_sum = row["composition"] + row["activity"] + row["interaction"] + row["delta"]
        assert np.isclose(row["observed"], v_sum, atol=1e-12)
    ctrl_obs = res_eb.donors.loc[res_eb.donors["stratum"] == "control", "observed"].mean()
    assert ctrl_obs < 1.3

    x_cnt = sparse.csr_matrix(rng.poisson(2.0, size=(len(donors), 20)).astype(np.int32))
    ad_rare = AnnData(
        x_cnt,
        obs=pd.DataFrame(
            {"donor": donors, "identity": idents, "stratum": strata},
            index=[f"c{i}" for i in range(len(donors))],
        ),
        var=pd.DataFrame(index=[f"G{g}" for g in range(20)]),
    )
    res_a = bl.analyse(
        ad_rare,
        "donor",
        identity_key="identity",
        stratum_key="stratum",
        gene_sets={"S1": ["G0", "G1", "G2"], "S2": ["G3", "G4", "G5"]},
        rare_identity_strategy="shrink",
        n_permutations=29,
        seed=0,
    )
    assert res_a.diagnostics["retained"] == n_d
    assert res_a.diagnostics["support_mode"] == "eb_shrunk"


def test_unsupervised_rare_identity_shrink_structural_zeros():
    adata = bl.simulate("two_group", n_donors=18, cells_per_donor=80, seed=3)
    rng = np.random.default_rng(3)
    donors = adata.obs["donor"].astype(str).to_numpy()
    orig_id = adata.obs["identity"].astype(str).to_numpy()
    uniq_d = np.unique(donors)
    new_id = orig_id.copy()
    for i, d_id in enumerate(uniq_d):
        mask_d = donors == d_id
        avail = [f"Sub{k}" for k in range(6) if k != (i % 6)]
        new_id[mask_d] = rng.choice(avail, size=int(mask_d.sum()))
    adata.obs["fine_sub"] = pd.Categorical(new_id)

    res = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="fine_sub",
        rare_identity_strategy="shrink",
        n_programmes=2,
        n_genes=80,
        n_permutations=29,
        seed=3,
    )
    assert res.diagnostics["support_mode"] == "eb_shrunk"
    assert res.diagnostics["retained"] == len(uniq_d)
    assert len(res.components) == 4
    assert (
        (res.components[["observed", "composition", "activity", "interaction"]] >= -1e-10)
        .all()
        .all()
    )
    assert res.contrast is not None and not res.contrast.split.empty


def test_subject_floor_and_subject_key_baselines():
    rng = np.random.default_rng(7)
    donors = np.repeat([f"S{i}" for i in range(6)], 30)
    subjects = np.repeat(["U0", "U0", "U0", "U1", "U1", "U1"], 30)
    identities = np.tile(["A", "B", "C"], 60)
    scores = rng.normal(size=(180, 1))
    est = bl.estimate(scores, donors, identities, subjects=subjects, min_donors=3, n_permutations=0)
    assert est.diagnostics["status"] == "unsupported"
    assert len(est.components) == 0
    assert "delta_perm_p" not in est.components.columns

    adata = bl.simulate("longitudinal", n_donors=24, cells_per_donor=60, seed=2)
    ident = adata.obs["identity"].astype(str).to_numpy()
    samps = adata.obs["sample"].astype(str).to_numpy()
    rare_mask = np.isin(samps, np.unique(samps)[:2]) & (ident == "C")
    ident[rare_mask] = "Tiny"
    adata.obs["id_rare"] = ident
    res = bl.analyse(
        adata,
        donor_key="sample",
        subject_key="donor",
        stratum_key="stratum",
        identity_key="id_rare",
        rare_identity_strategy="collapse_other",
        min_donor_frac=0.5,
        n_programmes=1,
        species="none",
        baselines=True,
        n_permutations=19,
        seed=2,
    )
    assert res.de is not None and "Tiny" not in set(res.de["identity"])
    assert res.da is not None and "Tiny" not in set(res.da["identity"])


def test_public_api_exports_summary_nan_padded_store_and_normalized(tmp_path):
    assert len(bl.__all__) == 15
    assert not hasattr(bl, "decompose")
    assert not hasattr(bl, "plot_all")
    assert hasattr(bl.tl, "decompose")
    if importlib.util.find_spec("matplotlib") is not None:
        assert bl.pl.decomposition is bl.pl.plot_decomposition

    adata = bl.simulate("two_group", n_donors=20, cells_per_donor=80, seed=19)
    id_vals = adata.obs["identity"].astype(str).to_numpy()
    id_vals[:5] = "UltraRare"
    adata.obs["identity_rare"] = pd.Categorical(id_vals)

    res = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity_rare",
        batch_key="batch",
        covariate_keys=["batch"],
        rare_identity_strategy="drop_identities",
        n_programmes=2,
        n_genes=60,
        n_permutations=0,
        store=True,
        key_added="sc_custom",
        seed=19,
    )
    assert res.contrast is not None
    assert res.contrast.diagnostics["n_permutations"] == 0
    assert {"sc_custom_identity"}.issubset(adata.obs.columns)
    assert "sc_custom_scores" in adata.obsm and "sc_custom" in adata.uns
    assert np.isnan(adata.obsm["sc_custom_scores"][:5]).all()
    assert np.isfinite(adata.obsm["sc_custom_scores"][5:]).all()

    summ = res.summary()
    for col in (
        "top_genes",
        "reproducibility",
        "technical_flag",
        "batch_flag",
        "contrast_bulk_shift",
        "contrast_pairing_cov_shift",
        "direct_ref",
        "indirect_ref",
        "interaction_shift",
        "interaction_share",
        "total_fdr",
        "regime",
    ):
        assert col in summ.columns

    top_g = str(res.genes.iloc[0]["gene"])
    dreamlet = pd.DataFrame({"assay": ["A"], "ID": [top_g], "logFC": [1.5], "adj.P.Val": [0.01]})
    crumblr = pd.DataFrame(
        {"cell_type": ["A", "B"], "logFC": [0.3, -0.3], "adj.P.Val": [0.02, 0.2]}
    )
    milo_obs = pd.DataFrame(
        {
            "nhood_annotation": ["A", "A", "B"],
            "logFC": [1.8, -1.5, 0.1],
            "SpatialFDR": [0.01, 0.02, 0.8],
        }
    )
    res.bridge_with(de=dreamlet, da=crumblr, milo_da=milo_obs)
    assert res.bridge is not None and res.milo_bridge is not None
    out = tmp_path / "unified_bridge"
    res.write(out)
    assert (out / "baselines" / "milo_bridge.csv").exists()

    norm_a = bl.simulate("amplify", n_donors=12, cells_per_donor=60, seed=19)
    norm_a.X = sparse.csr_matrix(np.log1p(norm_a.X.toarray().astype(np.float64)))
    gsets = {"S1": list(norm_a.var_names[:5]), "S2": list(norm_a.var_names[5:10])}
    res_gs = bl.analyse(
        norm_a,
        donor_key="donor",
        identity_key="identity",
        gene_sets=gsets,
        normalized=True,
        n_permutations=19,
    )
    assert res_gs.diagnostics["discovery"]["normalized"] is True
