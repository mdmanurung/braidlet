"""Monte Carlo calibration and Tier A statistical regression tests."""

from __future__ import annotations

import importlib.util

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import braidlet as bl
from braidlet._contrast import contrast_tables
from braidlet.donor import DonorProgrammes, discover_programmes


def test_contrast_marginal_null_wild_bootstrap_calibration():
    """Marginal-null bootstrap stays calibrated on composition/indirect_ref under localized DE."""
    rng = np.random.default_rng(101)
    n_reps, d_n, k_n = 60, 28, 5
    half = d_n // 2
    donors = np.array([f"D{i:02d}" for i in range(d_n)])
    idents = np.array([f"K{k}" for k in range(k_n)])
    groups = pd.Series(["ctrl"] * half + ["case"] * (d_n - half), index=donors)
    base_p = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    base_m = np.array([2.0, 0.5, -1.0, 1.2, -0.4])
    de_vec = np.array([3.5, 0.0, 0.0, 0.0, 0.0])

    comp_ps, ind_ps, act_ps, dir_ps = [], [], [], []
    for rep in range(n_reps):
        n = np.zeros((d_n, k_n), dtype=np.float64)
        m = np.zeros((d_n, k_n, 1), dtype=np.float64)
        mv = np.zeros((d_n, k_n, 1), dtype=np.float64)
        for d in range(d_n):
            pi_d = rng.dirichlet(35.0 * base_p)
            cnt = np.maximum(rng.multinomial(300, pi_d), 3)
            n[d] = cnt
            mu = base_m + (de_vec if d >= half else 0.0)
            m[d, :, 0] = mu + rng.normal(0.0, 0.35, k_n) + rng.normal(0.0, 0.6 / np.sqrt(cnt))
            mv[d, :, 0] = 0.36 / cnt
        res = contrast_tables(
            donors,
            idents,
            n,
            m,
            groups,
            m_var=mv,
            names=["P1"],
            n_permutations=99,
            seed=rep,
        )
        row = res.split.iloc[0]
        assert np.isclose(row["total"] + row["pairing_cov_shift"], row["bulk_shift"], atol=1e-12)
        comp_ps.append(float(row["composition_p"]))
        ind_ps.append(float(row["indirect_ref_p"]))
        act_ps.append(float(row["activity_p"]))
        dir_ps.append(float(row["direct_ref_p"]))

    # Localized DE must not collapse indirect_ref/composition p-values or inflate FPR.
    assert 0.0 <= np.mean(np.array(comp_ps) < 0.05) <= 0.14
    assert 0.0 <= np.mean(np.array(ind_ps) < 0.05) <= 0.14
    assert 0.30 <= np.mean(ind_ps) <= 0.70
    assert np.mean(np.array(act_ps) < 0.05) >= 0.95
    assert np.mean(np.array(dir_ps) < 0.05) >= 0.95


def test_contrast_pairing_cov_shift_recovers_pure_coupling_change():
    """Pure within-group pairing flip shows up in pairing_cov_shift while closing bulk_shift."""
    rng = np.random.default_rng(202)
    d_g = 40
    donors = np.array([f"D{i:03d}" for i in range(2 * d_g)])
    idents = np.array(["A", "B", "C"])
    groups = pd.Series(["ctrl"] * d_g + ["case"] * d_g, index=donors)

    p0 = rng.dirichlet([8.0, 8.0, 8.0], size=d_g)
    p1 = rng.dirichlet([8.0, 8.0, 8.0], size=d_g)
    p = np.vstack([p0, p1])
    n = np.maximum(np.round(p * 300.0), 5.0)
    p = n / n.sum(axis=1, keepdims=True)

    base = np.array([1.0, 0.5, 0.2])
    m0 = base[None, :] + rng.normal(0.0, 0.15, size=(d_g, 3))
    pc1 = p[d_g:] - p[d_g:].mean(axis=0, keepdims=True)
    m1 = base[None, :] + 4.0 * pc1 + rng.normal(0.0, 0.15, size=(d_g, 3))
    m = np.vstack([m0, m1])[:, :, None]

    res = contrast_tables(
        donors,
        idents,
        n,
        m,
        groups,
        reference="ctrl",
        names=["P1"],
        precision_weights=False,
        n_permutations=49,
        seed=0,
    )
    row = res.split.iloc[0]
    assert np.isclose(row["total"] + row["pairing_cov_shift"], row["bulk_shift"], atol=1e-12)
    assert row["pairing_cov_shift"] > 0.04
    assert abs(row["total"]) < 0.03


def test_coexpression_depth_residualization_bounds_and_guard():
    """Depth adjustment eliminates depth-driven r_A FPs and enforces |r_obs| <= 1."""
    rng = np.random.default_rng(303)
    d_n, k_n, g_n = 36, 4, 14
    donor_depth = rng.lognormal(0.0, 0.65, size=d_n)
    base_rates = rng.uniform(0.5, 3.0, size=(k_n, g_n))
    rows_x, dons, ids = [], [], []
    for d in range(d_n):
        pi_d = rng.dirichlet([12.0, 12.0, 12.0, 12.0])
        cnt = np.maximum(rng.multinomial(160, pi_d), 5)
        for k in range(k_n):
            cell_d = donor_depth[d] * rng.lognormal(0.0, 0.25, size=cnt[k])
            rows_x.append(rng.poisson(cell_d[:, None] * base_rates[k][None, :]))
            dons.extend([f"D{d:02d}"] * cnt[k])
            ids.extend([f"K{k}"] * cnt[k])
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.vstack(rows_x)),
        obs=pd.DataFrame(
            {"donor": dons, "identity": ids},
            index=[f"c{i}" for i in range(len(dons))],
        ),
        var=pd.DataFrame(index=[f"G{g:02d}" for g in range(g_n)]),
    )

    co_unadj = bl.coexpression(
        adata,
        list(adata.var_names),
        donor_key="donor",
        identity_key="identity",
        adjust_depth=False,
        n_permutations=0,
        seed=0,
    )
    co_adj = bl.coexpression(
        adata,
        list(adata.var_names),
        donor_key="donor",
        identity_key="identity",
        adjust_depth=True,
        n_permutations=0,
        seed=0,
    )
    assert co_adj.diagnostics["adjust_depth"] is True
    assert float((co_unadj.pairs["r_A_fdr"] < 0.05).mean()) > 0.50
    assert float((co_adj.pairs["r_A_fdr"] < 0.05).mean()) == 0.0

    fin_o = co_adj.pairs["r_obs"].dropna()
    assert (fin_o.abs() <= 1.0 + 1e-12).all()
    fin = np.isfinite(co_adj.pairs["r_obs"])
    assert np.allclose(
        co_adj.pairs.loc[fin, ["r_C", "r_A", "r_I", "r_Delta"]].sum(axis=1),
        co_adj.pairs.loc[fin, "r_obs"],
        atol=1e-12,
    )

    with pytest.raises(ValueError, match="max_features"):
        bl.coexpression(
            adata,
            list(adata.var_names),
            donor_key="donor",
            identity_key="identity",
            max_features=5,
            n_permutations=0,
        )


def test_coexpression_batch_pool_covariance_jackknife_and_eb_batch_sensitivity():
    """Covariance-pooled batch jackknife and EB-aware batch_sensitivity both work on sparse data."""
    rng = np.random.default_rng(404)
    rows_x, dons, ids, bats = [], [], [], []
    for b in range(2):
        scale_b = 0.5 if b == 0 else 2.0
        for d in range(10):
            did = f"B{b}_D{d:02d}"
            pi_d = rng.dirichlet([10.0, 10.0, 10.0])
            cnt = np.maximum(rng.multinomial(120, pi_d), 4)
            z = rng.normal(0.0, scale_b, size=3)
            for k in range(3):
                g0 = 2.0 + z[k] + rng.normal(0.0, 0.5 * scale_b) + rng.normal(0.0, 0.4, cnt[k])
                g1 = 2.0 + z[k] + rng.normal(0.0, 0.5 * scale_b) + rng.normal(0.0, 0.4, cnt[k])
                g2 = 2.0 + rng.normal(0.0, 0.6 * scale_b) + rng.normal(0.0, 0.4, cnt[k])
                rows_x.append(np.column_stack([g0, g1, g2]))
                dons.extend([did] * cnt[k])
                ids.extend([f"K{k}"] * cnt[k])
                bats.extend([f"B{b}"] * cnt[k])
    ad_b = ad.AnnData(
        X=np.vstack(rows_x),
        obs=pd.DataFrame(
            {"donor": dons, "identity": ids, "batch": bats},
            index=[f"c{i}" for i in range(len(dons))],
        ),
        var=pd.DataFrame(index=["G0", "G1", "G2"]),
    )
    co = bl.coexpression(
        ad_b,
        ["G0", "G1", "G2"],
        donor_key="donor",
        identity_key="identity",
        batch_key="batch",
        batch_mode="pool",
        normalized=True,
        n_permutations=0,
        seed=0,
    )
    fin = np.isfinite(co.pairs["r_obs"])
    assert fin.all()
    assert (co.pairs["r_obs"].abs() <= 1.0 + 1e-12).all()
    assert np.isfinite(co.pairs["r_A_se"]).all() and (co.pairs["r_A_se"] > 0).all()
    assert np.allclose(
        co.pairs[["r_C", "r_A", "r_I", "r_Delta"]].sum(axis=1),
        co.pairs["r_obs"],
        atol=1e-12,
    )

    # Sparse cohort with 0% complete-case donors + batch shift -> EB batch_sensitivity must fire.
    rows_s, d_s, id_s, b_s = [], [], [], []
    for b in range(2):
        for d in range(12):
            did = f"S{b}_{d:02d}"
            # Guarantee every donor misses at least one rare identity (0% complete-case retention).
            cnt = [40, 40, 0 if d % 2 == 0 else 10, 10 if d % 2 == 0 else 0]
            # Batch 1 shifts both fraction of K0 and activity of K0 (batch-confounded Delta).
            if b == 1:
                cnt[0] += 35
            for k, ck in enumerate(cnt):
                if ck == 0:
                    continue
                mu = (2.0 if k == 0 else 0.5) + (2.5 if (b == 1 and k == 0) else 0.0)
                rows_s.append(rng.normal(mu, 0.3, size=(ck, 1)))
                d_s.extend([did] * ck)
                id_s.extend([f"K{k}"] * ck)
                b_s.extend([f"B{b}"] * ck)
    scores_s = np.vstack(rows_s)
    res_eb = bl.estimate(
        scores_s,
        np.array(d_s),
        np.array(id_s),
        batches=np.array(b_s),
        names=["P1"],
        eb_shrink=True,
        min_donors=5,
        n_permutations=19,
        seed=0,
    )
    assert res_eb.batch_sensitivity is not None and len(res_eb.batch_sensitivity) == 1
    assert bool(res_eb.batch_sensitivity["batch_flag"].iloc[0]) is True
    assert "eb_delta_attenuation" in res_eb.components.columns
    att = float(res_eb.components["eb_delta_attenuation"].iloc[0])
    assert 0.0 < att <= 1.0
    assert {"comp_term", "act_term"}.issubset(res_eb.donors.columns)
    if importlib.util.find_spec("matplotlib") is not None:
        fig, src = bl.pl.pairing(res_eb)
        assert len(src["donors"]) == 24
        import matplotlib.pyplot as plt

        plt.close(fig)


def test_backed_programmes_score_uses_scran_and_strict_crossfit(tmp_path):
    """Saved scran DonorProgrammes scores backed h5ad with scran (not library) and strict OOF."""
    adata = bl.simulate("amplify", n_donors=20, cells_per_donor=80, seed=7)
    disc = discover_programmes(
        adata.X,
        adata.var_names.to_numpy(),
        adata.obs["donor"].to_numpy(),
        adata.obs["identity"].to_numpy(),
        n_programmes=2,
        n_genes=100,
        size_factors="scran",
        crossfit=True,
        seed=7,
    )
    # Cross-fit scores should NOT be clamped to identical per-identity means as full-fit scores.
    full_scores = disc.programmes.score(
        adata.X,
        adata.var_names.to_numpy(),
        identities=adata.obs["identity"].to_numpy(),
    )
    max_diff = max(
        float(
            np.abs(
                disc.scores[adata.obs["identity"] == k].mean(0)
                - full_scores[adata.obs["identity"] == k].mean(0)
            ).max()
        )
        for k in adata.obs["identity"].unique()
    )
    assert max_diff > 1e-6

    npz_path = disc.programmes.save(tmp_path / "prog.npz")
    loaded = DonorProgrammes.load(npz_path)
    h5_path = tmp_path / "backed.h5ad"
    adata.write_h5ad(h5_path)
    backed = ad.read_h5ad(h5_path, backed="r")
    try:
        s_mem = loaded.score(
            adata.X, adata.var_names.to_numpy(), identities=adata.obs["identity"].to_numpy()
        )
        s_bck = loaded.score(
            backed.X, backed.var_names.to_numpy(), identities=backed.obs["identity"].to_numpy()
        )
    finally:
        backed.file.close()
    assert np.allclose(s_mem, s_bck, atol=1e-10)
