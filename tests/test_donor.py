"""Tests for donor moments, normalisation, covariance estimation, and programme discovery."""

from __future__ import annotations

import anndata as ad
import numpy as np
from scipy import sparse

import braidlet as bl
from braidlet.donor import (
    _top_eigh,
    _within_cell_covariance,
    discover,
    discover_programmes,
    donor_moments,
    pooled_size_factors,
    technical_genes,
)


def test_species_aware_technical_genes():
    human = np.array(["RPS27", "RPLP0", "MT-CO1", "HBB", "MALAT1", "XIST", "FOS", "CD3D"])
    hf = technical_genes(human, species="auto")
    assert list(hf) == [
        "ribosomal",
        "ribosomal",
        "mitochondrial",
        "haemoglobin",
        "nuclear_lncrna",
        "sex",
        "immediate_early",
        "",
    ]

    mouse = np.array(["Rps27", "Rplp0", "mt-Co1", "Hbb-bs", "Malat1", "Xist", "Fos", "Cd3d"])
    mf = technical_genes(mouse, species="auto")
    assert list(mf) == [
        "ribosomal",
        "ribosomal",
        "mitochondrial",
        "haemoglobin",
        "nuclear_lncrna",
        "sex",
        "immediate_early",
        "",
    ]


def test_discover_programmes_stores_reference_and_warns_zero_tech():
    adata = bl.simulate("amplify", n_donors=16, cells_per_donor=60, seed=2)
    found = discover_programmes(
        adata.X,
        adata.var_names,
        adata.obs["donor"].to_numpy(),
        adata.obs["identity"].to_numpy(),
        n_programmes=2,
        n_genes=100,
        seed=0,
    )
    assert found.programmes.reference is not None
    assert len(found.programmes.reference) == adata.shape[1]
    assert len(found.diagnostics["crossfit_score_corr"]) == 2
    assert any("matched 0 genes" in w for w in found.diagnostics["warnings"])

    s = found.programmes.score(adata.X[:50], adata.var_names)
    assert s.shape == (50, 2)
    assert np.isfinite(s).all()


def test_sparse_within_cell_covariance_matches_dense_reference():
    adata = bl.simulate("amplify", n_donors=12, cells_per_donor=60, seed=5)
    mom = donor_moments(
        adata.X,
        adata.obs["donor"],
        adata.obs["identity"],
        gene_names=adata.var_names,
        sample_cells=500,
        seed=5,
    )
    cols = np.arange(min(40, len(mom.genes)))
    scale = np.linspace(0.5, 2.0, len(cols))
    fast = _within_cell_covariance(mom, cols, scale)

    means = mom.means()[:, :, cols]
    h = mom.sample[:, cols].toarray().astype(np.float64)
    h -= means[mom.sample_donor, mom.sample_identity]
    h /= scale
    ref = np.zeros((len(mom.identities), len(cols), len(cols)))
    for k in range(len(mom.identities)):
        rows = mom.sample_identity == k
        if rows.sum() > 2:
            xk = h[rows]
            ref[k] = xk.T @ xk / (rows.sum() - 1)
    assert np.allclose(fast, ref, atol=1e-12, rtol=1e-12)


def test_top_eigh_fft_size_factors_backed_moments_and_normalisation(tmp_path):
    rng = np.random.default_rng(3)
    a = rng.normal(size=(30, 300))
    cov = a.T @ a / 30.0
    vals, _ = _top_eigh(cov, 10)
    vals_ref, _ = np.linalg.eigh(cov)
    np.testing.assert_allclose(vals, vals_ref[::-1][:10], rtol=1e-8, atol=1e-8)

    z_vals, _ = _top_eigh(np.zeros((300, 300)), 5)
    assert z_vals.shape[0] == 300 and np.allclose(z_vals, 0.0)

    adata = bl.simulate("two_group", n_donors=12, cells_per_donor=40, seed=1)
    x_csr = adata.X.tolil()
    x_csr[0, :] = 0
    x_csr = x_csr.tocsr()
    ref = np.asarray(x_csr.sum(axis=0)).ravel() / float(x_csr.sum())
    tots = np.asarray(x_csr.sum(axis=1)).ravel()
    med = float(np.median(tots[tots > 0]))
    sf = pooled_size_factors(x_csr, adata.obs["identity"].to_numpy(), ref, med, seed=0)
    assert (sf > 0).all() and np.isfinite(sf).all()
    assert sf[0] == 1.0

    found = discover_programmes(
        adata.X,
        adata.var_names,
        adata.obs["donor"].to_numpy(),
        adata.obs["identity"].to_numpy(),
        size_factors="library",
        n_programmes=1,
        n_genes=80,
        species="none",
        seed=0,
    )
    assert found.diagnostics["normalisation"] == "library"
    assert found.programmes.diagnostics["normalisation"] == "library"

    big_x = sparse.csr_matrix(rng.poisson(2.0, size=(360, 320)).astype(np.int32))
    big_d = np.repeat([f"D{i:02d}" for i in range(12)], 30)
    big_k = np.tile(["A", "B", "C"], 120)
    big_g = np.array([f"G{i:03d}" for i in range(320)])
    mom = donor_moments(big_x, big_d, big_k, gene_names=big_g, seed=0)
    prog = discover(mom, 2, big_g, min_cells=2)
    if prog.eigenvalues[-1] > 0 and len(prog.eigenvalues) < len(big_g):
        assert prog.diagnostics["positive_eigenvalues"] is None
        assert prog.diagnostics["positive_eigenvalues_min"] == len(prog.eigenvalues)
    else:
        assert isinstance(prog.diagnostics["positive_eigenvalues"], int)

    h5 = tmp_path / "b.h5ad"
    adata.write_h5ad(h5)
    backed = ad.read_h5ad(h5, backed="r")
    try:
        mom_b = donor_moments(
            backed.X,
            backed.obs["donor"].to_numpy(),
            backed.obs["identity"].to_numpy(),
            gene_names=backed.var_names,
            seed=0,
        )
        assert mom_b.counts.sum() == adata.shape[0]
        de_b = bl.pseudobulk_de(
            backed, "donor", "identity", group_key="stratum", min_counts=1, min_donors=3
        )
        assert len(de_b) > 0
    finally:
        backed.file.close()


def test_programmes_save_load_obsm_gmt_library_and_backed_scran(tmp_path):
    adata = bl.simulate("two_group", n_donors=24, cells_per_donor=60, seed=5)
    d_uniq = sorted(adata.obs["donor"].astype(str).unique())
    subj_map = {d: f"S{i // 2:02d}" for i, d in enumerate(d_uniq)}
    adata.obs["subject"] = adata.obs["donor"].astype(str).map(subj_map)
    adata.var["symbol"] = adata.var_names.astype(str)

    res = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        subject_key="subject",
        gene_symbol_col="symbol",
        size_factors="library",
        n_programmes=2,
        species="none",
        n_permutations=19,
        seed=5,
    )
    assert res.diagnostics["clustered_jackknife"] is True
    assert res.programmes is not None
    out_dir = tmp_path / "run_out"
    res.write(out_dir)
    assert (out_dir / "programmes.npz").exists()

    loaded = bl.DonorProgrammes.load(out_dir / "programmes.npz")
    s1 = res.programmes.score(adata.X, adata.var_names)
    s2 = loaded.score(adata.X, adata.var_names)
    np.testing.assert_allclose(s1, s2, rtol=1e-12, atol=1e-12)

    adata.obsm["ext_scores"] = s1
    res_ext = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        scores_obsm="ext_scores",
        n_permutations=19,
        seed=5,
    )
    assert res_ext.diagnostics["discovery"]["mode"] == "external_obsm"

    gmt = tmp_path / "sets.gmt"
    gnames = adata.var_names.astype(str).tolist()
    gmt.write_text("SET1\tdesc\t" + "\t".join(gnames[:10]) + "\n", encoding="utf-8")
    res_gmt = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        gene_sets=gmt,
        n_permutations=19,
        seed=5,
    )
    assert res_gmt.diagnostics["discovery"]["mode"] == "gene_sets"
    assert list(res_gmt.components["programme"].unique()) == ["SET1"]

    h5_path = tmp_path / "backed.h5ad"
    adata.write_h5ad(h5_path)
    backed = ad.read_h5ad(h5_path, backed="r")
    try:
        res_lib = bl.analyse(
            backed,
            donor_key="donor",
            stratum_key="stratum",
            identity_key="identity",
            size_factors="library",
            n_programmes=1,
            species="none",
            n_permutations=19,
            seed=5,
        )
        assert np.isfinite(res_lib.components["observed"]).all()

        res_scran = bl.analyse(
            backed,
            donor_key="donor",
            identity_key="identity",
            size_factors="scran",
            n_programmes=2,
            n_genes=60,
            n_permutations=19,
            seed=9,
        )
        assert res_scran.diagnostics["status"] == "ok"
        assert res_scran.diagnostics["discovery"]["normalisation"] == "scran"
        assert len(res_scran.components) == 2
    finally:
        backed.file.close()
