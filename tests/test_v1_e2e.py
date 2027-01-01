"""End-to-end tests for braidlet v1.0.0 workflows, CLI, offline bundles, and messy ontologies."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import braidlet as bl


def _write_synthetic_h5ad(path: Path, gmt_path: Path, *, seed: int = 42) -> tuple[Path, Path]:
    """Create a 2-tier raw-count .h5ad with batch, continuous age, and a sparse subtype."""
    rng = np.random.default_rng(seed)
    n_donors = 24
    n_genes = 60
    gene_names = [f"G{i:02d}" for i in range(n_genes)]

    # 2-tier hierarchy with one rare myeloid subtype (cDC1) to exercise P::other pooling
    leaves = [
        ("Myeloid", "CD14_Mono"),
        ("Myeloid", "CD16_Mono"),
        ("Myeloid", "cDC1"),
        ("Myeloid", "ASDC"),
        ("T_cell", "CD4_T"),
        ("T_cell", "CD8_T"),
        ("NK", "NK"),  # self-parent!
    ]
    base_probs = np.array([0.26, 0.14, 0.015, 0.010, 0.25, 0.20, 0.125])
    base_probs /= base_probs.sum()

    rows_x = []
    obs_rows = []
    probs_list = []

    for d_i in range(n_donors):
        arm = "case" if d_i >= n_donors // 2 else "control"
        batch = f"B{d_i % 3}"
        age = float(30 + 2 * d_i + rng.normal(0.0, 2.0))
        donor_id = f"{d_i + 1:03d}"  # leading-zero string ID!
        b_eff = 0.25 * (d_i % 3 - 1)
        p_d = base_probs.copy()
        if arm == "case":
            p_d[0] *= 1.35
            p_d[4] *= 0.80
            p_d /= p_d.sum()
        n_cells_d = 90
        ct_counts = rng.multinomial(n_cells_d, p_d)
        # Ensure rare leaves are sparse in control arm so P::other activates cleanly
        if arm == "control" and d_i % 3 != 0:
            ct_counts[2] = 0
            ct_counts[3] = 0

        for k_i, ((l1, l2), cnt) in enumerate(zip(leaves, ct_counts, strict=True)):
            if cnt == 0:
                continue
            rate = np.full(n_genes, 1.5, dtype=np.float64)
            # Signature 1 (G00..G05): pan-lineage activation in case + age trend
            isg_shift = (1.6 if arm == "case" else 0.0) + 0.02 * (age - 50.0) + b_eff
            rate[0:6] *= np.exp(isg_shift)
            # Signature 2 (G06..G11): higher in Myeloid/NK + subtype shift in case
            if l1 in ("Myeloid", "NK"):
                rate[6:12] *= np.exp(0.9 + (0.5 if arm == "case" else 0.0))
            counts_blk = rng.poisson(rate[None, :], size=(int(cnt), n_genes)).astype(np.float32)
            # Ensure strictly positive cell library totals
            counts_blk[:, -1] = np.maximum(counts_blk[:, -1], 1.0)
            rows_x.append(sparse.csr_matrix(counts_blk))
            p_row = np.full((int(cnt), len(leaves)), 0.01 / (len(leaves) - 1), dtype=np.float64)
            p_row[:, k_i] = 0.99
            probs_list.append(p_row)
            for _ in range(int(cnt)):
                obs_rows.append(
                    {
                        "donor": donor_id,
                        "stratum": arm,
                        "batch": batch,
                        "age": age,
                        "lineage": l1,
                        "subtype": l2,
                        "conf": float(rng.uniform(0.75, 0.99)),
                    }
                )

    x_all = sparse.vstack(rows_x, format="csr")
    obs_df = pd.DataFrame(obs_rows)
    obs_df.index = [f"cell_{i}" for i in range(len(obs_df))]
    n_tot = len(obs_df)
    # Build simple symmetric kNN connectivity graph (2 neighbors per cell)
    idx_a = np.arange(n_tot, dtype=np.int32)
    idx_b = (idx_a + 1) % n_tot
    conn = sparse.csr_matrix(
        (np.ones(2 * n_tot, dtype=np.float32), (np.r_[idx_a, idx_b], np.r_[idx_b, idx_a])),
        shape=(n_tot, n_tot),
    )

    adata = ad.AnnData(
        X=x_all,
        obs=obs_df,
        var=pd.DataFrame(index=gene_names),
        obsm={"leaf_probs": np.vstack(probs_list)},
        obsp={"connectivities": conn},
    )
    adata.write_h5ad(path)

    gmt_lines = [
        "ISG_Sig\tna\t" + "\t".join(f"G{i:02d}" for i in range(6)),
        "Myelo_Sig\tna\t" + "\t".join(f"G{i:02d}" for i in range(6, 12)),
    ]
    gmt_path.write_text("\n".join(gmt_lines) + "\n")
    return path, gmt_path


def test_e2e_backed_detach_offline_telescoping_audit_bridge(tmp_path: Path) -> None:
    """Full lifecycle: backed='r' -> detach -> save/load -> variance/contrast/telescoping/bridge."""
    h5_path, gmt_path = _write_synthetic_h5ad(tmp_path / "cohort.h5ad", tmp_path / "sigs.gmt")

    m = bl.fit(
        h5_path,
        donor_key="donor",
        identity_key=["lineage", "subtype"],
        batch_key="batch",
        gene_sets=gmt_path,
        size_factors="library",
        chunk_size=512,
        audit_probs_obsm="leaf_probs",
        audit_connectivities_obsp="connectivities",
        audit_exposure="stratum",
        audit_ref="control",
    )

    # Extract-and-detach: deleting the source .h5ad must never affect downstream inference!
    h5_path.unlink()
    assert not h5_path.exists()
    assert m.n_donors == 24
    assert list(m.stats.sample_ids[:2]) == ["001", "002"]
    assert m.audit is not None
    assert not m.audit.nodes.empty

    # Offline persistence round-trip preserves leading-zero IDs, tree, and exact statistics
    save_dir = tmp_path / "saved_model"
    m.save(save_dir)
    assert (save_dir / "manifest.json").exists()
    m2 = bl.Braidlet.load(save_dir)
    assert list(m2.stats.sample_ids) == list(m.stats.sample_ids)
    assert m2.feature_names == ("ISG_Sig", "Myelo_Sig")

    # 1. Multi-tier variance with REML batch_mode='adjust' & exact tier conservation
    vdf = m2.variance(
        tier="all",
        batch_mode="adjust",
        n_permutations=29,
        max_exact_loo=0,
        n_delete_d_folds=0,
        seed=0,
    )
    assert set(vdf["tier"].unique()) == {"lineage", "subtype"}
    for feat, sub in vdf.groupby("feature"):
        assert abs(float(sub["observed"].iloc[0]) - float(sub["observed"].iloc[-1])) < 1e-11, feat
        assert np.isfinite(sub["v_obs_unadjusted"]).all()

    # 2. Binary contrast + exact bottom-up telescoping + non-destructive audit QC
    con = m2.contrast("stratum", ref="control", covariates=("batch",), n_permutations=49, seed=0)
    sp = con.donor_split
    assert (sp["excluded_fraction_mass"] < 1e-12).all()
    np.testing.assert_allclose(
        sp["total"],
        sp["direct_ref"] + sp["indirect_ref"] + sp["interaction_shift"],
        atol=1e-12,
    )
    isg_row = sp.loc[sp["feature"] == "ISG_Sig"].iloc[0]
    assert float(isg_row["activity"]) > 0.25
    assert float(isg_row["activity_p"]) < 0.05

    tele = m2.telescoping()
    assert not tele.empty
    assert float(tele["closure_residual"].abs().max()) < 1e-13
    tele_qc = bl.tl.annotate_telescoping_qc(tele, con.celltypes, m.audit)
    assert "telescoping_qc_status" in tele_qc.columns

    # 3. Continuous contrast + scale-invariant quotient-rule telescoping
    con_age = m2.contrast("age", covariates=("batch",), n_permutations=29, seed=0)
    assert (con_age.donor_split["excluded_fraction_mass"] < 1e-12).all()
    tele_age = m2.telescoping()
    assert float(tele_age["closure_residual"].abs().max()) < 1e-13

    # Restore binary contrast as active for bridge + plotting
    m2.contrast("stratum", ref="control", covariates=("batch",), n_permutations=19, seed=0)

    # 4. Ecosystem bridge across PyDESeq2 dict, unnamed-index crumblr, Milo, and LEMUR
    de_dict = {
        "CD14_Mono": pd.DataFrame(
            {"log2FoldChange": [1.8, 1.5, 0.1], "padj": [1e-4, 2e-3, 0.8]},
            index=["G00", "G01", "G50"],
        ),
        "CD4_T": pd.DataFrame(
            {"log2FoldChange": [1.4, -0.05], "padj": [5e-3, 0.9]},
            index=["G00", "G51"],
        ),
    }
    crumblr_df = pd.DataFrame(
        {"logFC": [0.45, -0.25, 0.05], "adj.P.Val": [0.01, 0.04, 0.7]},
        index=["CD14_Mono", "CD4_T", "NK"],
    )
    milo_df = pd.DataFrame(
        {
            "nhood_annotation": ["CD14_Mono", "CD14_Mono", "CD4_T", "CD4_T"],
            "logFC": [1.2, 0.8, -0.9, 0.7],
            "SpatialFDR": [0.02, 0.04, 0.03, 0.04],
        }
    )
    lemur_df = pd.DataFrame(
        {
            "cell_type": ["CD14_Mono", "CD4_T"],
            "gene": ["G00", "G01"],
            "lfc": [1.2, 0.9],
            "adj_pval": [0.01, 0.02],
            "did_lfc": [1.1, 0.9],
            "did_adj_pval": [0.01, 0.02],
        }
    )
    br = m2.bridge(de=de_dict, da=crumblr_df, milo=milo_df, lemur=lemur_df)
    assert not br.summary.empty
    assert not br.programme_de.empty
    assert not br.identity_da.empty
    assert br.milo_activity is not None and bool(
        br.milo_activity.loc[br.milo_activity["identity"] == "CD4_T", "milo_bidirectional"].iloc[0]
    )

    # 5. Headless Okabe-Ito plotting suite (when matplotlib optional extra is installed)
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return
    fig_dir = tmp_path / "e2e_figs"
    bl.pl.variance(m2, save=fig_dir / "variance")
    bl.pl.telescoping(m2, feature="ISG_Sig", save=fig_dir / "telescoping")
    bl.pl.pairing(m2, feature="ISG_Sig", save=fig_dir / "pairing")
    bl.pl.contrast(m2, save=fig_dir / "contrast")
    bl.pl.celltypes(m2, feature="ISG_Sig", save=fig_dir / "celltypes")
    bl.pl.bridge(m2, save=fig_dir / "bridge")
    for stem in ("variance", "telescoping", "pairing", "contrast", "celltypes", "bridge"):
        assert (fig_dir / f"{stem}.png").exists()
        assert (fig_dir / f"{stem}.pdf").exists()


def test_e2e_cli_demo_and_fit(tmp_path: Path) -> None:
    """Subprocess CLI E2E for both ``braidlet demo`` and ``braidlet fit``."""
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MPLCONFIGDIR": str(tmp_path / "mpl"),
    }

    # 1. braidlet demo --scenario hierarchical
    demo_out = tmp_path / "cli_demo"
    proc_demo = subprocess.run(
        [
            sys.executable,
            "-m",
            "braidlet.cli",
            "demo",
            "--scenario",
            "hierarchical",
            "--out",
            str(demo_out),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_demo.returncode == 0
    assert (demo_out / "variance.csv").exists()
    assert (demo_out / "contrast_split.csv").exists()
    assert (demo_out / "contrast_telescoping.csv").exists()
    assert (demo_out / "manifest.json").exists()
    assert (demo_out / "run.json").exists()

    # 2. braidlet fit on a real backed .h5ad + .gmt file
    h5_path, gmt_path = _write_synthetic_h5ad(
        tmp_path / "cli_in.h5ad", tmp_path / "cli_sigs.gmt", seed=7
    )
    fit_out = tmp_path / "cli_fit"
    proc_fit = subprocess.run(
        [
            sys.executable,
            "-m",
            "braidlet.cli",
            "fit",
            str(h5_path),
            "--donor",
            "donor",
            "--identity-key",
            "lineage",
            "subtype",
            "--gene-sets",
            str(gmt_path),
            "--size-factors",
            "library",
            "--batch-key",
            "batch",
            "--exposure",
            "stratum",
            "--contrast-groups",
            "control",
            "case",
            "--covariates",
            "batch",
            "--n-permutations",
            "29",
            "--out",
            str(fit_out),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_fit.returncode == 0
    assert (fit_out / "variance.csv").exists()
    assert (fit_out / "contrast_split.csv").exists()
    assert (fit_out / "contrast_telescoping.csv").exists()
    reloaded = bl.Braidlet.load(fit_out)
    assert reloaded.n_donors == 24
    assert reloaded.feature_names == ("ISG_Sig", "Myelo_Sig")


def test_e2e_messy_multitier_longitudinal_and_audit(tmp_path: Path) -> None:
    """Messy 3-tier HLCA/Perez NaN + collision + longitudinal (1|donor) + 4-mode audit E2E."""
    rng = np.random.default_rng(123)
    n_subjects = 14
    rows = []
    scores = []
    tier1_p = []
    tier3_p = []
    # 3 tiers: early leaf (NK), partially refined NaN (Myeloid::unspecified),
    # and colliding label "Prolif" under both T_cell and B_cell.
    specs = [
        ("Myeloid", "Mono", "CD14_Mono"),
        ("Myeloid", "Mono", "CD16_Mono"),
        ("Myeloid", np.nan, np.nan),
        ("T_cell", "CD4", "Prolif"),
        ("B_cell", "B", "Prolif"),
        ("NK", np.nan, np.nan),
    ]
    for u_i in range(n_subjects):
        subj = f"S{u_i:02d}"
        subj_eff = float(rng.normal(0.0, 0.5))
        for visit in ("D0", "D28"):
            samp = f"{subj}_{visit}"
            v_shift = 0.8 if visit == "D28" else 0.0
            for sp_i, (t1, t2, t3) in enumerate(specs):
                n_c = 12
                sc = rng.normal(subj_eff + v_shift + 0.3 * sp_i, 0.35, size=(n_c, 2))
                scores.append(sc)
                p1 = np.full((n_c, 4), 0.05 / 3.0)
                p1[:, {"Myeloid": 0, "T_cell": 1, "B_cell": 2, "NK": 3}[t1]] = 0.95
                tier1_p.append(p1)
                p3 = np.full((n_c, len(specs)), 0.05 / (len(specs) - 1))
                p3[:, sp_i] = 0.95
                tier3_p.append(p3)
                for _ in range(n_c):
                    rows.append(
                        {
                            "donor": subj,
                            "sample": samp,
                            "visit": visit,
                            "L1": t1,
                            "L2": t2,
                            "L3": t3,
                            "conf": float(rng.uniform(0.6, 0.99)),
                        }
                    )

    obs = pd.DataFrame(rows)
    adata = ad.AnnData(
        X=np.zeros((len(obs), 2), dtype=np.float32),
        obs=obs,
        obsm={
            "scores": np.vstack(scores),
            "p_L1": np.vstack(tier1_p),
            "p_L3": np.vstack(tier3_p),
        },
    )
    m = bl.fit(
        adata,
        donor_key="donor",
        sample_key="sample",
        identity_key=["L1", "L2", "L3"],
        scores_obsm="scores",
        feature_names=("Prog_A", "Prog_B"),
        on_collision="disambiguate",
        audit_conf_obs={"L3": "conf"},
        audit_tier_probs_obsm={"L1": "p_L1", "L3": "p_L3"},
    )
    assert m.is_longitudinal
    assert m.n_donors == n_subjects
    assert m.n_samples == 2 * n_subjects
    assert any("unspecified" in nm for nm in m.tree.leaf_names)
    assert m.audit is not None
    assert np.isfinite(m.audit.diagnostics["marginal_coherence_l1"])

    vdf = m.variance(tier="all", n_permutations=19, max_exact_loo=0, n_delete_d_folds=0, seed=0)
    for _, sub in vdf.groupby("feature"):
        assert float(sub["observed"].max() - sub["observed"].min()) < 1e-11

    con = m.contrast("visit", ref="D0", n_permutations=49, seed=0)
    assert (con.donor_split["excluded_fraction_mass"] < 1e-12).all()
    assert (con.donor_split["activity"] > 0.5).all()
    assert (con.donor_split["activity_p"] < 0.05).all()
    tele = m.telescoping()
    assert float(tele["closure_residual"].abs().max()) < 1e-13

    # Regression check: longitudinal Stage-1 discovery (sample_key != donor_key, programmes=2)
    rng_g = np.random.default_rng(77)
    n_obs_l = len(obs)
    x_long = rng_g.poisson(2.0, size=(n_obs_l, 24)).astype(np.float32)
    x_long[:, -1] = np.maximum(x_long[:, -1], 1.0)
    ad_long_disc = ad.AnnData(
        X=sparse.csr_matrix(x_long),
        obs=obs.copy(),
        var=pd.DataFrame(index=[f"GL{i:02d}" for i in range(24)]),
    )
    m_disc = bl.fit(
        ad_long_disc,
        donor_key="donor",
        sample_key="sample",
        identity_key=["L1", "L2", "L3"],
        programmes=2,
        n_genes_screen=24,
        size_factors="library",
        on_collision="disambiguate",
        seed=0,
    )
    assert m_disc.is_longitudinal
    assert m_disc.programmes is not None
    assert m_disc.feature_names == ("P1", "P2")


def test_e2e_real_tms_spleen_backed_smoke() -> None:
    """Real mouse backed='r' Tabula Muris Senis spleen E2E (skipped when data absent)."""
    tms_path = Path("data/tms_spleen_clean.h5ad")
    if not tms_path.exists():
        pytest.skip("data/tms_spleen_clean.h5ad not present")

    m = bl.fit(
        tms_path,
        donor_key="mouse_id",
        identity_key=["lineage", "cell_ontology_class"],
        programmes=2,
        n_genes_screen=400,
        species="auto",
        size_factors="library",
        seed=0,
    )
    assert m.n_donors == 13
    vdf = m.variance(tier="all", n_permutations=19, max_exact_loo=0, n_delete_d_folds=0, seed=0)
    for _, sub in vdf.groupby("feature"):
        assert abs(float(sub["observed"].iloc[0]) - float(sub["observed"].iloc[-1])) < 1e-11
    con = m.contrast("age_group", n_permutations=49, seed=0)
    assert (con.donor_split["excluded_fraction_mass"] < 1e-12).all()


def test_e2e_nan_exposure_audit_and_empty_branch_contrast() -> None:
    """Regression test for NaN-exposure batch audit and empty-branch subset contrasts."""
    adata = bl.simulate("hierarchical", n_donors=18, cells_per_donor=120, seed=11)
    # 1. Inject NaN exposure on a subset of donors and verify Mode D audit + batch_key
    obs = adata.obs.copy()
    donors = obs["donor"].astype(str).unique()
    obs["exposure_na"] = obs["stratum"].astype(object)
    obs.loc[obs["donor"].astype(str).isin(donors[:3]), "exposure_na"] = np.nan
    adata.obs = obs

    n = adata.n_obs
    rows = np.arange(n, dtype=np.int64)
    cols = (rows + 1) % n
    w = sparse.csr_matrix(
        (np.ones(n, dtype=np.float32), (rows, cols)),
        shape=(n, n),
    )
    adata.obsp["connectivities"] = 0.5 * (w + w.T)

    m = bl.fit(
        adata,
        donor_key="donor",
        identity_key=["lineage", "identity"],
        batch_key="batch",
        scores_obsm="true_scores",
        feature_names=("ISG_Global", "Cyto_Mixed"),
    )
    aud = m.annotation_audit(
        adata,
        connectivities_obsp="connectivities",
        exposure="exposure_na",
        batch_key="batch",
    )
    assert not aud.nodes.empty
    assert np.isfinite(aud.nodes["mean_confidence"]).all()

    # 2. Zero out an entire internal branch via sample subsetting and run m.contrast()
    ad2 = bl.simulate("hierarchical", n_donors=20, cells_per_donor=120, seed=12)
    branches = sorted(ad2.obs["lineage"].astype(str).unique())
    drop_branch = branches[-1]
    keep_donors = set(ad2.obs["donor"].astype(str).unique()[:14])
    keep_mask = (ad2.obs["donor"].astype(str).isin(keep_donors)) & (
        ad2.obs["lineage"].astype(str) != drop_branch
    )
    # Keep at least 1 cell of drop_branch in excluded donors so tree has the branch,
    # then subset stats to keep_donors where that internal branch has n_act == 0.
    m_full = bl.fit(
        ad2[keep_mask | (~ad2.obs["donor"].astype(str).isin(keep_donors))].copy(),
        donor_key="donor",
        identity_key=["lineage", "identity"],
        batch_key="batch",
        scores_obsm="true_scores",
        feature_names=("ISG_Global", "Cyto_Mixed"),
    )
    s_mask = np.isin(m_full.stats.donor_ids.astype(str), list(keep_donors))
    m_sub = bl.Braidlet(
        m_full.stats.subset_samples(s_mask),
        donor_key=m_full.donor_key,
        sample_key=m_full.sample_key,
        identity_key=m_full.identity_key,
        batch_key=m_full.batch_key,
    )
    con = m_sub.contrast("stratum", ref="control", n_permutations=19, seed=0)
    assert not con.donor_split.empty
    assert np.isfinite(con.donor_split["total"]).all()
    assert (con.donor_split["excluded_fraction_mass"] < 0.01).all()
