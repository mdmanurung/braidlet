"""Tests for frozen v1.0 public API, contract unification, streaming HDF5, and CLI."""

from __future__ import annotations

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import braidlet as bl
from braidlet._core import resolve_matrix
from braidlet.cli import main as cli_main


def test_public_api_frozen_and_version_single_sourced():
    expected = {
        "Analysis",
        "Coexpression",
        "Contrast",
        "DonorProgrammes",
        "InterpretationBridge",
        "analyse",
        "bridge",
        "coexpression",
        "contrast",
        "differential_abundance",
        "estimate",
        "pl",
        "pseudobulk_de",
        "simulate",
        "tl",
    }
    assert set(bl.__all__) == expected
    for leaked in ("decompose", "plot_all", "adapt_de_table", "bridge_interpretation"):
        assert not hasattr(bl, leaked)
    assert callable(bl.contrast) and callable(bl.coexpression)

    # Single-sourced version matches pyproject.toml (Python 3.10+ compatible).
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    assert m is not None and bl.__version__ == m.group(1)


def test_duplicate_gene_symbol_auto_disambiguates_highest_expression(tmp_path):
    rng = np.random.default_rng(17)
    x = np.zeros((40, 4), dtype=np.int32)
    x[:, 0] = rng.poisson(1.0, size=40)
    x[:, 1] = rng.poisson(20.0, size=40)  # highest-UMI duplicate should keep canonical symbol
    x[:, 2] = rng.poisson(5.0, size=40)
    x[:, 3] = rng.poisson(3.0, size=40)
    adata = ad.AnnData(
        X=sparse.csr_matrix(x),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(40)]),
        var=pd.DataFrame(
            {"symbol": ["DUPG", "DUPG", "UNIQ1", "UNIQ2"]},
            index=["ENSG001", "ENSG002", "ENSG003", "ENSG004"],
        ),
    )
    _, g_mem = resolve_matrix(adata, gene_symbol_col="symbol")
    assert list(g_mem) == ["DUPG__ENSG001", "DUPG", "UNIQ1", "UNIQ2"]

    h5 = tmp_path / "dup.h5ad"
    adata.write_h5ad(h5)
    backed = ad.read_h5ad(h5, backed="r")
    try:
        _, g_bck = resolve_matrix(backed, gene_symbol_col="symbol")
    finally:
        backed.file.close()
    assert list(g_bck) == list(g_mem)


def test_gene_sets_populates_genes_and_unified_regime_taxonomy(tmp_path):
    adata = bl.simulate("two_group", n_donors=24, cells_per_donor=80, seed=5)
    gsets = {
        "SetA": list(adata.var_names[:10]),
        "SetB": list(adata.var_names[10:20]),
    }
    res = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        batch_key="batch",
        covariate_keys=["batch"],
        gene_sets=gsets,
        baselines=True,
        n_permutations=19,
        seed=5,
    )
    assert res.genes is not None and len(res.genes) == 20
    assert set(res.genes["programme"]) == {"SetA", "SetB"}
    assert res.bridge is not None and len(res.bridge.programme_de) > 0

    # Summary regime must match bridge_interpretation regime 1-to-1.
    s_reg = res.summary().set_index(["stratum", "programme"])["regime"]
    b_reg = res.bridge.summary.set_index(["stratum", "programme"])["regime"]
    assert s_reg.equals(b_reg)

    # write() returns Path and respects overwrite flag.
    out = res.write(tmp_path / "run1")
    assert out == tmp_path / "run1"
    out2 = res.write(tmp_path / "run1", overwrite=True)
    assert out2 == tmp_path / "run1"


def test_backed_drop_identities_and_streamed_pseudobulk_match_memory(tmp_path):
    adata = bl.simulate("two_group", n_donors=20, cells_per_donor=80, seed=11)
    id_vals = adata.obs["identity"].astype(str).to_numpy()
    id_vals[:6] = "UltraRare"
    adata.obs["identity_rare"] = pd.Categorical(id_vals)

    res_mem = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity_rare",
        batch_key="batch",
        covariate_keys=["batch"],
        rare_identity_strategy="drop_identities",
        size_factors="scran",
        n_programmes=2,
        n_genes=80,
        baselines=True,
        n_permutations=19,
        seed=11,
    )
    h5 = tmp_path / "backed_rare.h5ad"
    adata.write_h5ad(h5)
    backed = ad.read_h5ad(h5, backed="r")
    try:
        res_bck = bl.analyse(
            backed,
            donor_key="donor",
            stratum_key="stratum",
            identity_key="identity_rare",
            batch_key="batch",
            covariate_keys=["batch"],
            rare_identity_strategy="drop_identities",
            size_factors="scran",
            n_programmes=2,
            n_genes=80,
            baselines=True,
            n_permutations=19,
            seed=11,
        )
    finally:
        backed.file.close()

    assert np.allclose(
        res_mem.components["observed"].to_numpy(),
        res_bck.components["observed"].to_numpy(),
        atol=1e-10,
    )
    assert np.allclose(
        res_mem.components["delta"].to_numpy(),
        res_bck.components["delta"].to_numpy(),
        atol=1e-10,
    )
    assert np.allclose(
        res_mem.contrast.split["total"].to_numpy(),
        res_bck.contrast.split["total"].to_numpy(),
        atol=1e-10,
    )
    assert res_mem.de is not None and res_bck.de is not None
    assert np.allclose(
        res_mem.de["log2fc"].to_numpy(),
        res_bck.de["log2fc"].to_numpy(),
        atol=1e-10,
    )


def test_cli_demo_and_backed_analyse(tmp_path):
    demo_dir = tmp_path / "demo_out"
    cli_main(
        [
            "demo",
            "--scenario",
            "two_group",
            "--n-permutations",
            "9",
            "--baselines",
            "--out",
            str(demo_dir),
        ]
    )
    assert (demo_dir / "components.csv").exists()
    assert (demo_dir / "contrast" / "contrast_split.csv").exists()
    assert (demo_dir / "baselines" / "de.csv").exists()

    adata = bl.simulate("two_group", n_donors=18, cells_per_donor=60, seed=3)
    h5 = tmp_path / "cli_in.h5ad"
    adata.write_h5ad(h5)
    ana_dir = tmp_path / "ana_out"
    cli_main(
        [
            "analyse",
            str(h5),
            "--donor",
            "donor",
            "--stratum",
            "stratum",
            "--identity-key",
            "identity",
            "--backed",
            "--rare-identity-strategy",
            "shrink",
            "--species",
            "none",
            "--n-permutations",
            "9",
            "--baselines",
            "--out",
            str(ana_dir),
        ]
    )
    assert (ana_dir / "components.csv").exists()
    assert (ana_dir / "baselines" / "interpretation.csv").exists()
