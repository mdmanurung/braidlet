"""Headless plotting tests for all 6 unified braidlet v1.0 figures (``braidlet.pl``)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
from matplotlib.figure import Figure  # noqa: E402

import braidlet as bl  # noqa: E402


def test_all_six_pl_figures_headless(tmp_path: Path):
    adata = bl.simulate("hierarchical", n_donors=20, cells_per_donor=120, seed=5)
    gsets = {
        "ISG_Global": list(adata.var_names[:12]),
        "Cyto_Mixed": list(adata.var_names[12:24]),
    }
    m = bl.fit(adata, "donor", ["lineage", "identity"], gene_sets=gsets, batch_key="batch")
    m.variance(tier="all", n_permutations=19, max_exact_loo=0, n_delete_d_folds=0, seed=0)
    m.contrast("stratum", ref="control", covariates=("batch",), n_permutations=29, seed=0)

    de_df = pd.DataFrame(
        {
            "identity": ["CD14_Mono", "CD8_Eff"],
            "gene": [adata.var_names[0], adata.var_names[12]],
            "log2fc": [1.5, 1.8],
            "fdr": [0.001, 0.002],
        }
    )
    da_df = pd.DataFrame(
        {"logFC": [0.9, -0.7], "adj.P.Val": [0.01, 0.02]},
        index=["CD8_Eff", "CD8_Naive"],
    )
    br = m.bridge(de=de_df, da=da_df)

    figs = {
        "variance": bl.pl.variance(m, save=tmp_path / "variance"),
        "telescoping": bl.pl.telescoping(m, feature="Cyto_Mixed", save=tmp_path / "telescoping"),
        "pairing": bl.pl.pairing(m, color_by="stratum", save=tmp_path / "pairing"),
        "contrast": bl.pl.contrast(m, save=tmp_path / "contrast"),
        "celltypes": bl.pl.celltypes(m, feature="Cyto_Mixed", save=tmp_path / "celltypes"),
        "bridge": bl.pl.bridge(br, save=tmp_path / "bridge"),
    }
    for name, fig in figs.items():
        assert isinstance(fig, Figure), f"{name} did not return a matplotlib Figure"
        assert (tmp_path / f"{name}.png").stat().st_size > 1_000
        assert (tmp_path / f"{name}.pdf").stat().st_size > 1_000
        assert (tmp_path / f"{name}.csv").exists()
