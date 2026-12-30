"""Tests for headless matplotlib plotting outputs and edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import braidlet as bl


def test_plot_all_writes_figures_and_source_data(tmp_path):
    adata = bl.simulate("two_group", n_donors=20, cells_per_donor=80, seed=4)
    res = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        batch_key="batch",
        covariate_keys=["batch"],
        n_programmes=2,
        n_genes=80,
        baselines=True,
        seed=0,
    )
    fig_dir = tmp_path / "figures"
    written = bl.pl.all(
        res, fig_dir, formats=("pdf", "png"), de=res.de, da=res.da, bridge=res.bridge
    )
    assert len(written) == 8
    for stem in ("decomposition", "pairing", "contrast", "bridge"):
        assert (fig_dir / f"{stem}.pdf").exists()
        assert (fig_dir / f"{stem}.png").exists()
    for csv in (
        "decomposition.csv",
        "pairing_donors.csv",
        "contrast_split.csv",
        "bridge_summary.csv",
    ):
        assert (fig_dir / "source_data" / csv).exists()


def test_plot_edge_cases():
    ad_1g = bl.simulate("amplify", n_donors=16, cells_per_donor=50, seed=0)
    res = bl.analyse(
        ad_1g,
        donor_key="donor",
        identity_key="identity",
        n_programmes=1,
        species="none",
        n_permutations=9,
    )
    top_g = str(res.genes.iloc[0]["gene"])
    dup_de = pd.DataFrame(
        {
            "identity": ["A", "A", "B"],
            "gene": [top_g, top_g, top_g],
            "log2fc": [1.5, 0.2, -0.8],
            "fdr": [0.001, 0.4, 0.02],
        }
    )
    da_sc = bl.tl.adapt_da_table(
        pd.DataFrame(
            {
                "Cell Type": ["T", "B"],
                "Final Parameter": [0.8, 0.0],
                "Inclusion probability": [0.98, 0.05],
            }
        )
    )
    br = bl.tl.bridge_interpretation(res, de=dup_de)
    fig1, _ = bl.pl.bridge(res, de=dup_de, da=da_sc, bridge=br)
    with pytest.raises(ValueError, match="No included donor profiles"):
        bl.pl.pairing(res, programme="NONEXISTENT", stratum="all")
    empty_contrast = bl.Contrast(
        split=pd.DataFrame(
            {
                "programme": ["P1"],
                "resolution": ["identity"],
                "total": [np.nan],
                "total_se": [np.nan],
                "composition": [np.nan],
                "composition_se": [np.nan],
                "activity": [np.nan],
                "activity_se": [np.nan],
            }
        ),
        composition=pd.DataFrame({"identity": ["A"], "clr_shift": [np.nan], "fdr": [0.01]}),
        shift=pd.DataFrame(
            {"identity": ["A"], "programme": ["P1"], "shift": [np.nan], "fdr": [0.01]}
        ),
    )
    fig2, _ = bl.pl.contrast(empty_contrast)
    assert fig1 is not None and fig2 is not None
