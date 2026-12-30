#!/usr/bin/env python3
"""Prepare Tabula Muris Senis mouse Spleen FACS AnnData for braidlet.

Reads data/tms_spleen_facs.h5ad (read-only), extracts raw integer counts from
raw.X, groups independent mice into young (3m) vs old (18m/24m), keeps the three
well-supported splenic immune lineages (B_cell, CD4_T, CD8_T), and writes
data/tms_spleen_clean.h5ad.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

INPUT_H5AD = Path("data/tms_spleen_facs.h5ad")
OUTPUT_H5AD = Path("data/tms_spleen_clean.h5ad")

LINEAGE_MAP = {
    "B cell": "B_cell",
    "CD4-positive, alpha-beta T cell": "CD4_T",
    "CD8-positive, alpha-beta T cell": "CD8_T",
}

AGE_MAP = {
    "3m": "young",
    "18m": "old",
    "24m": "old",
}


def main() -> None:
    adata = ad.read_h5ad(INPUT_H5AD)
    assert adata.raw is not None, "Expected raw.X with integer counts"

    lineage = adata.obs["cell_ontology_class"].astype(str).map(LINEAGE_MAP)
    age_group = adata.obs["age"].astype(str).map(AGE_MAP)
    keep = lineage.notna() & age_group.notna()
    keep_idx = np.flatnonzero(keep.to_numpy())

    counts = sparse.csr_matrix(adata.raw.X[keep_idx], dtype=np.int32)
    # Sanity check exact non-negative integers in raw.X.
    assert counts.data.min() >= 0 and np.all(counts.data == np.round(counts.data))

    obs = pd.DataFrame(
        {
            "mouse_id": adata.obs["mouse.id"].iloc[keep_idx].astype(str).to_numpy(),
            "age": adata.obs["age"].iloc[keep_idx].astype(str).to_numpy(),
            "age_group": age_group.iloc[keep_idx].astype(str).to_numpy(),
            "sex": adata.obs["sex"].iloc[keep_idx].astype(str).to_numpy(),
            "cell_ontology_class": adata.obs["cell_ontology_class"]
            .iloc[keep_idx]
            .astype(str)
            .to_numpy(),
            "lineage": lineage.iloc[keep_idx].astype(str).to_numpy(),
        },
        index=adata.obs_names[keep_idx].astype(str),
    )
    var = pd.DataFrame(index=adata.raw.var_names.astype(str))
    var.index.name = None

    clean = ad.AnnData(X=counts, obs=obs, var=var)
    clean.obs_names_make_unique()
    clean.var_names_make_unique()

    # Check donor constancy.
    for col in ("age_group", "sex"):
        assert int(clean.obs.groupby("mouse_id", observed=True)[col].nunique().max()) == 1

    ct = pd.crosstab(clean.obs["mouse_id"], clean.obs["lineage"])
    retained = (ct >= 2).all(axis=1)
    print(f"TMS Spleen clean: {clean.n_obs} cells x {clean.n_vars} genes")
    print(f"Retained mice (>=2 cells in all 3 lineages): {int(retained.sum())}/{len(ct)}")
    print(ct.to_string())
    print("\nMice by age_group x sex:")
    print(
        clean.obs.drop_duplicates("mouse_id")
        .groupby(["age_group", "sex"], observed=True)
        .size()
        .to_string()
    )

    clean.write_h5ad(OUTPUT_H5AD, compression="gzip")
    print(f"Wrote {OUTPUT_H5AD}")


if __name__ == "__main__":
    main()
