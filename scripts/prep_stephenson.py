#!/usr/bin/env python3
"""Prepare a clean, independent-donor Covid vs Healthy PBMC AnnData from Stephenson et al. 2021.

Steps:
1. Read data/stephenson_2021_subsampled.h5ad (read-only).
2. Subset to Status in {"Covid", "Healthy"} (excluding LPS challenge donors).
3. Exclude non-PBMC / malignant cells (Platelets, RBC, HSC_*, B_malignant) and map
   author_cell_type to 6 well-supported PBMC lineages (CD4_T, CD8_T, Unconv_T, NK,
   B_lineage, Myeloid).
4. Reconstruct exact raw integer UMI counts from log1p(normalize_total(X, 3351))
   using round(expm1(X) / min_nonzero_per_cell) and verify rounding error < 0.05.
5. Write data/stephenson_2021_clean.h5ad (leaving the original file untouched).
"""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

INPUT_H5AD = Path("data/stephenson_2021_subsampled.h5ad")
OUTPUT_H5AD = Path("data/stephenson_2021_clean.h5ad")
COARSE_JSON = Path("scripts/stephenson_coarse_identities.json")

LINEAGE_MAP: dict[str, str] = {
    # CD4 T cells
    "CD4.CM": "CD4_T",
    "CD4.Naive": "CD4_T",
    "CD4.IL22": "CD4_T",
    "CD4.Tfh": "CD4_T",
    "CD4.EM": "CD4_T",
    "CD4.Th1": "CD4_T",
    "CD4.Prolif": "CD4_T",
    "Treg": "CD4_T",
    "CD4.Th2": "CD4_T",
    "CD4.Th17": "CD4_T",
    # CD8 T cells
    "CD8.TE": "CD8_T",
    "CD8.Naive": "CD8_T",
    "CD8.EM": "CD8_T",
    "CD8.Prolif": "CD8_T",
    # Unconventional T cells
    "gdT": "Unconv_T",
    "MAIT": "Unconv_T",
    "NKT": "Unconv_T",
    # NK / ILC
    "NK_16hi": "NK",
    "NK_56hi": "NK",
    "NK_prolif": "NK",
    "ILC1_3": "NK",
    "ILC2": "NK",
    # B and plasma / plasmablast lineage
    "B_naive": "B_lineage",
    "B_switched_memory": "B_lineage",
    "B_immature": "B_lineage",
    "B_non-switched_memory": "B_lineage",
    "B_exhausted": "B_lineage",
    "Plasmablast": "B_lineage",
    "Plasma_cell_IgG": "B_lineage",
    "Plasma_cell_IgA": "B_lineage",
    "Plasma_cell_IgM": "B_lineage",
    # Myeloid (monocytes + dendritic cells)
    "CD83_CD14_mono": "Myeloid",
    "CD14_mono": "Myeloid",
    "Mono_prolif": "Myeloid",
    "CD16_mono": "Myeloid",
    "C1_CD16_mono": "Myeloid",
    "pDC": "Myeloid",
    "DC3": "Myeloid",
    "DC2": "Myeloid",
    "DC1": "Myeloid",
    "ASDC": "Myeloid",
    "DC_prolif": "Myeloid",
}

COARSE_MAP: dict[str, str] = {
    "CD4_T": "T_cell",
    "CD8_T": "T_cell",
    "Unconv_T": "T_cell",
    "NK": "NK",
    "B_lineage": "B_lineage",
    "Myeloid": "Myeloid",
}


def recover_raw_counts(X: sparse.spmatrix) -> tuple[sparse.csr_matrix, float]:
    """Invert log1p(normalize_total) back to exact integer UMI counts per cell."""
    X_csr = X.tocsr()
    data = np.expm1(X_csr.data.astype(np.float64))
    indptr = X_csr.indptr
    out_data = np.empty_like(data, dtype=np.int32)
    max_err = 0.0
    for i in range(X_csr.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        if s == e:
            continue
        row = data[s:e]
        mn = row.min()
        ratios = row / mn
        rounded = np.rint(ratios)
        err = float(np.max(np.abs(ratios - rounded)))
        if err > max_err:
            max_err = err
        out_data[s:e] = rounded.astype(np.int32)
    counts = sparse.csr_matrix((out_data, X_csr.indices.copy(), indptr.copy()), shape=X_csr.shape)
    return counts, max_err


def main() -> None:
    adata = ad.read_h5ad(INPUT_H5AD)

    # 1. Subset to Covid vs Healthy independent donors and mapped PBMC lineages
    keep_status = adata.obs["Status"].isin(["Covid", "Healthy"])
    lineage = adata.obs["author_cell_type"].astype(str).map(LINEAGE_MAP)
    keep = keep_status & lineage.notna()
    sub = adata[keep].copy()
    sub.obs["pbmc_lineage"] = pd.Categorical(lineage.loc[keep].values)

    # Verify donor-constant stratum, batch, and sex
    for col in ("Status", "Site", "sex"):
        n_uniq = sub.obs.groupby("patient_id", observed=True)[col].nunique()
        assert int(n_uniq.max()) == 1, f"Donor spans multiple values of {col}"

    # 2. Recover exact integer UMI counts into X
    counts, max_err = recover_raw_counts(sub.X)
    assert max_err < 0.05, f"Raw count recovery rounding error too large: {max_err}"

    clean = ad.AnnData(
        X=counts,
        obs=sub.obs[
            [
                "patient_id",
                "Status",
                "Site",
                "sex",
                "Collection_Day",
                "Status_on_day_collection_summary",
                "Worst_Clinical_Status",
                "Outcome",
                "author_cell_type",
                "cell_type",
                "pbmc_lineage",
            ]
        ].copy(),
        var=sub.var.copy(),
    )
    clean.obs_names_make_unique()
    clean.var_names_make_unique()

    OUTPUT_H5AD.parent.mkdir(parents=True, exist_ok=True)
    clean.write_h5ad(OUTPUT_H5AD, compression="gzip")

    COARSE_JSON.parent.mkdir(parents=True, exist_ok=True)
    COARSE_JSON.write_text(json.dumps(COARSE_MAP, indent=2) + "\n", encoding="utf-8")

    # Summary
    n_donors = clean.obs["patient_id"].nunique()
    by_status = clean.obs.groupby("Status", observed=True)["patient_id"].nunique().to_dict()
    print(f"Wrote {OUTPUT_H5AD}: {clean.n_obs} cells x {clean.n_vars} genes, {n_donors} donors")
    print(f"Max UMI count recovery rounding error: {max_err:.6f}")
    print(f"Donors by Status: {by_status}")
    print("Cells per pbmc_lineage:")
    print(clean.obs["pbmc_lineage"].value_counts().to_string())


if __name__ == "__main__":
    main()
