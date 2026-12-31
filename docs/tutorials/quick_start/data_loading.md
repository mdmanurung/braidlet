# Data loading & backed HDF5 streaming

`braidlet` v1.0 streams directly from [AnnData](https://anndata.readthedocs.io/en/stable/)
objects or `.h5ad` file paths in `backed="r"` mode and immediately detaches the input handle.

## 1. Fitting from in-memory `AnnData` or layers

```python
import anndata as ad
import braidlet as bl

adata = ad.read_h5ad("cohort.h5ad")

# Using raw UMI counts in a layer with a 2-tier cell ontology:
m = bl.fit(
    adata,
    donor_key="donor_id",
    identity_key=["lineage", "cell_type"],
    batch_key="batch",
    gene_sets={"ISG": ["ISG15", "IFI6", "IFIT1", "MX1"]},
    layer="counts",
)

# Or using adata.raw or pre-computed obsm scores:
m_raw = bl.fit(adata, "donor_id", "cell_type", programmes=4, use_raw=True)
m_sc = bl.fit(adata, "donor_id", "cell_type", scores_obsm="X_prog")
```

## 2. Handling Ensembl IDs (`gene_symbol_col`) and messy ontologies

```python
m = bl.fit(
    adata,
    donor_key="donor_id",
    identity_key=["ann_level_1", "ann_level_2", "ann_level_3", "ann_level_4"],
    gene_symbol_col="feature_name",
    gene_sets="signatures.gmt",
    on_collision="disambiguate",  # qualifies DAG labels as parent::child
)
```

## 3. Streaming >1M-cell atlases directly from disk (`backed="r"`)

Pass a file path directly to `bl.fit()` (opens `backed="r"`, streams in chunks at `2.72 GiB`
curated-stream RSS on `1.25M`-cell OneK1K vs `54.1 GiB` in v0.9.0, and closes the HDF5 file
automatically):

```python
m = bl.fit(
    "onek1k.h5ad",
    donor_key="donor_id",
    identity_key="cell_type",
    identity_tree=COARSE_MAP,  # supports self-parents like "NK": "NK"
    batch_key="pool_number",
    gene_sets="signatures.gmt",
)
m.save("onek1k_fit")  # tiny KB/MB offline bundle
```

Reload anytime offline without opening the 1.25M-cell HDF5 file:

```python
m = bl.Braidlet.load("onek1k_fit")
vdf = m.variance(tier="all", batch_mode="adjust")
con = m.contrast("age", covariates=("pool_number", "sex"))
```

From the CLI:

```bash
braidlet fit onek1k.h5ad \
  --donor donor_id \
  --identity-key cell_type \
  --identity-tree coarse_map.json \
  --batch-key pool_number \
  --gene-sets signatures.gmt \
  --exposure age \
  --covariates pool_number sex \
  --plots \
  --out results_onek1k
```
