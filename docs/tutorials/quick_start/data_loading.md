# Data loading & backed HDF5 streaming

`braidlet` v1.0 streams directly from in-memory
[AnnData](https://anndata.readthedocs.io/en/stable/) objects or disk-backed (`backed="r"`)
`.h5ad` files, immediately detaching the input handle once sufficient statistics are extracted.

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

Pass a file path directly to `bl.fit()` to open the file in `backed="r"` mode, stream cells in
bounded chunks, and close the HDF5 handle automatically. On the `1.25M`-cell OneK1K cohort,
curated gene-set streaming peaks at `2.72 GiB` RSS versus `54.1 GiB` in v0.9.0:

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

Reload the saved model offline without reopening the 1.25M-cell HDF5 file:

```python
m = bl.Braidlet.load("onek1k_fit")
vdf = m.variance(tier="all", batch_mode="adjust")
con = m.contrast("age", covariates=("pool_number", "sex"))
```

Run the same workflow from the CLI:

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

## 4. Fitting from HDProVI DRVI split-additive RNA decoder outputs

`braidlet` ingests multi-seed `hdprovi.consensus_drvi_programs()` and single-seed
`HDProVI.get_split_effects()` dicts directly alongside an `AnnData`, a `backed="r"` `.h5ad`
path, or a row-aligned `MuData` object without importing `hdprovi`, `torch`, or `mudata`:

```python
# Option A (default): count-space projection of DRVI gene scores onto raw UMI counts
m_counts = bl.Braidlet.from_hdprovi_drvi(
    adata,                     # or MuData(mod={"rna": ..., "protein": ...})
    cons,                      # dict returned by hdprovi.consensus_drvi_programs(models, adata)
    donor_key="donor",
    identity_key=["lineage", "cell_type"],
    batch_key="batch",
    score_source="auto",       # defaults to "raw_counts" for formal donor-level inference
    tiers=("reproducible",),
    layer="counts",
    audit_connectivities_obsp="connectivities",  # e.g., kNN graph built on X_hdprovi_u
)

# Option B (exploratory): decompose HDProVI per-cell knockout usages directly
m_usage = bl.fit(
    adata,
    donor_key="donor",
    identity_key=["lineage", "cell_type"],
    batch_key="batch",
    drvi=cons,
    drvi_score_source="usage",
    drvi_transform="none",     # preserve linear nat scale ("log1p" applies concave compression)
)

# Link HDProVI differential_expression() (auto-unwraps {"rna": df, "protein": df}) and DA tables
br = m_counts.bridge(de={"CD14_Mono": hdprovi_de}, da=hdprovi_da)
```

:::{note}
`score_source="auto"` defaults to `"raw_counts"` so donor-level variance decompositions,
contrasts, and *P* values use `scran`-normalized raw UMI counts with exogenous inverse-library
variance modeling—free of neural posterior shrinkage and double-log compression. Opt-in
`score_source="usage"` emits an explicit warning noting variational shrinkage on sample
residuals, encoder denoising of within-donor variance, and cross-donor training dependence;
pass `transform="none"` when decomposing knockout usages on their native linear nat scale.
:::
