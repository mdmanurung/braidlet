# Data loading & backed HDF5 streaming

`braidlet` streams directly from in-memory [AnnData](https://anndata.readthedocs.io/en/stable/)
objects, row-aligned `MuData` objects, or disk-backed (`backed="r"`) `.h5ad` files, closing the
input handle once sample-by-cell-type sufficient statistics are extracted.

## 1. In-memory `AnnData` & feature sources

Pass an `AnnData` object directly to `bl.fit()` with raw UMI counts (in `adata.X`, a named
`layer`, or `adata.raw`) or precomputed cell scores (`scores_obsm` / `scores_obs`):

```python
import anndata as ad
import braidlet as bl

adata = ad.read_h5ad("cohort.h5ad")

# Raw UMI counts in a layer with a 2-tier cell ontology:
m = bl.fit(
    adata,
    donor_key="donor_id",
    identity_key=["lineage", "cell_type"],
    batch_key="batch",
    gene_sets={"ISG": ["ISG15", "IFI6", "IFIT1", "MX1"]},
    layer="counts",
)

# Alternative feature sources: adata.raw with program discovery, or precomputed obsm scores:
m_raw = bl.fit(adata, "donor_id", "cell_type", programmes=4, use_raw=True)
m_sc = bl.fit(adata, "donor_id", "cell_type", scores_obsm="X_prog")
```

When `adata.var_names` contains Ensembl IDs or when multi-tier annotations reuse child labels
under multiple parents, specify `gene_symbol_col` and `on_collision="disambiguate"`:

```python
m = bl.fit(
    adata,
    donor_key="donor_id",
    identity_key=["ann_level_1", "ann_level_2", "ann_level_3", "ann_level_4"],
    gene_symbol_col="feature_name",
    gene_sets="signatures.gmt",
    on_collision="disambiguate",  # qualifies shared labels as parent::child
)
```

## 2. Disk-backed `.h5ad` streaming

Pass a file path to `bl.fit()` to open the `.h5ad` file in `backed="r"` mode, stream cells in
bounded chunks, and close the HDF5 handle automatically:

```python
m = bl.fit(
    "cohort.h5ad",
    donor_key="donor_id",
    identity_key="cell_type",
    identity_tree=COARSE_MAP,  # supports self-parents such as "NK": "NK"
    batch_key="pool_number",
    gene_sets="signatures.gmt",
)
m.save("fit_dir")
```

Reload the saved bundle offline without reopening the `.h5ad` file:

```python
m = bl.Braidlet.load("fit_dir")
vdf = m.variance(tier="all", batch_mode="adjust")
con = m.contrast("age", covariates=("pool_number", "sex"))
```

## 3. CLI (`braidlet fit`)

Run backed `.h5ad` streaming, variance partitioning, contrast modeling, and optional figure
export from the command line:

```bash
braidlet fit cohort.h5ad \
  --donor donor_id \
  --identity-key cell_type \
  --identity-tree coarse_map.json \
  --batch-key pool_number \
  --gene-sets signatures.gmt \
  --exposure age \
  --covariates pool_number sex \
  --plots \
  --out fit_dir
```

## 4. HDProVI DRVI & `MuData` ingestion

`braidlet` ingests multi-seed `hdprovi.consensus_drvi_programs()` and single-seed
`HDProVI.get_split_effects()` dictionaries directly alongside an `AnnData`, a `backed="r"`
`.h5ad` path, or a row-aligned `MuData` object without importing `hdprovi`, `torch`, or
`mudata`:

```python
# Default (score_source="auto" -> "raw_counts"): project DRVI gene weights onto raw UMI counts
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

# Opt-in exploratory mode: decompose HDProVI per-cell knockout usages directly
m_usage = bl.fit(
    adata,
    donor_key="donor",
    identity_key=["lineage", "cell_type"],
    batch_key="batch",
    drvi=cons,
    drvi_score_source="usage",
    drvi_transform="none",     # preserve native linear nat scale ("log1p" applies concave compression)
)

# Link HDProVI differential_expression() (auto-unwraps {"rna": df, "protein": df}) and DA tables
br = m_counts.bridge(de={"CD14_Mono": hdprovi_de}, da=hdprovi_da)
```

:::{note}
`score_source="auto"` resolves to `"raw_counts"` so variance decompositions, contrasts, and
*P* values are estimated on `scran`-normalized raw UMI counts with exogenous inverse-library
variance modeling, avoiding neural posterior shrinkage and double-log compression. Opt-in
`score_source="usage"` emits a warning noting variational shrinkage on sample residuals,
encoder denoising of within-donor variance, and cross-donor training dependence; pass
`drvi_transform="none"` (or `transform="none"` in `from_hdprovi_drvi()`) to keep knockout
usages on their native linear nat scale.
:::

## 5. Files written by `m.save("fit_dir")`

Calling `m.save("fit_dir")` writes a self-contained directory that reloads offline via
`bl.Braidlet.load("fit_dir")`:

| File | Contents |
|---|---|
| `manifest.json` | Schema version, sample/donor/leaf/feature counts, and `sample_obs` column dtypes. |
| `braidlet_meta.json` | Model keys (`donor_key`, `sample_key`, `identity_key`, `batch_key`) and fit metadata. |
| `tree.json` | Serialized `CellTypeTree` leaf names, parent map, and tier definitions. |
| `stream_diagnostics.json` | Summary diagnostics recorded during streaming extraction. |
| `sufficient_stats.npz` | Compressed sample-by-leaf counts, score sums, within-sample SSEs, IDs, and optional inverse-library sums. |
| `sample_obs.csv` | Sample-level metadata and covariates indexed by sample ID. |
| `genes.csv` | Gene-set memberships or program gene weights (written when present). |
| `programme_checks.csv` | Stage-1 or DRVI program quality-control flags (written when present). |
| `variance.csv` | Cached variance partitioning table (written if `m.variance()` was run). |
| `contrast_*.csv` | Cached contrast tables (`contrast_split.csv`, `contrast_celltypes.csv`, `contrast_telescoping.csv`; written if `m.contrast()` was run). |
