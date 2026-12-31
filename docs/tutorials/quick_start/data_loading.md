# Data loading & backed HDF5 streaming

`braidlet` operates directly on [AnnData](https://anndata.readthedocs.io/en/stable/) objects
and enforces fail-fast checks on raw UMI counts, donor-constant metadata, and unique cell/gene
identifiers.

## 1. Storing raw counts in a Scanpy workflow

Like `scvi-tools`, unsupervised programme discovery in `braidlet` requires nonnegative raw
integer UMI counts. Preserve raw counts in a layer before running log-normalisation in Scanpy:

```python
import anndata as ad
import braidlet as bl

adata = ad.read_h5ad("cohort.h5ad")
# If counts live in a layer:
res = bl.analyse(
    adata,
    donor_key="donor_id",
    identity_key="cell_type",
    stratum_key="condition",
    layer="counts",
)

# Or if counts live in adata.raw:
res = bl.analyse(
    adata,
    donor_key="donor_id",
    identity_key="cell_type",
    stratum_key="condition",
    use_raw=True,
)
```

## 2. Handling Ensembl IDs (`gene_symbol_col`)

If `adata.var_names` stores Ensembl IDs (`ENSG...`) while gene symbols live in a `var` column
such as `feature_name`, pass `gene_symbol_col` so species-aware technical-gene QC
(`species="auto"`) and GMT gene sets match cleanly:

```python
res = bl.analyse(
    adata,
    donor_key="donor_id",
    identity_key="cell_type",
    gene_symbol_col="feature_name",
    species="auto",
)
```

## 3. Streaming >1M-cell atlases with `backed="r"`

For large public CELLxGENE atlases (e.g., OneK1K or Perez SLE at 1.25M cells), avoid loading
the full sparse matrix into memory by opening the `.h5ad` in read-only backed mode:

```python
adata = ad.read_h5ad("onek1k.h5ad", backed="r")
res = bl.analyse(
    adata,
    donor_key="donor_id",
    identity_key="cell_type",
    stratum_key="sex",
    batch_key="pool_number",
    covariate_keys=["pool_number", "age"],
    rare_identity_strategy="shrink",
    size_factors="scran",  # chunked backed scran adds only +10% time over library
    n_genes=2000,
    seed=0,
)
```

From the CLI, pass `--backed`:

```bash
braidlet analyse onek1k.h5ad \
  --backed \
  --donor donor_id \
  --identity-key cell_type \
  --stratum sex \
  --batch-key pool_number \
  --rare-identity-strategy shrink \
  --out results_onek1k
```

## 4. Saving and projecting trained programmes (`DonorProgrammes`)

`res.write(...)` saves `programmes.npz` including the discovery pseudo-cell gene-share
reference and `median_total`. Load trained programmes to score a held-out validation cohort on
the exact discovery scale:

```python
from braidlet import DonorProgrammes

prog = DonorProgrammes.load("results_discovery/programmes.npz")
query_scores = prog.score(
    query_adata.X,
    query_adata.var_names,
    identities=query_adata.obs["cell_type"],
)
query_res = bl.estimate(
    query_scores,
    donors=query_adata.obs["donor_id"],
    identities=query_adata.obs["cell_type"],
    strata=query_adata.obs["condition"],
    eb_shrink=True,
)
```
