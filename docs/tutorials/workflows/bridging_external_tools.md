# Bridging external DE, DA, Milo & LEMUR outputs

`braidlet` complements—rather than replaces—dedicated gene-level DE, compositional DA, and
neighbourhood tools. {func}`~braidlet.bridge` connects outputs from `PyDESeq2` / `DESeq2`,
`dreamlet`, `edgeR`, `scanpy`, `crumblr`, `scCODA`, `propeller`, `Milo` / `pertpy`, `miloDE`,
and `LEMUR` directly onto an {class}`~braidlet.Analysis` object in one call.

## 1. Run `braidlet` with built-in baselines

Passing `baselines=True` runs moderated pseudobulk log2-CPM DE and CLR + Wilcoxon DA and
attaches `res.bridge` automatically:

```python
import braidlet as bl

adata = bl.simulate("two_group", n_donors=40, cells_per_donor=120, seed=0)
res = bl.analyse(
    adata,
    donor_key="donor",
    stratum_key="stratum",
    identity_key="identity",
    covariate_keys=["batch"],
    baselines=True,
    seed=0,
)
print(res.bridge.summary)
print(res.bridge.identity_da_bridge)
```

## 2. Attach external `PyDESeq2`, `crumblr`, or `Milo` tables

Column names from standard Python and R tools are auto-detected (`auto_adapt=True`):

```python
import pandas as pd

# Example external tables loaded from CSV / pertpy / R exports
pydeseq2_df = pd.read_csv("pydeseq2_per_lineage.csv")  # identity, gene, log2FoldChange, padj
crumblr_df = pd.read_csv("crumblr_da.csv")             # cell_type, logFC, adj.P.Val, SE
milo_obs = pd.read_csv("milo_nhoods_obs.csv")          # nhood_annotation, logFC, SpatialFDR, nhood_annotation_frac

res = bl.bridge(
    res,
    de=pydeseq2_df,
    da=crumblr_df,
    milo_da=milo_obs,
    top_k=30,
    fdr_cutoff=0.05,
)

# Inspect programme regime + DE overlap + sub-lineage Milo bidirectionality
print(res.bridge.summary[["programme", "regime", "batch_flag", "n_de_top_genes"]])
print(res.milo_bridge[["identity", "frac_nhoods_sig", "bidirectional_shift"]])
```

## 3. Attach `LEMUR` latent-embedding DE

When bridging `LEMUR` ({cite:p}`AhlmannEltze2025`), `adapt_lemur` detects localized
sub-lineage differential expression (`localized_did_de=True`) even when pan-lineage pseudobulk
DE is diluted:

```python
lemur_df = pd.read_csv("lemur_de.csv")
res = bl.bridge(res, lemur=lemur_df, cell_identities=adata.obs["identity"])
print(res.milo_bridge.query("localized_did_de"))
```

## 4. Export the synthesis figure

```python
res.plot("results_bridged/figures")
# Writes figures/bridge.{pdf,png} + figures/source_data/bridge_summary.csv
```
