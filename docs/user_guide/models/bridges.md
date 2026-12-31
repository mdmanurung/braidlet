# DE, DA, Milo & LEMUR Bridging

**Ecosystem bridging** (Python function {func}`~braidlet.bridge`, built-in baselines
{func}`~braidlet.pseudobulk_de` and {func}`~braidlet.differential_abundance`, and adapters in
`bl.tl`) links `braidlet`'s donor-level variance and contrast regimes directly to standard
differential expression, differential abundance, and neighbourhood/latent-embedding tools
(`PyDESeq2` / `DESeq2`, `dreamlet`, `edgeR`, `scanpy`, `crumblr`, `scCODA`, `propeller`,
`Milo` / `pertpy`, `miloDE`, and `LEMUR`).

The advantages of `braidlet` bridging are:

-   Single-call auto-adaptation (`bl.bridge(res, de=..., da=..., milo_da=..., milode=..., lemur=...)`)
    with automatic column detection across common R and Python output schemas.
-   Built-in moderated pseudobulk log2-CPM DE and CLR + Wilcoxon DA baselines (with paired
    `(1|donor)` GLS support and `backed="r"` chunked streaming) available via `baselines=True`.
-   Highlights sub-lineage discordances missed by coarse tables: `bidirectional_shift=True` in
    Milo bridges ({cite:p}`Dann2022`) and `localized_did_de=True` in `LEMUR` bridges
    ({cite:p}`AhlmannEltze2025`).

The limitations of `braidlet` bridging include:

-   Built-in `pseudobulk_de` uses moderated log2-CPM linear models rather than full Negative
    Binomial GLMs; for publication-grade per-gene NB DE, run `PyDESeq2` ({cite:p}`Love2014`)
    or `dreamlet` ({cite:p}`Hoffman2021`) and attach via `bl.bridge()`.
-   Programme-to-DE coverage measures overlap with each programme's `top_k` loading genes
    (default `30`), which captures dominant donor axes rather than every rare lineage-specific
    DE gene.

```{topic} Tutorials:

-   {doc}`/tutorials/workflows/bridging_external_tools`
-   {doc}`/tutorials/validation/stephenson_and_tms`
```

## Preliminaries

Standard single-cell cohort pipelines typically run per-cell-type pseudobulk DE and cell-type
or kNN-neighbourhood DA independently. When bulk and lineage DE disagree—such as bulk-only
compositional hits or bulk-masked Simpson's cancellations—connecting DE/DA tables to `braidlet`
explains *why* each programme or lineage behaves the way it does.

## Mathematical & schema mapping

`bl.bridge()` aligns external results onto the unified `braidlet` schema before computing
programme top-gene DE precision/coverage, identity-level CLR-vs-contrast concordance, and
neighbourhood bidirectionality:

```{eval-rst}
.. list-table::
   :widths: 22 48 30
   :header-rows: 1

   * - External tool / table
     - Auto-detected columns
     - Adapter & output table
   * - ``PyDESeq2`` / ``DESeq2`` / ``dreamlet`` / ``edgeR`` / ``scanpy``
     - ``gene`` / ``names`` / ``ID``; ``log2FoldChange`` / ``logFC``; ``padj`` / ``adj.P.Val`` / ``FDR``
     - :func:`~braidlet.tl.adapt_de` → ``res.bridge.programme_de``
   * - ``crumblr`` / ``scCODA`` / ``propeller``
     - ``identity`` / ``Cell Type``; ``logFC`` / ``Final Parameter``; ``adj.P.Val`` / ``Inclusion probability``
     - :func:`~braidlet.tl.adapt_da` → ``res.bridge.identity_da_bridge``
   * - ``Milo`` / ``pertpy`` (``mdata["milo"].obs``)
     - ``nhood_annotation``, ``logFC``, ``SpatialFDR``, ``nhood_annotation_frac``
     - :func:`~braidlet.tl.adapt_milo_da` → ``res.milo_bridge`` (``bidirectional_shift``)
   * - ``miloDE``
     - ``identity``, ``nhood``, ``gene``, ``logFC``, ``fdr``
     - :func:`~braidlet.tl.adapt_milode` → ``res.milo_bridge``
   * - ``LEMUR``
     - ``neighborhood``, ``gene``, ``lfc``, ``adj_pval``, ``did_lfc``, ``did_adj_pval``
     - :func:`~braidlet.tl.adapt_lemur` → ``res.milo_bridge`` (``localized_did_de``)
```

## Inference

- **Built-in pseudobulk DE** ({func}`~braidlet.pseudobulk_de`): Aggregates raw counts per
  `(donor, identity)`, filters genes by `min_counts` and `min_donors_expressed`, and fits
  either empirical-Bayes variance-moderated OLS or exact 1-RE Woodbury `(1|donor)` GLS with
  BH FDR per identity.
- **Built-in CLR DA** ({func}`~braidlet.differential_abundance`): Transforms counts with
  `pseudocount=0.5` to centred log-ratios and fits covariate-adjusted OLS or `(1|donor)` GLS
  alongside Mann–Whitney / paired Wilcoxon rank tests.
- **Regime classification**: `InterpretationBridge.summary` pairs each programme's biological
  variance/contrast regime cleanly alongside `batch_flag` (kept strictly orthogonal so technical
  batch sensitivity never overwrites biological regime labels).

## Tasks

### Running built-in baselines inside `bl.analyse()`

```python
>>> import braidlet as bl
>>> res = bl.analyse(
...     adata,
...     donor_key="donor",
...     stratum_key="stratum",
...     identity_key="identity",
...     covariate_keys=["batch"],
...     baselines=True,
... )
>>> res.bridge.summary[["programme", "regime", "batch_flag", "n_de_top_genes"]]
```

### Attaching external `PyDESeq2`, `crumblr`, or `Milo` tables

```python
>>> res = bl.bridge(
...     res,
...     de=pydeseq2_df,
...     da=crumblr_df,
...     milo_da=mdata["milo"].obs,
...     fdr_cutoff=0.05,
... )
>>> res.milo_bridge[["identity", "frac_nhoods_sig", "bidirectional_shift"]]
>>> bl.pl.bridge(res, de=res.de, da=res.da, milo_bridge=res.milo_bridge)
```
