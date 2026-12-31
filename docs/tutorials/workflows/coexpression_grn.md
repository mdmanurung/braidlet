# Composition-deconfounded donor co-variation (`bl.coexpression`)

Standard bulk or cell-level correlation matrices conflate **compositional Simpson's paradox**
(two lineage markers correlated simply because T-cell or B-cell abundance varies across donors)
and **sequencing-depth artifacts** with genuine within-lineage donor co-variation. This
tutorial walks through {func}`~braidlet.coexpression` for gene panels, curated edge lists, and
multi-batch differential co-variation.

## 1. Decompose a gene panel with pooled batches

Always prefer `batch_mode="pool"` when `batch_key` has multiple batches with $\ge$ `min_donors`
donors per batch so both point correlations (`r_obs`, `r_C`, `r_A`, `r_Delta`) and identity
attributions (`top_intra_identity`, `top_inter_pair`) are pooled strictly within batches:

```python
import braidlet as bl

adata = bl.simulate("two_group", n_donors=40, cells_per_donor=120, seed=0)
genes = list(adata.var_names[:20])

co = bl.coexpression(
    adata,
    features=genes,
    donor_key="donor",
    identity_key="identity",
    stratum_key="stratum",
    batch_key="batch",
    batch_mode="pool",
    adjust_depth=True,  # default on raw counts: linear + quadratic log-depth residualization
    eb_shrink=True,     # optional: retain 100% of donors with in-fold EB jackknife refits
    seed=0,
)
```

Verify exact additivity and inspect compositional vs intrinsic edges:

```python
print(co.summary())

# Compositional Simpson's-paradox edges (high r_C, near-zero r_A)
print(
    co.pairs[co.pairs["regime"] == "compositional"][
        ["stratum", "feature_a", "feature_b", "r_obs", "r_C", "r_A", "r_Delta"]
    ].head()
)

# Composition-deconfounded donor co-variation edges (high r_A with lineage attribution)
print(
    co.pairs[co.pairs["regime"] == "regulatory"]
    .sort_values("r_A_fdr")[
        [
            "stratum",
            "feature_a",
            "feature_b",
            "r_obs",
            "r_C",
            "r_A",
            "r_A_intra",
            "top_intra_identity",
            "r_A_inter",
            "top_inter_pair",
            "r_A_fdr",
        ]
    ]
    .head()
)
```

## 2. Inspect differential co-variation between strata

When `stratum_key` has two levels (or `contrast_groups=(ref, alt)` is passed),
`co.differential` splits $\Delta r_{\text{obs}} = \Delta r_C + \Delta r_A + \Delta r_I + \Delta r_\Delta$
using Welch (unpaired) or paired subject-clustered jackknife SEs:

```python
print(
    co.differential.sort_values("diff_r_A_fdr")[
        [
            "feature_a",
            "feature_b",
            "diff_r_obs",
            "diff_r_C",
            "diff_r_A",
            "diff_r_Delta",
            "diff_r_A_fdr",
            "diff_r_Delta_fdr",
        ]
    ].head()
)
```

:::{note}
Undirected donor co-variation (`r_A`, `diff_r_A`) identifies co-varying transcriptional states
within or across lineages, not directed TF binding or paracrine ligand–receptor causality.
:::

## 3. Pass a CollecTRI or LIANA edge-list DataFrame directly

`pairs` accepts any DataFrame with standard column pairs (`source`/`target`,
`ligand`/`receptor`, `tf`/`target`, `gene_a`/`gene_b`):

```python
import pandas as pd

edges = pd.DataFrame(
    {"source": adata.var_names[:5], "target": adata.var_names[5:10]}
)
co_edges = bl.coexpression(
    adata,
    pairs=edges,
    donor_key="donor",
    identity_key="identity",
    stratum_key="stratum",
    batch_key="batch",
    batch_mode="pool",
)
co_edges.write("results_grn")
```

Or directly via CLI:

```bash
braidlet coexpression counts.h5ad \
  --donor donor_id \
  --identity-key cell_type \
  --stratum condition \
  --batch-key batch \
  --batch-mode pool \
  --pairs-csv collectri_edges.csv \
  --plots \
  --out results_grn
```
