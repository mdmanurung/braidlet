# API overview

This 5-minute walkthrough demonstrates the core `braidlet` workflow on a synthetic two-group
single-cell cohort: programme discovery, four-way variance decomposition, Kitagawa–Oaxaca and
Shapley contrasts, composition-deconfounded co-variation, and headless figure export.

## 1. Simulate a donor-level cohort

`bl.simulate()` generates an `AnnData` object with raw integer UMI counts, three disjoint
identities (`A`, `B`, `C`), two biological programmes, two batches, and two donor strata:

```python
import braidlet as bl

adata = bl.simulate("two_group", n_donors=40, cells_per_donor=120, seed=0)
print(adata)
print(adata.obs[["donor", "identity", "batch", "stratum"]].head())
```

## 2. Run end-to-end variance decomposition & contrasts

Call {func}`~braidlet.analyse` with `donor_key`, `identity_key`, `stratum_key`, `batch_key`,
and `covariate_keys`:

```python
res = bl.analyse(
    adata,
    donor_key="donor",
    stratum_key="stratum",
    identity_key="identity",
    batch_key="batch",
    covariate_keys=["batch"],
    baselines=True,
    n_permutations=199,
    seed=0,
)
```

Inspect the compact summary, variance shares, and programme QC table:

```python
print(res.summary())
print(
    res.components[
        [
            "stratum",
            "programme",
            "composition_share",
            "activity_share",
            "interaction_share",
            "delta_share",
            "delta_perm_p",
        ]
    ]
)
print(
    res.programme_checks[
        ["programme", "reproducibility", "crossfit_min_cosine", "technical_flag"]
    ]
)
```

## 3. Inspect the two-group contrast split

Because `stratum_key` has two levels, `res.contrast` is computed automatically using leak-free
DerSimonian–Laird WLS and marginal-null wild-cluster bootstrap FDR:

```python
print(
    res.contrast.split[
        [
            "programme",
            "total",
            "composition",
            "activity",
            "direct_ref",
            "indirect_ref",
            "interaction_shift",
            "bulk_shift",
            "pairing_cov_shift",
            "total_fdr",
        ]
    ]
)
```

## 4. Decompose donor co-variation

Use {func}`~braidlet.coexpression` on a panel of genes to split bulk donor correlation into
compositional Simpson's paradox (`r_C`) vs intrinsic donor co-variation (`r_A`) and coupling
(`r_Delta`):

```python
co = bl.coexpression(
    adata,
    features=list(adata.var_names[:16]),
    donor_key="donor",
    identity_key="identity",
    stratum_key="stratum",
    batch_key="batch",
    batch_mode="pool",
    seed=0,
)
print(co.summary())
print(
    co.pairs.sort_values("r_A_fdr")[
        ["stratum", "feature_a", "feature_b", "r_obs", "r_C", "r_A", "top_intra_identity", "regime"]
    ].head()
)
```

## 5. Persist tables and figures

Export all tidy CSV/JSON/NPZ artifacts and up to 5 headless PDF/PNG figures (plus
`source_data/*.csv`):

```python
res.write("results_demo", overwrite=True)
co.write("results_demo/coexpression")
res.plot("results_demo/figures", coexpression=co)
```

You can run the exact same pipeline from the command line:

```bash
braidlet demo --scenario two_group --out results_demo --baselines --plots
```
