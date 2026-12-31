# Sparse fine subtypes with Empirical-Bayes shrinkage

On fine-grained single-cell ontologies (12–42+ subtypes), complete-case donor filtering
(`rare_identity_strategy="drop_donors"`) frequently discards 70–100% of donors because rare
subtypes (`cDC1`, `ASDC`, `pDC`, `Plasmablast`) have zero or one cell in many individuals.
This tutorial shows how `rare_identity_strategy="shrink"` retains **100% of donors** with zero
cross-stratum leakage and how to read the EB diagnostics.

## 1. Compare complete-case vs within-stratum EB shrinkage

```python
import braidlet as bl

adata = bl.simulate("rare", n_donors=40, cells_per_donor=120, seed=0)

res_cc = bl.analyse(
    adata,
    donor_key="donor",
    identity_key="identity",
    batch_key="batch",
    rare_identity_strategy="drop_donors",
    seed=0,
)
res_eb = bl.analyse(
    adata,
    donor_key="donor",
    identity_key="identity",
    batch_key="batch",
    rare_identity_strategy="shrink",
    seed=0,
)

print("Complete-case retained:", int(res_cc.coverage["included"].sum()), "/", len(res_cc.coverage))
print("EB-shrunk retained:    ", int(res_eb.coverage["included"].sum()), "/", len(res_eb.coverage))
```

## 2. Inspect shrinkage diagnostics & $\Delta$ reliability

Every EB run records `support_mode == "eb_shrunk"`, per-stratum imputed cell fractions in
`res_eb.diagnostics["eb_shrink"]`, and the analytical attenuation factor `eb_delta_attenuation`
($\bar{\gamma}_p \bar{\gamma}_m$) in `res_eb.components`:

```python
print(res_eb.diagnostics["support_mode"])
print(res_eb.diagnostics["eb_shrink"])
print(
    res_eb.components[
        [
            "stratum",
            "programme",
            "composition_share",
            "activity_share",
            "delta_share",
            "eb_delta_attenuation",
            "delta_perm_p",
        ]
    ]
)
```

How to read `eb_delta_attenuation`:

-   **$\ge 0.85$** (typical on 12–28 PBMC subtypes in large cohorts like OneK1K, Perez SLE, and
    Indonesia PBMC): minimal shrinkage; $\Delta$ estimates are nearly unattenuated.
-   **$0.50\text{–}0.85$** (typical on 42 subtypes in smaller cohorts like Stephenson Healthy):
    moderate shrinkage; $\Delta$ is conservatively attenuated toward zero while composition $C$
    remains unbiased.
-   **$< 0.50$**: heavy prior shrinkage; treat $\Delta$ magnitudes as conservative lower bounds
    and cross-check against a coarser lineage grouping.

## 3. EB-aware batch sensitivity

When `batch_key` is provided alongside `rare_identity_strategy="shrink"`,
`res_eb.batch_sensitivity` runs within-batch EB shrinkage (`eb_shrink=True`), ensuring batches
with sparse subtypes are evaluated cleanly rather than dropped:

```python
print(
    res_eb.batch_sensitivity[
        ["stratum", "programme", "n_batches", "delta_full", "delta_pooled", "batch_flag"]
    ]
)
```
