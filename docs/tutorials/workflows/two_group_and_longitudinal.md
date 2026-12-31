# Two-group, continuous & longitudinal contrasts

This tutorial shows how to run all three contrast designs supported by {func}`~braidlet.analyse`
and {func}`~braidlet.contrast`:

1. Two-group cross-sectional cohorts with covariate adjustment and granularity guard.
2. Continuous numeric exposures (e.g., clinical severity, donor age).
3. Paired repeated-measures / longitudinal cohorts (`(1|donor)` Woodbury GLS with
   Satterthwaite degrees of freedom and Webb-6 / Rademacher wild-cluster bootstrap).

## 1. Two-group contrast with annotation-granularity check

Pass `coarse_identities` to test whether collapsing fine subtypes transfers compositional
turnover into apparent within-lineage activity (`resolution_flag=True` when
$|\Delta\text{composition\_share}| > 0.10$):

```python
import braidlet as bl

adata = bl.simulate("two_group", n_donors=40, cells_per_donor=120, seed=0)
coarse_map = {"A": "AB", "B": "AB", "C": "C"}

res = bl.analyse(
    adata,
    donor_key="donor",
    stratum_key="stratum",
    identity_key="identity",
    batch_key="batch",
    covariate_keys=["batch"],
    coarse_identities=coarse_map,
    seed=0,
)

cols = [
    "programme",
    "resolution",
    "total",
    "direct_ref",
    "indirect_ref",
    "interaction_shift",
    "bulk_shift",
    "pairing_cov_shift",
    "resolution_flag",
]
print(res.contrast.split[cols])
```

## 2. Continuous exposure slopes & Simpson's cancellation

When the exposure is numeric (such as clinical severity `0..5` or donor age in decades),
{func}`~braidlet.contrast` computes the exact product-rule derivative at the cohort mean
(`total == composition + activity` identically):

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
donor_meta = adata.obs.groupby("donor", observed=True)[["batch"]].first()
donor_meta["age_decades"] = rng.uniform(2.0, 8.0, size=len(donor_meta))

# Score cell-level programme scores or curated gene sets
scores = res.programmes.score(adata.X, adata.var_names, identities=adata.obs["identity"])
con_age = bl.contrast(
    scores,
    donors=adata.obs["donor"],
    identities=adata.obs["identity"],
    groups=donor_meta["age_decades"],
    covariates=donor_meta[["batch"]],
    exposure_type="continuous",
    n_permutations=999,
    seed=0,
)
print(
    con_age.split[
        ["programme", "total", "composition", "activity", "total_fdr", "composition_fdr", "activity_fdr"]
    ]
)
```

Look for **Simpson's cancellation**: cases where `total_fdr > 0.05` (masked in bulk) yet
`activity_fdr < 0.05` and `composition` points in the opposite direction (as seen for
`Cytotoxic` across Stephenson COVID-19 severity and `Myeloid_Alarmin` in Perez SLE flare).

## 3. Paired longitudinal `(1|donor)` LMM

When biological donors contribute repeated visits (e.g., `Pre` vs `Post`, or Acute `D0` vs
Convalescent `D28`), supply **both** `donor_key` (biological patient ID) and `sample_key`
(unique patient-visit ID):

```python
adata_long = bl.simulate("longitudinal", n_donors=32, cells_per_donor=120, seed=0)
res_long = bl.analyse(
    adata_long,
    donor_key="donor",
    sample_key="sample",
    stratum_key="stratum",
    identity_key="identity",
    centre_within_donor=True,  # Frisch-Waugh within-donor centring during discovery
    baselines=True,
    seed=0,
)

print(res_long.contrast.diagnostics["model"])      # 'lmm_random_intercept'
print(res_long.contrast.diagnostics["inference"])  # 'wild_cluster_rademacher' or 'wild_cluster_webb6'
print(res_long.contrast.split[["programme", "total", "direct_ref", "indirect_ref", "total_fdr"]])
```

Notice that `bl.analyse()` automatically keeps all visits of each donor inside the same
cross-fit split half, clusters jackknife resamples and permutations by biological subject, and
uses Webb-6 wild-cluster weights whenever $U < 12$ independent subjects.
