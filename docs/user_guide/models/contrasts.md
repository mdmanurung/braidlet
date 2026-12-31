# Two-Group, Continuous & Longitudinal Contrasts

**Exposure contrasts** (Python function {func}`~braidlet.contrast`, also triggered
automatically inside {func}`~braidlet.analyse` whenever `stratum_key` has two levels or
`contrast_groups` is specified) decompose an exposure-associated bulk programme shift into
**composition**, **within-identity activity**, and **interaction** shifts, plus the exact
**pairing covariance closure** (`pairing_cov_shift`).

The advantages of `braidlet` contrasts are:

-   Zero-fill-free estimation strictly over identities with finite adjusted estimates in both
    groups (never substituting zero for missing subtypes).
-   Unified support for independent two-group cohorts (DerSimonian–Laird WLS), continuous
    numeric exposures (exact product-rule slopes), and repeated-measures / longitudinal cohorts
    (1-random-intercept Woodbury GLS `(1|donor)` with closed-form Satterthwaite df).
-   Single-GEMM marginal-null Rademacher / Webb-6 wild-cluster bootstrap inference that
    preserves exact within-subject and cross-identity correlation without peeking at exposure.
-   Built-in annotation-granularity guard (`coarse_identities`) flagging shifts from activity
    into composition when fine subtypes are collapsed.

The limitations of `braidlet` contrasts include:

-   The Kitagawa–Oaxaca 3-way split (`direct_ref`, `indirect_ref`, `interaction_shift`) is
    strictly algebraic and descriptive; it does not assert causal mediation identification.
-   High-dimensional batch dummies (e.g., 27 batches in small strata) can leave rare identities
    unestimable and excluded from $\mathcal{E}_j$ even after per-identity empty-nuisance pruning;
    always inspect `excluded_fraction_mass` directly in `Contrast.split`.
-   Does not currently fit nested multi-level random effects or random slopes beyond `(1|donor)`.

:::{figure} figures/contrasts_model.png
:align: center
:alt: Schematic of braidlet contrast engine, geometric Kitagawa-Oaxaca and Shapley area split, and Simpson's cancellation forest plot
:width: 96%

**Exposure contrast architecture and geometric split.** Per-identity nuisance pruning, leak-free
DerSimonian–Laird WLS / Woodbury `(1|donor)` GLS, and single-GEMM marginal-null wild-cluster
bootstraps partition adjusted group shifts into exact Kitagawa–Oaxaca (`direct_ref`, `indirect_ref`,
`interaction_shift`) and symmetric Shapley (`composition`, `activity`) areas, exposing bulk-masked
Simpson's cancellations.
:::

```{topic} Tutorials:

-   {doc}`/tutorials/workflows/contrasts_and_eb`
-   {doc}`/user_guide/background/benchmarks_and_validation`
```

## Preliminaries

For each donor/sample $d$, identity $k$, and programme $j$, `braidlet` aggregates cell counts
$n_{dk}$, proportions $p_{dk}$, mean scores $m_{dkj}$, and within-cell sampling variances
$v_{dkj} = s_{dkj}^2 / n_{dk}$, together with a donor-constant exposure $z_d$ (binary group
indicator or continuous numeric variable such as age or severity), optional subject ID $u(d)$
for repeated measures, and centred nuisance covariates $W_d$.

## Mathematical formulation

### Binary exposure: Shapley 2-way & Kitagawa–Oaxaca 3-way split

Over the set of estimable identities $\mathcal{E}_j$ with non-negatively clipped, renormalised
adjusted group proportions $q_{0k}, q_{1k}$ and adjusted within-identity means
$m_{0kj}, m_{1kj}$ ({cite:p}`Kitagawa1955,Oaxaca1973`):

```{math}
:nowrap: true

\begin{align}
  \text{total}_j &= \sum_{k \in \mathcal{E}_j} \left(q_{1k} m_{1kj} - q_{0k} m_{0kj}\right), \\
  \text{composition}_j &= \sum_{k \in \mathcal{E}_j} (q_{1k} - q_{0k}) \frac{m_{1kj} + m_{0kj}}{2}, \qquad
  \text{activity}_j = \sum_{k \in \mathcal{E}_j} (m_{1kj} - m_{0kj}) \frac{q_{1k} + q_{0k}}{2}, \\
  \text{direct\_ref}_j &= \sum_{k \in \mathcal{E}_j} q_{0k}(m_{1kj} - m_{0kj}), \qquad
  \text{indirect\_ref}_j = \sum_{k \in \mathcal{E}_j} (q_{1k} - q_{0k}) m_{0kj}, \\
  \text{interaction\_shift}_j &= \sum_{k \in \mathcal{E}_j} (q_{1k} - q_{0k})(m_{1kj} - m_{0kj}).
\end{align}
```

These satisfy exact algebraic identities:

-   $\text{total} = \text{composition} + \text{activity} = \text{direct\_ref} + \text{indirect\_ref} + \text{interaction\_shift}$
-   $\text{activity} = \text{direct\_ref} + \tfrac{1}{2}\text{interaction\_shift}$ and
    $\text{composition} = \text{indirect\_ref} + \tfrac{1}{2}\text{interaction\_shift}$
-   **Bulk pairing closure**: $\text{bulk\_shift}_j = \text{total}_j + \text{pairing\_cov\_shift}_j$,
    where `pairing_cov_shift` captures the shift in within-stratum covariance
    $\sum_{k \in \mathcal{E}_j} \operatorname{Cov}(p_k, m_{kj})$.

### Continuous exposure: exact product-rule slope split

For numeric exposures $z$ (`exposure_type="continuous"` or $>2$ numeric levels), letting
$\beta_{q,k} = (\beta_{p,k} - q_k \sum_{\ell \in \mathcal{E}_j} \beta_{p,\ell}) / s_0$ denote
the renormalised proportion slope at $\bar{z}$:

```{math}
:nowrap: true

\begin{align}
  \text{total}_j = \frac{\partial \bar{Y}_j}{\partial z}\Big|_{\bar{z}}
                 = \underbrace{\sum_{k \in \mathcal{E}_j} \beta_{q,k} \bar{m}_{kj}}_{\text{composition}_j}
                 + \underbrace{\sum_{k \in \mathcal{E}_j} q_k \beta_{m,kj}}_{\text{activity}_j}.
\end{align}
```

```{eval-rst}
.. list-table::
   :widths: 22 58 20
   :header-rows: 1

   * - Mathematical quantity
     - Description
     - Code column (`Contrast.split`)
   * - :math:`\text{total}_j`
     - Plug-in adjusted mean shift :math:`\sum_k (q_{1k}m_{1kj} - q_{0k}m_{0kj})` or continuous slope.
     - ``total``
   * - :math:`\text{composition}_j,\; \text{activity}_j`
     - Symmetric Shapley 2-way split (equals product-rule slopes for continuous exposures).
     - ``composition``, ``activity``
   * - :math:`\text{direct\_ref}_j`
     - Within-identity activity shift evaluated at reference composition :math:`q_0`.
     - ``direct_ref``
   * - :math:`\text{indirect\_ref}_j`
     - Compositional shift evaluated at reference activity :math:`m_0`.
     - ``indirect_ref``
   * - :math:`\text{interaction\_shift}_j`
     - Co-variation of group-level proportion shifts and activity shifts across identities.
     - ``interaction_shift``
   * - :math:`\text{bulk\_shift}_j,\; \text{pairing\_cov\_shift}_j`
     - Precision-matched WLS bulk donor mean shift and exact gap explained by within-stratum pairing shift.
     - ``bulk_shift``, ``pairing_cov_shift``
   * - Excluded cell mass
     - Fraction of mean cell abundance dropped because an identity was unestimable (warns when ``> 0.25``).
     - ``excluded_fraction_mass``
   * - :math:`|\Delta\text{comp\_share}| > 0.10`
     - Granularity sensitivity flag comparing fine vs ``coarse_identities``.
     - ``resolution_flag``
```

## Inference

- **Leak-free DerSimonian–Laird WLS** ({cite:p}`DerSimonian1986`): Estimates biological
  variance $\hat{\tau}_k^2 = \max(0, \text{MSE}_Z - \bar{v})$ strictly from nuisance-only
  residuals $Z$ (excluding exposure) so weights $w_{dk} = 1/(\hat{\tau}_k^2 + v_{dk})$ never
  peek at the exposure and stay invariant across bootstrap draws.
- **1-RE Woodbury GLS `(1|donor)` + Satterthwaite df** ({cite:p}`Swamy1972`): For paired or
  longitudinal cohorts (`sample_key` / `subjects`), fits $y = X\beta + b_u + \varepsilon$ via
  weighted Swamy–Arora variance components and orthogonal Woodbury precision $A = A_w + A_b$,
  with closed-form Satterthwaite effective degrees of freedom $\nu_{\text{eff}}$.
- **Single-GEMM marginal-null wild-cluster bootstrap** ({cite:p}`Webb2023`): Multiplies
  null-model residuals by one independent subject weight $\xi_u$ (Rademacher $\{-1, +1\}$ for
  $U \ge 12$, Webb 6-point for $U < 12$) and applies the exact linear GLS operator in a single
  batched matrix product, preserving cross-identity and within-subject dependence. Separate
  marginal nulls test `composition` ($H_{0p}$), `activity` ($H_{0m}$), and composite-null
  `interaction_shift` ($\max(p_{H_{0p}}, p_{H_{0m}})$).

## Tasks

### Two-group contrast with annotation-granularity check

```python
>>> import braidlet as bl
>>> res = bl.analyse(
...     adata,
...     donor_key="patient_id",
...     stratum_key="Status",
...     identity_key="author_cell_type",
...     batch_key="Site",
...     covariate_keys=["Site", "sex"],
...     contrast_groups=("Covid", "Healthy"),
...     coarse_identities={"CD4_Naive": "T_cell", "CD8_TEM": "T_cell"},
...     rare_identity_strategy="shrink",
... )
>>> res.contrast.split[["programme", "resolution", "total", "direct_ref", "indirect_ref", "interaction_shift", "resolution_flag"]]
```

### Continuous exposure slope (e.g., clinical severity or age)

```python
>>> donor_meta = adata.obs.groupby("donor_id", observed=True)[["age_decades", "pool", "sex"]].first()
>>> con = bl.contrast(
...     scores,
...     donors=adata.obs["donor_id"],
...     identities=adata.obs["cell_type"],
...     groups=donor_meta["age_decades"],
...     covariates=donor_meta[["pool", "sex"]],
...     exposure_type="continuous",
...     n_permutations=999,
... )
>>> con.split[["programme", "total", "composition", "activity", "composition_fdr", "activity_fdr"]]
```

### Paired longitudinal repeated measures (`D0` → `D28`)

```python
>>> res_long = bl.analyse(
...     adata_paired,
...     donor_key="patient_id",
...     sample_key="patient_visit",
...     stratum_key="Collection_Day",
...     identity_key="pbmc_lineage",
...     rare_identity_strategy="shrink",
... )
>>> res_long.contrast.diagnostics["model"], res_long.contrast.diagnostics["inference"]
('lmm_random_intercept', 'wild_cluster_webb6')
```
