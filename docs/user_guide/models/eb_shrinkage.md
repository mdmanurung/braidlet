# Empirical-Bayes Rare-Subtype Shrinkage

**Within-stratum Empirical-Bayes (EB) shrinkage** (`rare_identity_strategy="shrink"` in
{func}`~braidlet.analyse`, or `eb_shrink=True` in {func}`~braidlet.estimate` and
{func}`~braidlet.coexpression`) retains **100% of donors** when fine-grained single-cell
ontologies contain structural zeros ($n_{dk} = 0$ or $1$ cells in rare subtypes such as
`cDC1`, `ASDC`, `pDC`, or `Plasmablast`).

The advantages of within-stratum EB shrinkage are:

-   Rescues donor retention from `0%–33%` (complete case) to `100%` across fine PBMC atlases
    (12–42 subtypes; {cite:p}`Stephenson2021,Perez2022,Yazar2022`).
-   Zero cross-stratum leakage: Dirichlet–Multinomial and Gaussian–Gaussian priors are fit
    strictly within each stratum and refit inside every leave-one-subject-out jackknife fold.
-   Paired with `posterior=True` Bayesian posterior variance addition, guarantees unbiasedness
    under the prior and non-negative PSD component estimates even at high sparsity.

The limitations of within-stratum EB shrinkage include:

-   Conservatively attenuates the pairing gap $\Delta$ toward zero when subtypes are heavily
    shrunk (tracked analytically by `eb_delta_attenuation` $= \bar{\gamma}_p \bar{\gamma}_m$).
-   Independent-prior `posterior=True` omits off-diagonal cross-identity prior covariances
    $\operatorname{Cov}(\mu_{dk}, \mu_{d\ell})$, so at extreme sparsity and large $D$ under
    shared cross-lineage activity, $A$ and $\Delta$ coverage can drop slightly below nominal 95%.

:::{figure} figures/eb_shrinkage_model.png
:align: center
:alt: Hierarchical graphical model of within-stratum Empirical-Bayes shrinkage, donor retention, and BLUP reliability weight
:width: 96%

**Within-stratum Empirical-Bayes shrinkage.** Dirichlet–Multinomial priors on cell fractions and
Gaussian–Gaussian BLUP priors on within-identity means are fit strictly inside each stratum $s$
(zero cross-stratum leakage) and refit in every jackknife fold. Adding exact posterior variance
under `posterior=True` preserves non-negative component estimates while rescuing donor retention
from near 0% to 100% on sparse fine-subtype ontologies.
:::

```{topic} Tutorials:

-   {doc}`/tutorials/workflows/contrasts_and_eb`
-   {doc}`/user_guide/background/multi_atlas_synthesis`
```

## Preliminaries

On coarse 6-lineage PBMC panels, almost every donor has $\ge 2$ cells per lineage so
complete-case filtering (`rare_identity_strategy="drop_donors"`) retains 90–100% of donors. On
fine-grained annotations (`author_cell_type` with 12–42 subtypes), the probability that a donor
has at least 2 cells in *every* rare subtype rapidly approaches zero (complete-case retains only
`129 / 1,554 = 8.3%` of donors across four human PBMC atlases).

When `rare_identity_strategy="shrink"` is selected:

1. Programme discovery runs in **available-case** mode (`available_case=True`), computing gene
   screening and donor covariances strictly from observed $(d, k)$ cells without imputing
   missing subtypes or borrowing information across strata.
2. Within each stratum $s$, EB shrinkage produces posterior proportions, BLUP donor-identity
   means, and exact posterior variances before calling `decompose(..., posterior=True)`.

## Mathematical formulation

Within stratum $s$, let $n_{dk}$ be the cell count for donor $d$ in identity $k$ (with donor
total $N_d = \sum_\ell n_{d\ell}$), $\hat{m}_{dkj}$ the observed mean score when $n_{dk} \ge 1$,
and $v_{dkj} = s_{dkj}^2 / n_{dk}$ its within-cell sampling variance.

**1. Dirichlet–Multinomial posterior proportions**: Estimating prior concentration vector
$\hat{\alpha}_s = (\hat{\alpha}_{s1}, \dots, \hat{\alpha}_{sK})$ by method of moments within
stratum $s$ yields posterior mean proportions and posterior covariance:

```{math}
:nowrap: true

\begin{align}
  \hat{\pi}_{dk} &= \frac{n_{dk} + \hat{\alpha}_{sk}}{N_d + \hat{\alpha}_{s0}}, \qquad
  \hat{\alpha}_{s0} = \sum_{\ell=1}^{K} \hat{\alpha}_{s\ell}, \\
  \Sigma^{\text{post}}_d &= \frac{\operatorname{diag}(\hat{\pi}_d) - \hat{\pi}_d \hat{\pi}_d^\top}
                                 {N_d + \hat{\alpha}_{s0} + 1}.
\end{align}
```

**2. Vectorized Gaussian–Gaussian EB BLUP means**: Estimating within-stratum prior mean
$\hat{\mu}_{skj}$ and biological between-donor variance $\hat{\tau}_{skj}^2$ via method of
moments yields shrinkage weight $\gamma_{dkj}$, BLUP mean, and exact posterior variance:

```{math}
:nowrap: true

\begin{align}
  \gamma_{dkj} &= \begin{cases}
    \dfrac{\hat{\tau}_{skj}^2}{\hat{\tau}_{skj}^2 + v_{dkj}}, & n_{dk} \ge 1, \\[6pt]
    0, & n_{dk} = 0,
  \end{cases} \\
  \hat{m}^{\text{EB}}_{dkj} &= \hat{\mu}_{skj} + \gamma_{dkj}(\hat{m}_{dkj} - \hat{\mu}_{skj}), \\
  \hat{v}^{\text{post}}_{dkj} &= (1 - \gamma_{dkj}) \hat{\tau}_{skj}^2.
\end{align}
```

**3. Bayesian posterior variance expectation (`posterior=True`)**: Rather than subtracting
sampling noise (which can turn negative when BLUPs shrink variance), `decompose(..., posterior=True)`
**adds** the exact posterior variance terms:

```{math}
:nowrap: true

\begin{align}
  \mathbb{E}\!\left[V(\pi, \mu) \mid \text{data}\right]
  = V_{\text{raw}}\!\left(\hat{\pi}, \hat{m}^{\text{EB}}\right) + B_{\text{post}}(\Sigma^{\text{post}}, \hat{v}^{\text{post}}).
\end{align}
```

```{eval-rst}
.. list-table::
   :widths: 22 58 20
   :header-rows: 1

   * - Mathematical quantity
     - Description
     - Code column / field
   * - :math:`\hat{\pi}_{dk},\; \hat{m}^{\text{EB}}_{dkj}`
     - Within-stratum Dirichlet–Multinomial posterior proportions and Gaussian BLUP means.
     - ``rare_identity_strategy="shrink"`` / ``eb_shrink=True``
   * - :math:`\bar{\gamma}_p \bar{\gamma}_m`
     - Analytical reliability factor predicting expected :math:`\Delta` attenuation under shrinkage.
     - ``eb_delta_attenuation``
   * - ``support_mode``
     - Indicates complete-case (``"complete_case"``) vs EB-shrunk (``"eb_shrunk"``) estimation.
     - ``diagnostics["support_mode"]``
   * - Imputed cell fraction
     - Fraction of :math:`(d, k)` cells with :math:`n_{dk} < \text{min\_cells}` filled by the stratum prior.
     - ``diagnostics["eb_shrink"]``
```

## Inference

- **In-fold LOO EB refitting**: Inside {func}`~braidlet.tl.jackknife`, leaving donor $u$ out
  refits $(\hat{\alpha}_s, \hat{\mu}_{skj}, \hat{\tau}_{skj}^2)$ on the remaining $U - 1$
  donors so jackknife SEs and 95% CIs account for hyperparameter estimation uncertainty.
- **EB-aware batch sensitivity**: Passing `batch_key` with `rare_identity_strategy="shrink"`
  runs {func}`~braidlet.tl.batch_stratified_decomposition` with `eb_shrink=True`, applying
  within-batch EB shrinkage so fine-subtype panels achieve 100% batch-sensitivity coverage
  rather than dropping empty batches.
- **Calibration**: On end-to-end raw Negative Binomial simulations spanning `1%–58%` missing
  cells (`D = 30` and `D = 80`), EB retains `100%` of donors, holds composition $C$ unbiased
  (`0.98×–1.13×`, `100%` CI coverage), and attenuates $\Delta$ conservatively (`0.97×–0.77×`),
  closely tracked by `eb_delta_attenuation` (`0.92–0.68`; see
  {doc}`/user_guide/background/benchmarks_and_validation`).

## Tasks

### Analysing a sparse fine-subtype cohort

```python
>>> import braidlet as bl
>>> res = bl.analyse(
...     adata,
...     donor_key="donor_id",
...     stratum_key="disease",
...     identity_key="fine_cell_type",
...     batch_key="pool",
...     covariate_keys=["pool", "sex", "age"],
...     rare_identity_strategy="shrink",
... )
>>> res.diagnostics["support_mode"]
'eb_shrunk'
>>> res.components[["stratum", "programme", "delta_share", "eb_delta_attenuation"]]
```

### Checking shrinkage diagnostics before interpreting $\Delta$

```python
>>> res.diagnostics["eb_shrink"]
>>> res.batch_sensitivity[["stratum", "programme", "n_batches_used", "batch_flag"]]
```
