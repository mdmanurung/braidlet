# Variance Decomposition & Programme Discovery

**Donor-level variance decomposition** (Python functions {func}`~braidlet.analyse` and
{func}`~braidlet.estimate`) partitions between-donor variation in mean single-cell programme
scores into four exact, finite-sample noise-corrected components: cell-type **composition**,
within-identity transcriptional **activity**, independent **interaction**, and signed
donor **pairing** ($\Delta$).

The advantages of `braidlet` variance decomposition are:

-   Exact algebraic identity ($V_{\text{obs}} = C + A + I + \Delta$) with finite-cell and
    multinomial fraction-covariance bias corrections.
-   Cross-fitted unsupervised donor programme discovery (`screen_in_folds=True`) that eliminates
    in-sample gene-selection and loading optimism, or drop-in scoring of curated gene sets.
-   CPU-native NumPy/SciPy implementation streaming `backed="r"` HDF5 atlases (>1M cells) with
    no GPU required.

The limitations of `braidlet` variance decomposition include:

-   Requires curated disjoint cell-type annotations (`identity_key`); the split between
    composition and activity depends on annotation granularity.
-   Jackknife 95% confidence intervals treat learned programme loadings and support masks as
    fixed (except within-stratum EB hyperparameters, which are refit inside every fold).
-   Complete-case support (`rare_identity_strategy="drop_donors"`) discards donors missing
    sparse subtypes; use `rare_identity_strategy="shrink"` on fine ontologies.

:::{figure} figures/variance_decomposition_model.png
:align: center
:alt: Schematic of braidlet fold-centered cross-fitted programme discovery and exact four-way variance decomposition
:width: 96%

**Donor-level variance decomposition workflow.** Raw counts are screened and Varimax-rotated inside
each donor-grouped cross-fit half (storing training gene means $c^{(A)}, c^{(B)}$ to keep held-out
scoring unbiased), aggregated to per-donor-identity sufficient moments, noise-corrected, and
partitioned identically into composition ($C$), activity ($A$), independent interaction ($I$), and
signed donor pairing ($\Delta$).
:::

```{topic} Tutorials:

-   {doc}`/tutorials/quick_start/api_overview`
-   {doc}`/tutorials/quick_start/data_loading`
-   {doc}`/tutorials/workflows/contrasts_and_eb`
```

## Preliminaries

`braidlet` takes as input a raw UMI count matrix $X$ with $N$ cells and $G$ genes (in-memory or
`backed="r"` `AnnData`), biological donor identifiers $d \in \{1, \dots, D\}$ (`donor_key`),
disjoint cell-identity labels $k \in \{1, \dots, K\}$ (`identity_key`), and optional stratum
(`stratum_key`), batch (`batch_key`), repeated-visit (`sample_key`), and donor-constant
nuisance covariates (`covariate_keys`).

When discovering programmes unsupervised, `braidlet` normalises counts via pooled `scran`
deconvolution ({cite:p}`Lun2016`; default `size_factors="scran"`) or library scaling
(`size_factors="library"`), screens the top `n_genes` by `donor_signal = activity / within`
inside each cross-fit donor half, subtracts finite-cell covariance inflation, and applies
deterministic top-$k$ eigendecomposition with Kaiser varimax rotation.

## Mathematical formulation

For $D$ samples, $K$ disjoint identities, and a cell-level programme score $s_i$:

```{math}
:nowrap: true

\begin{align}
  p_{dk} &= \frac{n_{dk}}{\sum_{\ell=1}^{K} n_{d\ell}}, \qquad
  \widehat{m}_{dk} = \frac{1}{n_{dk}} \sum_{i \in (d, k)} s_i, \qquad
  \widehat{Y}_d = p_d^\top \widehat{m}_d.
\end{align}
```

With nonnegative donor weights $\omega_d$ summing to $1$ (equal weights $1/D$, or equal-donor
weights $\omega_s = 1/(U m_u)$ when a donor $u$ contributes $m_u$ repeated samples in one
stratum), the between-donor variance of $\widehat{Y}_d$ decomposes identically into:

```{math}
:nowrap: true

\begin{align}
  V_{\text{obs}} &= \operatorname{Var}_\omega(p_d^\top m_d)
                  = C + A + I + \Delta, \\
  C &= \operatorname{Var}_\omega\!\left((p_d - \bar{p})^\top \bar{m}\right), \\
  A &= \operatorname{Var}_\omega\!\left(\bar{p}^\top (m_d - \bar{m})\right), \\
  I &= \sum_{d=1}^{D} \omega_d (m_d - \bar{m})^\top S_p (m_d - \bar{m}), \\
  \Delta &= V_{\text{obs}} - (C + A + I).
\end{align}
```

Here $V_\times = C + A + I$ is the variance expected if donor cell-type mixtures $p_d$ and
within-identity profiles $m_d$ were paired independently across all $D^2$ combinations, and
$\Delta = V_{\text{obs}} - V_\times$ is the signed **donor pairing gap**: $\Delta > 0$ means
composition and activity reinforce one another (amplification), whereas $\Delta < 0$ means
they oppose one another (buffering).

The core mathematical quantities map directly to columns in `Analysis.components` and
`Analysis.donors`:

```{eval-rst}
.. list-table::
   :widths: 22 58 20
   :header-rows: 1

   * - Mathematical quantity
     - Description
     - Code column / field
   * - :math:`V_{\text{obs}}`
     - Noise-corrected observed between-donor variance of :math:`\widehat{Y}_d` (raw plug-in in ``observed_raw``).
     - ``observed``
   * - :math:`C`
     - Variance from donor cell-type mixtures alone at mean activity :math:`\bar{m}` (share in ``composition_share``).
     - ``composition``
   * - :math:`A`
     - Variance from within-identity expression alone at mean mixture :math:`\bar{p}` (share in ``activity_share``).
     - ``activity``
   * - :math:`I`
     - Variance from mixture :math:`\times` activity products under independent pairing.
     - ``interaction``
   * - :math:`\Delta`
     - Signed pairing gap :math:`V_{\text{obs}} - (C + A + I)` with finite-:math:`D` null check ``delta_perm_p``.
     - ``delta``
   * - :math:`p_{dk},\; \widehat{m}_{dk}`
     - Per-donor, per-identity cell fractions and mean programme scores.
     - ``Analysis.profiles``
   * - :math:`(p_d - \bar{p})^\top \bar{m},\; \bar{p}^\top(m_d - \bar{m})`
     - Per-donor composition and activity coordinates used for pairing scatter plots.
     - ``comp_term``, ``act_term``
```

## Inference

`braidlet` estimates sampling noise and uncertainty at three layers (see
{doc}`/user_guide/background/statistical_theory` for full derivations):

1. **Finite-cell and multinomial bias correction**: {func}`~braidlet.tl.decompose` uses
   per-donor-identity within-cell variances $T_d = s_d^2 / n_d$ and unbiased multinomial
   fraction covariance $\Sigma_d = (\operatorname{diag}\hat{p}_d - \hat{p}_d\hat{p}_d^\top)/(n_d - 1)$
   to remove plug-in noise (`posterior=False`), or adds exact Bayesian posterior variance under
   Empirical-Bayes shrinkage (`posterior=True`).
2. **All-component leave-one-donor/subject-out jackknife**: {func}`~braidlet.tl.jackknife`
   computes vectorized $O(D K^2 J)$ SEs and Student $t_{U-1, 0.975}$ 95% CIs for every
   component and share, clustering repeated samples by biological subject.
3. **Batch-blocked pairing permutation test**: {func}`~braidlet.tl.pairing_permutation_test`
   permutes $(p_d, \Sigma_d)$ against $(m_d, T_d)$ within `batch_key` blocks (or whole subjects
   stratified by `(batch, visit_count)`) and tests $|\Delta - \bar{\Delta}_{\text{perm}}|$
   against the exact finite-$U$ expectation $-I/(U-1)$.

## Tasks

### Unsupervised programme discovery & variance decomposition

Run end-to-end discovery, cross-fitted scoring, decomposition, and QC on raw counts with
{func}`~braidlet.analyse`:

```python
>>> import braidlet as bl
>>> adata = bl.simulate("amplify", n_donors=40, cells_per_donor=120, seed=0)
>>> res = bl.analyse(
...     adata,
...     donor_key="donor",
...     identity_key="identity",
...     batch_key="batch",
...     covariate_keys=["batch"],
...     n_permutations=199,
... )
>>> res.components[["stratum", "programme", "composition_share", "activity_share", "delta_share", "delta_perm_p"]]
```

### Scoring curated gene sets or pre-computed cell scores

Pass `gene_sets` (a Python `dict` or `.gmt` path) or `scores_obsm` to bypass discovery, or call
{func}`~braidlet.estimate` directly on any cell-by-programme score matrix:

```python
>>> # On real human PBMC data, pass gene symbols such as {"ISG_IFN": ["IFI6", "ISG15", "IFIT3", "MX1"]}
>>> gene_sets = {"Module_A": list(adata.var_names[:6]), "Module_B": list(adata.var_names[6:12])}
>>> res = bl.analyse(
...     adata,
...     donor_key="donor",
...     identity_key="identity",
...     stratum_key="stratum",
...     gene_sets=gene_sets,
... )
```

### Checking programme reproducibility and batch sensitivity

Inspect split-half alignment (`reproducibility`, `crossfit_min_cosine`), automated species-aware
technical flags (`technical_flag`), and batch-stratified sensitivity (`batch_flag`):

```python
>>> res.programme_checks[["programme", "reproducibility", "crossfit_min_cosine", "technical_flag"]]
>>> res.batch_sensitivity[["stratum", "programme", "unadjusted_delta", "batch_pooled_delta", "batch_flag"]]
```
