# Bilinear Co-Variation Decomposition

**Bilinear co-variation decomposition** (Python function {func}`~braidlet.coexpression`, CLI
`braidlet coexpression`) polarises `braidlet`'s exact finite-sample variance identity to pairs
of genes, gene sets, or pre-computed features, disentangling compositional Simpson's-paradox
co-expression ($r_C$) from composition-deconfounded within-lineage ($r_{A,\text{intra}}$) and
cross-lineage ($r_{A,\text{inter}}$) donor co-variation and abundance–activity coupling
($r_\Delta$).

The advantages of `braidlet` co-variation decomposition are:

-   Operates tissue-wide without pre-selecting a single target lineage, separating lineage
    markers (`0.0%` compositional FPR in NB benchmarks) from intrinsic donor co-variation.
-   Automatically applies donor-level linear + quadratic within-identity log-library-size
    residualization on raw counts (`adjust_depth=True`), suppressing sequencing-depth artifacts.
-   Attributes every edge to its dominant within-lineage cell type (`top_intra_identity`) and
    cross-lineage cell-type pair (`top_inter_pair`), pooled accurately across batches under
    `batch_mode="pool"`.
-   Accepts curated edge lists directly (e.g., `decoupler` CollecTRI or `LIANA` DataFrames).

The limitations of `braidlet` co-variation decomposition include:

-   Undirected donor-level co-variation ($r_A$) does **not** establish directed transcriptional
    regulation or paracrine ligand–receptor signaling; it identifies co-varying donor states.
-   When `batch_key` is supplied, `batch_mode` defaults to `"pool"` (pooling within valid
    batches); explicitly passing `batch_mode="block"` only blocks `delta_perm_p` while leaving
    point correlations unadjusted across batches.
-   Capped at `max_features=250` by default to bound $O(D K F^2)$ jackknife memory.

:::{figure} figures/coexpression_model.png
:align: center
:alt: Schematic of braidlet polarized composition-deconfounded donor co-variation decomposition
:width: 96%

**Polarized donor co-variation decomposition.** Within-identity quadratic log-depth residualization,
EB noise-safe off-diagonal covariance debiasing ($-\gamma_g\gamma_h V_{gh}$), and default
within-batch covariance pooling split the bulk correlation matrix $r_{\mathrm{obs}}$ identically
into lineage-marker Simpson's paradox ($r_C$), within-lineage ($r_{A,\mathrm{intra}}$) and
cross-lineage ($r_{A,\mathrm{inter}}$) intrinsic donor co-variation, and abundance–activity
coupling ($r_I + r_\Delta$).
:::

```{topic} Tutorials:

-   {doc}`/tutorials/workflows/coexpression_and_bridge`
-   {doc}`/user_guide/background/multi_atlas_synthesis`
```

## Preliminaries

Given a count matrix (in-memory or `backed="r"`), a set of features $g \in \{1, \dots, F\}$
(genes, GMT gene sets, `scores_obsm` columns, or inferred from a `pairs` DataFrame), donor IDs,
and disjoint identities, `braidlet` aggregates donor-identity means $m_{dkg}$ and within-cell
noise covariances. On raw counts (`normalized=False` and `adjust_depth=True`), donor-identity
means are residualised within each identity against linear and quadratic donor log-library size.

## Mathematical formulation

Polarising the exact finite-sample variance identity via
$\operatorname{Cov}(X, Z) = \tfrac{1}{4}\!\left(\operatorname{Var}(X + Z) - \operatorname{Var}(X - Z)\right)$
splits the noise-corrected observed donor covariance between features $g$ and $h$ into five
additive terms:

```{math}
:nowrap: true

\begin{align}
  \operatorname{Cov}_{\text{obs}}(Y_g, Y_h)
  &= C_{gh}
   + \underbrace{\sum_{k=1}^{K} A^{\text{intra}}_{k,gh}}_{A^{\text{intra}}_{gh}}
   + \underbrace{\sum_{1 \le k < \ell \le K} A^{\text{inter}}_{(k,\ell),gh}}_{A^{\text{inter}}_{gh}}
   + I_{gh}
   + \Delta_{gh}, \\
  r_{\text{obs}}(g, h)
  &= r_C(g, h) + r_{A,\text{intra}}(g, h) + r_{A,\text{inter}}(g, h) + r_I(g, h) + r_\Delta(g, h).
\end{align}
```

Correlation denominators enforce a `>= 5%` SNR floor (masking noise-dominated features to
`NaN`) and symmetric PSD scaling guaranteeing $|r_{\text{obs}}| \le 1$ while preserving exact
additivity. Between two strata, differential co-variation splits identically:

```{math}
:nowrap: true

\begin{align}
  \Delta r_{\text{obs}} = \Delta r_C + \Delta r_A + \Delta r_I + \Delta r_\Delta.
\end{align}
```

```{eval-rst}
.. list-table::
   :widths: 22 58 20
   :header-rows: 1

   * - Mathematical quantity
     - Description
     - Code column (`Coexpression.pairs`)
   * - :math:`r_C(g, h)`
     - Compositional Simpson's-paradox correlation driven solely by shared lineage abundance.
     - ``r_C``
   * - :math:`r_{A,\text{intra}}(g, h)`
     - Within-lineage composition-deconfounded donor co-variation (dominant lineage in ``top_intra_identity``).
     - ``r_A_intra``
   * - :math:`r_{A,\text{inter}}(g, h)`
     - Cross-lineage donor co-variation (dominant pair in ``top_inter_pair``).
     - ``r_A_inter``
   * - :math:`r_I(g, h),\; r_\Delta(g, h)`
     - Independent interaction and abundance–co-variation pairing (null-centred on :math:`-r_I/(U-1)`).
     - ``r_I``, ``r_Delta``
   * - Edge regime
     - ``compositional``, ``intrinsic``, ``coupled_mixed``, or ``weak`` (threshold ``strong_r=0.45``).
     - ``regime``
   * - :math:`\Delta r_C,\; \Delta r_A,\; \Delta r_\Delta`
     - Between-stratum differential co-variation components with Welch or paired jackknife BH FDR.
     - ``Coexpression.differential``
```

## Inference

- **Full-matrix in-fold jackknife SEs**: Every pair receives subject-clustered (or exact
  covariance-pooled batch under `batch_mode="pool"`, treating 2-donor batches as single
  leave-batch-out units) leave-one-subject-out jackknife SEs, refitting **both** quadratic
  log-depth residualization and EB shrinkage hyperparameters (`eb_shrink=True`) inside every
  jackknife fold on sufficient moments. Under `eb_shrink=True`, diagonal terms add exact
  univariate posterior variance while off-diagonal terms subtract attenuated within-cell sampling
  covariance $-\gamma_{dkg}\gamma_{dkh} V_{dk,gh}$ to preserve calibrated null FPR.
- **Hypothesis testing & FDR**: Two-sided Student-$t$ $p$-values (`r_Delta` centred on its
  exact finite-$U$ or batch-pooled null expectation) with Benjamini–Hochberg FDR
  ({cite:p}`Benjamini1995`) across all tested pairs (`r_obs_fdr`, `r_A_fdr`, `r_Delta_fdr`),
  plus Welch (unpaired) or paired/partially-paired subject-clustered differential tests in
  `Coexpression.differential`.

## Tasks

### Decomposing an immune gene panel with pooled batches

```python
>>> import braidlet as bl
>>> genes = ["ISG15", "IFI6", "IFIT3", "MX1", "CD3D", "CD3E", "MS4A1", "CD79A", "FOS", "JUNB"]
>>> co = bl.coexpression(
...     adata,
...     features=genes,
...     donor_key="donor_id",
...     identity_key="cell_type",
...     stratum_key="disease",
...     batch_key="batch",
...     batch_mode="pool",
...     eb_shrink=True,
... )
>>> co.pairs.sort_values("r_A_fdr")[["stratum", "feature_a", "feature_b", "r_obs", "r_C", "r_A", "top_intra_identity", "regime"]].head()
```

### Decomposing an external CollecTRI or LIANA edge list

```python
>>> import pandas as pd
>>> edges = pd.read_csv("collectri_edges.csv")  # columns: source, target
>>> co = bl.coexpression(
...     adata,
...     pairs=edges,
...     donor_key="donor_id",
...     identity_key="cell_type",
...     stratum_key="disease",
...     batch_key="batch",
...     batch_mode="pool",
... )
>>> co.differential.sort_values("diff_r_A_fdr")[["feature_a", "feature_b", "diff_r_obs", "diff_r_C", "diff_r_A", "diff_r_Delta", "diff_r_A_fdr"]].head()
```
