# Zero-Leakage Contrasts and Hierarchical Lineage Decomposition

`m.contrast(exposure, ref=..., covariates=...)` and `m.telescoping()` combine donor-level
Kitagawa–Oaxaca and Shapley exposure contrasts with parent-to-child hierarchical lineage
decomposition. This formulation prevents differential expression in one lineage from leaking
into unrelated lineages and maintains 100% cell retention even when fine subtypes are sparsely
observed.

:::{figure} figures/contrasts_telescoping_model.png
:align: center
:alt: Adaptive frontier selection with residual lineage pooling, zero-leakage exposure contrasts, and hierarchical lineage decomposition
:class: img-fluid

Adaptive frontier selection pooling sparse subtypes into a residual lineage category
(`P::other`, left), zero-leakage univariate cell-intrinsic expression estimation paired with a
Louis observed-information wild-cluster bootstrap (top right), and exact bottom-up hierarchical
lineage decomposition (bottom right).
:::

## Adaptive frontier $\mathcal{F}$ and the residual lineage category (`P::other`)

Sparse fine subtypes—such as `ASDC` or rare myeloid populations in COVID-19 peripheral blood
mononuclear cells—cause flat contrast models to either drop underpowered subtypes or discard
cells from the cohort total. To maintain complete cell accounting, `braidlet` traverses the
cell-type ontology top-down and counts **unique biological donors** per exposure arm
(`min_donors_per_arm=3`, while forbidding `root` from entering $\mathcal{F}$):

- Well-supported leaf subtypes $E_P$ remain at full resolution.
- When a parent $P$ has $|E_P| \ge 2$ supported children and $|U_P| \ge 2$ arm-sparse children
  that jointly meet the donor-support threshold, the sparse children are aggregated via exact
  parallel-axis sufficient statistics into an explicit residual lineage category, `P::other`
  (`is_leaf=False`, `is_composite=True`). This composite node is never merged into named
  sibling subtypes and is excluded from leaf-level Benjamini–Hochberg false discovery rate
  control.
- Otherwise, the entire branch aggregates to parent $P$. Every branch therefore resolves
  cleanly while maintaining **100% cell retention** (`excluded_fraction_mass == 0.0`).

## Zero-leakage estimation and Louis wild-cluster inference

- **Cell-intrinsic expression shifts**: Estimated independently per cell type using univariate
  DerSimonian–Laird weighted least squares for cross-sectional cohorts or single-random-effect
  Woodbury generalized least squares (`(1|donor)`) for longitudinal designs. Precision weights
  are fitted strictly from nuisance covariates (`Z`), preventing differential expression in one
  lineage from leaking into unaffected sibling lineages.
- **Cell-type composition shifts**: Estimated from node-wise tree-structured logistic-normal
  fits combined through marginal g-computation averaged over observed covariates $Z_s$.
- **Uncertainty quantification and hypothesis testing**: Perturbs donor-level cell-intrinsic
  expression residuals jointly with **Louis observed-information** ($H_{\text{obs}}^{-1}$)
  expectation-maximization scores from the tree-structured logistic-normal model in a single
  wild-cluster bootstrap (using Rademacher weights for $U \ge 12$ donors and Webb-6 weights for
  $U < 12$ donors). Across 100 within-`Site` permutations of the Stephenson 2021 cohort
  (`6 -> 42` subtypes), the empirical type I error rate was `0.050–0.054`.

## Exact bottom-up hierarchical lineage decomposition

Starting from the adaptive frontier $\mathcal{F}$, `m.telescoping()` recurses bottom-up to
partition each parent lineage's expression shift into within-subtype cell-intrinsic expression
changes and fine-subtype compositional shifts:

- **Binary exposure**:
  $$\Delta\mu_P = \underbrace{\sum_{c \in \mathcal{C}_{\text{eff}}(P)} \bar w_{c|P}\,\Delta\mu_c}_{\text{within-subtype expression change}} + \underbrace{\sum_{c \in \mathcal{C}_{\text{eff}}(P)} \Delta w_{c|P}\,\bar\mu_c}_{\text{fine-subtype compositional shift}}, \qquad \text{closure residual} < 10^{-15}.$$
- **Continuous exposure**: Uses the exact quotient-rule derivative
  $w'_{c|P} = (q'_c - w_{0,c} q'_P) / q_{0,P}$, which is strictly invariant to exposure
  rescaling ($z \to 10z$).
- **Parent-level reconciliation**: Reports `parent_activity_shift` (the bottom-up decomposed
  parent shift), `direct_gls_parent_shift` (the direct parent-level generalized least-squares
  estimate), and `parent_pairing_gap = direct_gls_parent_shift - parent_activity_shift`, which
  captures exposure-associated shifts in within-parent donor-level abundance–expression
  coupling.

This decomposition is strictly algebraic and descriptive: a large fine-subtype compositional
shift is compatible with either physical replacement of subpopulations or transcriptional state
transitions across expression-defined annotation boundaries, and does not by itself establish
causal mediation or lineage fate.
