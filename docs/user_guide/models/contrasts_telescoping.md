# Zero-Leakage Contrasts & Multi-Tier Telescoping

`m.contrast(exposure, ref=..., covariates=...)` and `m.telescoping()` unify donor-level
Kitagawa–Oaxaca / Shapley exposure contrasts with parent-to-child hierarchical shift
decompositions while preventing cross-lineage DE leakage and sparse-subtype mass loss.

:::{figure} figures/contrasts_telescoping_model.png
:align: center
:alt: Adaptive frontier F with P::other, zero-leakage contrast, and bottom-up telescoping
:class: img-fluid

Adaptive frontier selection with `P::other` residual pooling (left), zero-leakage univariate
activity + Louis observed-information EM wild-cluster bootstrap (top right), and exact bottom-up
branch telescoping (bottom right).
:::

## Adaptive frontier $\mathcal{F}$ and `P::other` residual pooling

Sparse fine subtypes (such as `ASDC` or rare myeloid clusters in COVID-19 PBMCs) cause naive
flat contrasts to drop cell types or exclude tissue mass. `braidlet` walks the ontology top-down
counting **unique biological donors** per arm (`min_donors_per_arm=3`, forbidding `root` from
entering $\mathcal{F}$):

- Supported leaves $E_P$ remain at full fine resolution.
- When $|E_P| \ge 2$ and $|U_P| \ge 2$ arm-sparse children of $P$ jointly satisfy donor support,
  the rare children are pooled via exact parallel-axis sufficient statistics into an explicit
  composite node `P::other` (`is_leaf=False`, `is_composite=True`, excluded from leaf BH-FDR,
  never merged into named siblings).
- Otherwise the entire branch rolls up to $P$, maintaining **100% tissue mass conservation**
  (`excluded_fraction_mass == 0.0`).

## Zero-leakage estimation & Louis wild-cluster inference

- **Activity shifts**: Strictly univariate DerSimonian–Laird WLS (cross-sectional) or 1-RE
  Woodbury GLS `(1|donor)` (longitudinal), using nuisance-only (`Z`) weights so DE in one
  lineage never leaks into null siblings.
- **Composition shifts**: Node-wise TLN fits combined via marginal g-computation averaged over
  observed covariates $Z_s$.
- **Inference**: Perturbs donor-level activity residuals jointly with **Louis observed-information**
  ($H_{\text{obs}}^{-1}$) TLN EM scores in a single wild-cluster bootstrap (Rademacher weights
  for $U \ge 12$, Webb-6 weights for $U < 12$). On 100 real within-`Site` permutations of
  Stephenson 2021 (`6 -> 42` subtypes), empirical Type I error sits at `0.050–0.054`.

## Exact bottom-up cascading telescoping

Starting from frontier $\mathcal{F}$, `m.telescoping()` recurses bottom-up to decompose every
parent node's shift into child intrinsic activation plus sub-lineage composition turnover:

- **Binary exposure**:
  $$\Delta\mu_P = \underbrace{\sum_{c \in \mathcal{C}_{\text{eff}}(P)} \bar w_{c|P}\,\Delta\mu_c}_{\text{child intrinsic DE}} + \underbrace{\sum_{c \in \mathcal{C}_{\text{eff}}(P)} \Delta w_{c|P}\,\bar\mu_c}_{\text{sub-lineage turnover}}, \qquad \text{closure residual} < 10^{-15}.$$
- **Continuous exposure**: Exact quotient-rule derivative
  $w'_{c|P} = (q'_c - w_{0,c} q'_P) / q_{0,P}$, strictly invariant to exposure rescaling ($z \to 10z$).
- **Parent reconciliation**: Reports `parent_activity_shift`, `direct_gls_parent_shift`, and
  `parent_pairing_gap = direct_gls_parent_shift - parent_activity_shift`.
