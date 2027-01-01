# Interpreting Results

This guide explains how to interpret `braidlet` v1.0.0 outputs: tier-invariant variance shares,
donor-level abundance–expression coupling, adaptive-frontier contrasts, hierarchical lineage
decompositions, and chunked annotation audit flags.

## Multi-tier variance decomposition (`m.variance(tier="all")`)

- **Variance shares (`*_share`)**: Always compare programmes and cohorts using proportions of
  `observed` variance ($V_{\text{obs}}$) rather than raw variances, which depend on score scale.
- **Exact tier conservation**: Because every coarse tier aggregates the same full leaf-level
  posterior expectation, `observed` variance ($V_{\text{obs}}$) remains identical across all
  ontology tiers (numerical tolerance $< 10^{-12}$). Moving from a coarse tier $t_1$ to a finer
  tier $t_2$ redistributes variance between cell-type composition and cell-intrinsic expression
  with exact four-term conservation: $\Delta C + \Delta A + \Delta I + \Delta\Delta = 0$.
- **Donor-level abundance–expression coupling ($\Delta$)**:
  - $\Delta > 0$ (amplification): donors whose cell-type composition elevates the programme
    score also tend to exhibit higher cell-intrinsic expression within those cell types.
  - $\Delta < 0$ (buffering): cell-type abundance and cell-intrinsic expression vary in
    opposite directions across donors, dampening bulk variance.
  - $\Delta \approx 0$ is purely descriptive and does not establish statistical independence.
- **Permutation test (`delta_perm_p`, `delta_vs_perm`)**: Computes an exact two-sided batch- or
  subject-blocked permutation $p$-value comparing observed $\Delta$ against the finite-$D$ null
  expectation $-I / (D - 1)$. Returns `NaN` when `n_exch_blocks == 0` (every donor occupies a
  singleton batch or subject block).
- **Jackknife standard errors and 95% confidence intervals**: Every variance component and
  share includes leave-one-donor (or delete-$d$ cluster) jackknife standard errors and 95%
  confidence intervals (`*_low`, `*_high`). Treat intervals crossing zero as inconclusive,
  particularly when the number of independent biological donors is small ($U < 30$).
- **Batch adjustment (`batch_mode="adjust"`)**: Fits restricted maximum likelihood `(1|batch)`
  random effects in both the tree-structured logistic-normal composition model and the
  three-level Gaussian expression mixed model using a scale-profiled intraclass-correlation
  M-step, then removes between-batch variance via the Law of Total Variance. Comparing
  `observed` with `v_obs_unadjusted` quantifies between-batch variance inflation without
  overfitting fixed batch effects.

## Zero-leakage contrasts and the residual lineage category (`m.contrast()`)

- **Adaptive frontier $\mathcal{F}$ and residual lineage pooling**: `braidlet` traverses the
  ontology top-down according to unique biological donor support (`min_donors_per_arm`). Sparse
  fine subtypes that lack sufficient donor support are aggregated into explicit residual
  lineage categories (`Parent::other`), maintaining **100% cell retention**
  (`excluded_fraction_mass == 0.0`). Synthetic `P::other` nodes remain in the compositional
  simplex and the hierarchical lineage decomposition, but are excluded from leaf-level multiple
  testing (`bh_excluded=True`) so they do not dilute leaf-level Benjamini–Hochberg false
  discovery rate control.
- **Kitagawa–Oaxaca three-way and Shapley decomposition (`con.donor_split`)**:
  - `direct_ref`: $\sum_{u \in \mathcal{F}} q_{0u}(m_{1u} - m_{0u})$ — within-subtype
    cell-intrinsic expression shift evaluated at reference composition.
  - `indirect_ref`: $\sum_{u \in \mathcal{F}} (q_{1u} - q_{0u}) m_{0u}$ — cell-type
    compositional shift evaluated at reference cell-intrinsic expression.
  - `interaction_shift`: $\sum_{u \in \mathcal{F}} (q_{1u} - q_{0u})(m_{1u} - m_{0u})$ — joint
    shift in composition and cell-intrinsic expression.
  - Exact identities: `total == direct_ref + indirect_ref + interaction_shift`,
    `activity == direct_ref + 0.5 * interaction_shift`,
    `composition == indirect_ref + 0.5 * interaction_shift`, and
    `bulk_shift == total + pairing_cov_shift` (where `pairing_cov_shift` reflects
    exposure-associated changes in donor-level abundance–expression coupling).
  - For continuous exposures (`exposure_type="continuous"`), `total == composition + activity`
    yields the exact product-rule slope per +1 unit of exposure (`direct_ref == activity`,
    `indirect_ref == composition`, `interaction_shift == 0`).
- **Simpson's cancellation**: Occurs when `total` or `bulk_shift` is near zero (non-significant
  in bulk), yet `activity` (cell-intrinsic expression) and `composition` have large effects of
  opposite sign, with at least one component statistically significant under the **Louis
  observed-information expectation-maximization wild-cluster bootstrap**.

## Hierarchical lineage decomposition (`m.telescoping()`)

For every interior parent lineage $P$ resolved into child subtypes $c \in \text{ch}(P)$,
`m.telescoping()` recursively decomposes the parent's apparent cell-intrinsic expression shift
into two exact components:

- **`intrinsic_activation`** ($\Delta \mu_P^{\text{intrinsic}}$): weighted within-subtype
  cell-intrinsic expression shifts across the child populations.
- **`sublineage_turnover`** ($\Delta \mu_P^{\text{comp}}$): fine-subtype compositional
  shifts in conditional child proportions $p_{c \mid P}$ weighted by baseline child expression
  means.
- **`parent_pairing_gap`** and **`direct_gls_parent_shift`**: compare the exact midpoint
  hierarchical decomposition (`max_telescoping_residual < 1e-15`) against the direct
  parent-level generalized least-squares fit, isolating exposure-associated changes in
  within-parent donor-level abundance–expression coupling.

A coarse lineage with `intrinsic_share > 0.70` indicates that most of the parent-level
expression shift reflects shared cell-intrinsic changes within its annotated subtypes, whereas
`turnover_share > 0.70` indicates that the apparent parent-level differential expression signal
is largely accounted for by fine-subtype compositional shifts. Because this algebraic
decomposition is descriptive, a high `turnover_share` is compatible with either physical
replacement of distinct subpopulations or transcriptional state transitions across
expression-defined subtype boundaries, and does not establish causal mediation or lineage fate.

## Chunked annotation audit (`m.annotation_audit()`)

`m.annotation_audit()` non-destructively evaluates cell-type assignment uncertainty
(`probs_obsm`, `conf_obs`, `tier_probs_obsm`) or zero-diagonal $k$-nearest-neighbor graph
connectivity (`connectivities_obsp`) in `16k`-row chunks:

- **`bleed_flag=True` and `telescoping_qc_status`**: Flag parent lineages where boundary
  spillover between sibling states reaches the same magnitude as the observed fine-subtype
  compositional shift or cell-intrinsic expression shift (reported by `soft_hard_ratio`,
  `sibling_boundary_rate`, and `max_continuum_bleed`), without altering the discrete-assignment
  estimates of the cell-level hierarchical mixed model.
- **`marginal_coherence_l1`**: Evaluates probability coherence between consecutive observed
  ontology tiers in Mode C (`tier_probs_obsm`).

## Summary diagnostic flags

```{eval-rst}
.. list-table::
   :widths: 28 24 48
   :header-rows: 1

   * - Flag / column
     - Location
     - What to check
   * - ``technical_flag=True``
     - ``m.discovery.technical``
     - >30% of the top-50 gene loading mass falls in technical gene families (e.g., immediate-early stress genes ``FOS/JUNB/DUSP1``) or the programme score correlates with donor log library size at :math:`|\rho| > 0.5`.
   * - ``crossfit_min_cosine < 0.8``
     - ``m.discovery.reproducibility``
     - The gene programme did not align reproducibly across cross-fit donor halves; treat downstream variance and contrast decompositions as exploratory.
   * - ``observed / v_obs_unadjusted < 0.8``
     - ``m.variance(batch_mode="adjust")``
     - Substantial between-batch variance (>20% of raw variance) was removed by restricted maximum likelihood ``(1|batch)`` posterior random-effects batch adjustment.
   * - ``is_other_pool=True`` / ``bh_excluded=True``
     - ``con.celltypes``
     - Sparse child subtypes were pooled into the residual lineage category ``Parent::other`` to maintain 100% cell retention without inflating leaf-level Benjamini–Hochberg false discovery rate control.
   * - ``telescoping_qc_status`` / ``bleed_flag``
     - ``m.annotation_audit()``
     - Boundary overlap or continuum spillover between sibling subtypes may confound fine-subtype compositional shifts versus cell-intrinsic expression shifts for the flagged parent lineage.
   * - ``milo_bidirectional=True`` / ``localized_did_de=True``
     - ``m.bridge()`` (Milo / LEMUR)
     - Opposing Milo neighbourhood differential abundance across sub-clusters within one coarse lineage, or sub-state LEMUR difference-in-differences differential expression diluted in lineage-wide pseudobulk differential expression.
```
