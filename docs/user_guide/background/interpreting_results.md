# Interpreting Results

This reference summarizes the main output columns and diagnostic flags returned by
`m.variance()`, `m.contrast()`, `m.telescoping()`, `m.annotation_audit()`, `m.bridge()`, and
`Braidlet.from_hdprovi_drvi()`.

## Variance partitioning (`m.variance`)

- **Variance shares (`composition_share`, `activity_share`, `interaction_share`,
  `delta_share`)**: Compare programs and cohorts using shares of `observed` variance rather
  than raw variances, which depend on score scale. Across tiers (`tier="all"`), `observed`
  remains identical while variance redistributes among the four components.
- **Abundance–expression coupling (`delta`)**: Positive `delta` indicates amplification
  (donors whose composition elevates the score also show higher cell-intrinsic expression);
  negative `delta` indicates buffering; values near zero are descriptive and do not establish
  independence. Check `delta_perm_p` and `delta_vs_perm` (`NaN` when no exchangeable batch
  or subject block has size $\ge 2$).
- **Uncertainty and batch adjustment**: Inspect leave-one-donor (or delete-$d$) jackknife 95%
  confidence intervals (`*_low`, `*_high`); treat intervals spanning zero as inconclusive,
  especially in cohorts of fewer than 30 donors. Compare `observed` against `v_obs_unadjusted`
  under `batch_mode="adjust"` to quantify between-batch variance removed.

## Exposure contrasts (`m.contrast`)

- **Donor-level split (`con.donor_split`)**: Reports `bulk_shift`, `total`, `composition`,
  `activity`, `direct_ref`, `indirect_ref`, `interaction_shift`, and `pairing_cov_shift`
  (`bulk_shift == total + pairing_cov_shift`), with wild-cluster bootstrap `*_p` and `*_fdr`.
  For continuous exposures, values are per-unit slopes and `interaction_shift == 0`.
  Near-zero `total` alongside large, opposing, significant `composition` and `activity`
  indicates Simpson's cancellation.
- **Cell-type table (`con.celltypes`)**: Reports per-node proportions (`q_ref`, `q_alt`,
  `prop_shift`), centered log-ratio shifts (`clr_shift`, `clr_fdr`), and cell-intrinsic
  expression shifts (`activity_shift`, `activity_fdr`). Sparse siblings pooled into
  `Parent::other` carry `is_composite=True` and `is_leaf=False`, keeping
  `excluded_fraction_mass == 0.0` while staying excluded from leaf-level BH-FDR denominators.

## Hierarchical lineage decomposition (`m.telescoping`)

For each resolved parent lineage, `m.telescoping()` splits `parent_activity_shift` into
`child_intrinsic_shift` (within-subtype expression change) and `sublineage_turnover_shift`
(fine-subtype compositional shift), summarizing the compositional share in
`turnover_abs_share`. Comparing `parent_activity_shift` against `direct_gls_parent_shift`
yields `parent_pairing_gap` (shifts in within-parent abundance–expression coupling). High
`turnover_abs_share` (for example, `> 0.70`) indicates that fine-subtype compositional shifts
account for most of the apparent parent-level expression shift, whereas low values (`< 0.30`)
point to shared within-subtype changes. This decomposition is descriptive and does not
distinguish physical subpopulation replacement from state transitions across
expression-defined boundaries.

## Annotation audits, bridges, and HDProVI DRVI

- **Annotation audit (`m.annotation_audit`)**: Inspect `audit.nodes` (`differential_drop_flag`,
  `batch_drift_flag`), `audit.edges` (`bleed_flag`, `max_static_leakage_bound`,
  `max_diff_leakage_bound`), `audit.recommended_frontier`, and
  `audit.diagnostics["marginal_coherence_l1"]` (for `tier_probs_obsm`). Passing `audit=True`
  to `m.telescoping()` appends `bleed_turnover_bound`, `bleed_fragility_ratio`, and
  `telescoping_qc_status` (`clean`, `caution_bleed`, `artifact_risk`) without altering
  primary estimates.
- **External bridges (`m.bridge`)**: Inspect `programme_de` (`de_overlap_frac`,
  `mean_signed_log2fc`), `identity_da` (`external_clr_shift` vs. `braidlet_clr_shift`), and
  `milo_activity` (`milo_bidirectional`, `activity_mechanism`). When adapting LEMUR tables
  via `bl.tl.adapt_lemur()`, check `localized_did_de` for sub-state effects diluted in
  lineage-wide pseudobulk DE.
- **HDProVI DRVI (`from_hdprovi_drvi`)**: Check `m.metadata["hdprovi_drvi"]["posterior_caveat"]`
  (`False` for default `score_source="raw_counts"`; `True` for opt-in `"usage"` or `"z"`,
  where *P* values and intervals are exploratory because of variational shrinkage) and
  `m.programme_checks` (`technical_flag`, `technical_checked`, `reproducibility`).

## Quick-reference diagnostic flags

```{eval-rst}
.. list-table::
   :widths: 28 28 44
   :header-rows: 1

   * - Flag / column
     - Location
     - Interpretation
   * - ``technical_flag=True`` / ``technical_checked=False``
     - ``m.programme_checks``
     - Program loads on technical gene families or correlates with library size or batch; ``technical_checked=False`` marks single-seed DRVI imports without upstream technical metrics.
   * - ``reproducibility < 0.8``
     - ``m.programme_checks``
     - Low cross-fit donor-half alignment (discovered programs) or low multi-seed consensus stability (DRVI); treat downstream decompositions as exploratory.
   * - ``posterior_caveat=True``
     - ``m.metadata["hdprovi_drvi"]``
     - Fitted from opt-in neural posterior scores (``"usage"`` or ``"z"``); use default ``score_source="raw_counts"`` for formal donor-level inference.
   * - ``observed / v_obs_unadjusted < 0.8``
     - ``m.variance(batch_mode="adjust")``
     - More than 20% of raw donor variance was between-batch variance removed by random-effects batch adjustment.
   * - ``is_composite=True`` / ``is_leaf=False``
     - ``con.celltypes``
     - Sparse child subtypes were pooled into ``Parent::other`` to retain 100% of cells without inflating leaf-level BH-FDR control.
   * - ``telescoping_qc_status`` / ``bleed_flag``
     - ``m.telescoping(audit=True)`` / ``audit.edges``
     - Sibling boundary spillover may confound fine-subtype compositional shifts versus cell-intrinsic expression changes for that parent lineage.
   * - ``milo_bidirectional=True`` / ``localized_did_de=True``
     - ``bridge.milo_activity`` / ``adapt_lemur()``
     - Opposing Milo neighborhood DA within one lineage, or localized LEMUR sub-state DE diluted in lineage-wide pseudobulk tests.
```
