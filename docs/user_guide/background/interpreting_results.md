# Interpreting Results

This guide explains how to read `braidlet` v1.0.0's tier-invariant variance shares, pairing
gaps, adaptive-frontier contrasts, branch telescoping, and chunked annotation audit flags.

## Multi-tier variance decomposition (`m.variance(tier="all")`)

- **Variance shares (`*_share`)**: Always compare programmes and cohorts using shares of
  `observed` variance ($V_{\text{obs}}$) rather than raw variances, which depend on score scale.
- **Exact tier conservation**: Because every coarse tier aggregates the same full leaf
  posterior expectation, `observed` ($V_{\text{obs}}$) is identical across all tiers
  ($< 10^{-12}$). Moving from a coarse tier $t_1$ to a finer tier $t_2$ shifts variance
  between composition and activity with exact 4-term conservation:
  $\Delta C + \Delta A + \Delta I + \Delta\Delta = 0$.
- **Pairing gap ($\Delta$)**:
  - $\Delta > 0$ (amplification): donors whose cell-type mixture raises the programme score also
    tend to have higher within-identity activity in those cells.
  - $\Delta < 0$ (buffering): abundance and within-identity activity move in opposing directions
    across donors, dampening bulk variance.
  - $\Delta \approx 0$ is descriptive and does not prove statistical independence.
- **Permutation test (`delta_perm_p`, `delta_vs_perm`)**: Exact two-sided batch/subject-blocked
  permutation $p$-value comparing observed $\Delta$ against the finite-$D$ null expectation
  $-I / (D - 1)$. Returns `NaN` cleanly when `n_exch_blocks == 0` (every donor sits in a
  singleton batch/subject block).
- **Jackknife SEs and 95% CIs**: Every component and share carries leave-one-donor (or
  delete-$d$ cluster) jackknife SEs and 95% CIs (`*_low`, `*_high`). Treat intervals crossing
  zero as inconclusive, especially when independent biological donors $U < 30$.
- **Batch adjustment (`batch_mode="adjust"`)**: Fits REML `(1|batch)` random effects in both
  the TLN composition and Tree-BP activity layers with a scale-profiled ICC M-step, then
  removes between-batch variance via the Law of Total Variance (comparing `observed` vs
  `v_obs_unadjusted` quantifies batch variance inflation without fixed-effect overfitting).

## Zero-leakage contrasts & `P::other` frontier (`m.contrast()`)

- **Adaptive frontier $\mathcal{F}$ & `P::other` residual pooling**: `braidlet` walks the
  ontology top-down by unique biological donor support (`min_donors_per_arm`). Sparse
  sub-lineages that lack donor support are pooled into explicit `Parent::other` residual nodes,
  preserving **100% tissue mass** (`excluded_fraction_mass == 0.0`). Synthetic `P::other` nodes
  stay in the compositional simplex and telescoping sum, while being excluded from leaf-level
  multiple testing (`bh_excluded=True`) so they never dilute leaf BH-FDR.
- **Kitagawa–Oaxaca 3-way & Shapley split (`con.donor_split`)**:
  - `direct_ref`: $\sum_{u \in \mathcal{F}} q_{0u}(m_{1u} - m_{0u})$ — within-node
    transcriptional shift at reference composition.
  - `indirect_ref`: $\sum_{u \in \mathcal{F}} (q_{1u} - q_{0u}) m_{0u}$ — compositional shift
    at reference activity.
  - `interaction_shift`: $\sum_{u \in \mathcal{F}} (q_{1u} - q_{0u})(m_{1u} - m_{0u})$.
  - Exact identities: `total == direct_ref + indirect_ref + interaction_shift`,
    `activity == direct_ref + 0.5 * interaction_shift`,
    `composition == indirect_ref + 0.5 * interaction_shift`, and
    `bulk_shift == total + pairing_cov_shift`.
  - For continuous exposures (`exposure_type="continuous"`), `total == composition + activity`
    gives the exact product-rule slope per +1 unit (`direct_ref == activity`,
    `indirect_ref == composition`, `interaction_shift == 0`).
- **Simpson's cancellation**: Occurs when `total` / `bulk_shift` is near zero (non-significant
  in bulk), yet `activity` and `composition` have large, opposing signs with at least one
  statistically significant component under the **Louis observed-information EM wild-cluster
  bootstrap**.

## Multi-tier branch telescoping (`m.telescoping()`)

For every interior parent $P$ resolved into children $c \in \text{ch}(P)$, `m.telescoping()`
recursively partitions the parent's apparent activity shift into:

- **`intrinsic_activation`** ($\Delta \mu_P^{\text{intrinsic}}$): weighted within-child
  transcriptional shifts.
- **`sublineage_turnover`** ($\Delta \mu_P^{\text{turnover}}$): shifts in conditional child
  composition $p_{c \mid P}$ weighted by child baseline means.
- **`parent_pairing_gap`** & **`direct_gls_parent_shift`**: distinguishes exact midpoint
  telescoping (`max_telescoping_residual < 1e-15`) from the direct parent-level GLS fit when
  within-parent pairing shifts across exposure arms.

A coarse lineage with `intrinsic_share > 0.70` reflects genuine shared activation across
subtypes, whereas `turnover_share > 0.70` reveals that the coarse "DE" hit is actually driven
by compositional remodeling among its subtypes.

## Chunked annotation audit (`m.annotation_audit()`)

Non-destructively inspects label uncertainty (`probs_obsm`, `conf_obs`, `tier_probs_obsm`) or
zero-diagonal kNN graph connectivity (`connectivities_obsp`) in `16k`-row chunks:

- **`bleed_flag=True` / `telescoping_qc_status`**: Flags parent nodes where boundary bleed
  between sibling states reaches the same order as the observed sub-lineage turnover or
  intrinsic shift (`soft_hard_ratio`, `sibling_boundary_rate`, `max_continuum_bleed`), without
  perturbing the hard-tree Tree-BHDM estimates.
- **`marginal_coherence_l1`**: Checks probability coherence between consecutive present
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
     - >30% top-50 loading mass in technical gene families (e.g., immediate-early stress ``FOS/JUNB/DUSP1``) or :math:`|\rho| > 0.5` with donor log library size.
   * - ``crossfit_min_cosine < 0.8``
     - ``m.discovery.reproducibility``
     - Factor did not align stably across cross-fit donor halves; treat downstream splits as exploratory.
   * - ``observed / v_obs_unadjusted < 0.8``
     - ``m.variance(batch_mode="adjust")``
     - Substantial between-batch variance (>20% of raw variance) was removed by REML ``(1|batch)`` BLUP.
   * - ``is_other_pool=True`` / ``bh_excluded=True``
     - ``con.celltypes``
     - Sparse children were pooled into ``Parent::other`` to conserve 100% tissue mass without inflating leaf BH-FDR.
   * - ``telescoping_qc_status`` / ``bleed_flag``
     - ``m.annotation_audit()``
     - Sibling boundary overlap or continuum bleed may confound sub-lineage turnover vs intrinsic activation for the flagged parent.
   * - ``milo_bidirectional=True`` / ``localized_did_de=True``
     - ``m.bridge()`` (Milo / LEMUR)
     - Opposing Milo sub-cluster DA inside one coarse lineage, or sub-state LEMUR DiD DE diluted in pan-lineage pseudobulk DE.
```
