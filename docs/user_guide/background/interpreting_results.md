# Interpreting Results

This guide explains how to read `braidlet`'s variance shares, pairing gaps, contrast columns,
co-variation regimes, and automated diagnostic flags.

## Variance decomposition (`components.csv`)

- **Variance shares (`*_share`)**: Always compare programmes and cohorts using shares of
  `observed` variance rather than raw variances, which depend on score scale.
- **Pairing gap ($\Delta$)**:
  - $\Delta > 0$ (amplification): donors whose cell-type mixture raises the programme score also
    tend to have higher within-identity activity in those cells.
  - $\Delta < 0$ (buffering): abundance and within-identity activity move in opposing directions
    across donors, dampening bulk variance.
  - $\Delta \approx 0$ is descriptive and does not prove statistical independence.
- **Permutation test (`delta_perm_p`, `delta_vs_perm`)**: Exact two-sided batch-blocked
  permutation $p$-value comparing observed $\Delta$ against the finite-$D$ null expectation
  $-I / (D - 1)$. Always read alongside `delta_share` and its jackknife CI, especially when
  $D < 30$.
- **All-component jackknife SEs and 95% CIs**: Every component and share carries leave-one-donor
  (or leave-one-subject) jackknife SEs and Student $t_{U-1, 0.975}$ 95% CIs (`*_low`,
  `*_high`). Treat `interval_approximate=True` ($U < 30$ independent donors) as rough ranges,
  and treat intervals crossing zero as inconclusive.
- **Retention & EB shrinkage (`retention.csv`, `support_mode`)**:
  - Under `support_mode="complete_case"`, retention below `70%` (`flag_low_retention=True`)
    means $\Delta$ describes a selected donor subset rather than the full cohort.
  - Under `support_mode="eb_shrunk"`, 100% of donors are retained via strictly within-stratum
    EB shrinkage (`posterior=True`); inspect `eb_delta_attenuation` and `diagnostics["eb_shrink"]`
    because heavily sparse subtypes shrink toward their stratum prior mean.
- **Batch sensitivity (`batch_sensitivity.csv`)**: `batch_flag=True` indicates that pooling
  within `batch_key` shifts $\Delta$ by $>10\%$ of `observed` variance, or reverses its sign
  above the near-zero noise gate ($0.5 \times \text{shift\_tolerance} \times \text{observed}$).
  `batch_flag` is kept strictly orthogonal to biological `regime` in `bridge()`.

## Two-group & continuous contrasts (`contrast_split.csv`)

- **Shapley vs Kitagawa–Oaxaca 3-way columns**:
  - `direct_ref`: $\sum_k q_{0k}(m_{1k} - m_{0k})$ — within-identity transcriptional shift at
    reference composition.
  - `indirect_ref`: $\sum_k (q_{1k} - q_{0k}) m_{0k}$ — compositional shift at reference
    activity.
  - `interaction_shift`: $\sum_k (q_{1k} - q_{0k})(m_{1k} - m_{0k})$, with
    `interaction_share = interaction_shift / total`.
  - Exact identities: `total == direct_ref + indirect_ref + interaction_shift`,
    `activity == direct_ref + 0.5 * interaction_shift`,
    `composition == indirect_ref + 0.5 * interaction_shift`, and
    `bulk_shift == total + pairing_cov_shift`.
  - For continuous exposures (`exposure_type="continuous"`), `total == composition + activity`
    gives the exact product-rule slope per +1 unit at the cohort mean (`direct_ref == activity`,
    `indirect_ref == composition`, `interaction_shift == 0`).
- **Simpson's cancellation**: Occurs when `total` is near zero (non-significant in bulk), yet
  `activity` (`direct_ref`) and `composition` (`indirect_ref`) have large, opposing signs with
  at least one statistically significant component.
- **Excluded identities (`contrast_split.csv`, `contrast_diagnostics.json`)**: If
  `excluded_identities` is non-empty, the split covers only the renormalised subset of
  estimable identities $\mathcal{E}_j$. Inspect `excluded_fraction_mass` directly in
  `contrast_split.csv` (a warning is emitted whenever `> 0.25`) before interpreting contrasts
  with many covariates or small strata.
- **Resolution sensitivity (`resolution == "coarse"`)**: Comparing fine `identity` vs `coarse`
  rows detects whether collapsing subtypes transfers composition variance into apparent
  activity (`resolution_flag=True` when $|\Delta\text{composition\_share}| > 0.10$).

## Bilinear co-variation (`coexpression_pairs.csv`)

- **Additive edge split**: Every estimable pair satisfies `r_obs == r_C + r_A + r_I + r_Delta`
  identically (`|r_obs| <= 1`; low-SNR features return `NaN`):
  - `r_C`: compositional Simpson's-paradox correlation driven by shared lineage abundance.
  - `r_A = r_A_intra + r_A_inter`: composition-deconfounded donor co-variation split into
    within-lineage (`top_intra_identity` / `top_intra_r`) and cross-lineage
    (`top_inter_pair` / `top_inter_r`) components. Undirected donor co-variation does not
    establish directed transcriptional regulation or paracrine signaling.
  - `r_I`, `r_Delta`: interaction and abundance–activity coupling (`r_Delta` tested against
    $-r_I / (U - 1)$).
- **Edge regimes**: Pairs with $|r_{\text{obs}}| \ge \text{strong\_r}$ (`0.45`) are labelled
  `compositional` ($|r_C| \ge \max(|r_A|, |r_\Delta|)$ and $|r_C| \ge 0.5|r_{\text{obs}}|$),
  `intrinsic` ($|r_A| \ge \max(|r_C|, |r_\Delta|)$ and $|r_A| \ge 0.5|r_{\text{obs}}|$), or
  `coupled_mixed`; remaining pairs are `weak`.
- **Differential co-variation (`coexpression_differential.csv`)**: Separates apparent
  disease-gained co-expression driven by composition (`diff_r_C`) or coupling (`diff_r_Delta`)
  from intrinsic within-lineage rewiring (`diff_r_A`).

## Summary diagnostic flags

```{eval-rst}
.. list-table::
   :widths: 26 24 50
   :header-rows: 1

   * - Flag / column
     - Location
     - What to check
   * - ``technical_flag=True``
     - ``programme_checks.csv``
     - >30% top-50 loading mass in technical gene families (e.g., immediate-early stress ``FOS/JUNB/DUSP1``) or :math:`|\rho| > 0.5` with donor log library size.
   * - ``crossfit_min_cosine < 0.8``
     - ``programme_checks.csv``, ``diagnostics.json``
     - Factor did not align stably across cross-fit donor halves; treat its downstream variance split as exploratory.
   * - ``flag_low_retention=True``
     - ``retention.csv``
     - Complete-case filtering dropped >30% of donors; re-run with ``rare_identity_strategy="shrink"``.
   * - ``batch_flag=True``
     - ``batch_sensitivity.csv``
     - Pooling within ``batch_key`` shifted :math:`\Delta` by >10% of observed variance or reversed its sign above the noise gate.
   * - ``resolution_flag=True``
     - ``contrast_split.csv``
     - Fine vs coarse ontology shifted ``composition_share`` by >10 percentage points; report granularity explicitly.
   * - ``milo_bidirectional=True`` / ``localized_did_de=True``
     - ``milo_bridge.csv`` / ``adapt_lemur`` output
     - Opposing Milo sub-cluster DA inside one coarse lineage, or sub-state LEMUR DiD DE diluted in pan-lineage pseudobulk DE.
```
