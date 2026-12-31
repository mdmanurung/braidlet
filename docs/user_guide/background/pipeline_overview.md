# Pipeline Overview

`braidlet` executes one unified donor-level pipeline from raw single-cell counts to variance
decomposition, Kitagawa–Oaxaca and Shapley exposure contrasts, composition-deconfounded
co-variation, external DE/DA/Milo/LEMUR bridging, and publication-ready headless figures.

## End-to-end stages

1. **Input & fail-fast guards**: Accepts nonnegative raw UMI counts (`cells x genes`) in
   `AnnData` (in-memory or `backed="r"` HDF5), validating nonnegative integer counts, unique
   cell/gene IDs, biological donor ID (`donor_key`), optional capture/visit ID (`sample_key`,
   or `subject_key` alias) for repeated measures, required disjoint cell identities
   (`identity_key`), optional `stratum_key`, `batch_key`, `gene_symbol_col`, and
   sample-constant `covariate_keys`.
2. **Identities & rare-type handling**: Rare subtypes failing `min_cells` in fewer than
   `min_donor_frac` of donors are handled explicitly via `rare_identity_strategy`:
   - `"drop_donors"` (default): complete-case donor filtering (`support_mode="complete_case"`).
   - `"collapse_other"` / `"drop_identities"`: collapse or exclude rare subtypes with explicit
     mass tracking (NaN-padded when `store=True`).
   - `"shrink"`: available-case programme discovery (`gene_screen` + per-identity donor
     covariance with zero cross-stratum leakage) paired with within-stratum Empirical-Bayes
     Dirichlet–Multinomial proportions and vectorized BLUP donor-identity means/variances
     (`posterior=True`, `support_mode="eb_shrunk"`, refit inside every LOO jackknife fold),
     retaining 100% of donors on structural-zero fine cell-type panels.
3. **Normalisation**: Default `size_factors="scran"` runs pooled deconvolution
   `log1p(count / s)` ({cite:p}`Lun2016`) using an exact 1-D FFT circulant solver and bounded
   `O(chunk)` RAM streaming on `backed="r"` HDF5 files; `size_factors="library"` provides fast
   library scaling. `use_raw=True` and `normalized=True` (for `gene_sets` and `coexpression`)
   support standard Scanpy objects. Discovery reference gene shares and `median_total` are
   saved in `programmes.npz` (`DonorProgrammes.save()` / `.load()`).
4. **Donor moments & out-of-fold gene screening**: A single streaming pass stores per
   `(donor, identity)` counts, sums, sums of squares, library totals, and a cell sample. Every
   gene is decomposed; the top `n_genes` (default `3000`) by `donor_signal = activity / within`
   are retained after excluding species-aware technical gene families (`species="auto"`). With
   `screen_in_folds=True` (default), gene screening is re-run strictly inside each cross-fit
   donor half to remove gene-selection optimism.
5. **Programme discovery or external scoring**: Residualises donor means on `covariate_keys`
   plus log library size (with optional Frisch–Waugh within-donor centring via
   `centre_within_donor=True`), subtracts finite-cell covariance inflation using chunked
   centred BLAS (~24 MB scratch), and applies deterministic top-$k$ eigendecomposition plus
   Kaiser varimax rotation (auto-rank maximises split-half matched programmes at cosine
   $\ge 0.8$). Bypass discovery at any time with `gene_sets` (dict or GMT) or `scores_obsm`.
6. **Cross-fitted scoring & alignment diagnostics**: Each donor is scored strictly out-of-fold
   using programmes learned on the opposite donor half (never splitting repeated-measure
   subjects across halves and without shifting held-out scores to full-cohort means). Half-fit
   alignment unit-normalises overlapping screened gene vectors before computing cosine
   similarity; `reproducibility()` mirrors `screen_in_folds=True` inside each split half, and
   `crossfit_score_corr`, `crossfit_min_cosine`, and `crossfit_unreproduced` are logged in
   `diagnostics.json` and `programme_checks.csv` with warnings whenever
   `crossfit_min_cosine < 0.8`.
7. **Variance decomposition, uncertainty & batch sensitivity**: Within each stratum,
   {func}`~braidlet.tl.decompose` applies exact finite-cell and multinomial bias corrections
   (or EB posterior expectation under `posterior=True`), {func}`~braidlet.tl.jackknife`
   computes $t_{U-1, 0.975}$ 95% CIs for all components and shares,
   {func}`~braidlet.tl.pairing_permutation_test` runs batch/subject-blocked permutations
   (`delta_perm_p`), and {func}`~braidlet.tl.batch_stratified_decomposition` checks batch
   sensitivity (`eb_shrink=eb_shrink`).
8. **Contrasts, co-variation & bridging**: Two-group, continuous, or paired longitudinal
   contrasts run via {func}`~braidlet.contrast`; pairwise gene/regulon/edge-list co-variation
   runs via {func}`~braidlet.coexpression`; native or external DE/DA/Milo/`miloDE`/`LEMUR`
   tables connect via {func}`~braidlet.bridge` and render with `braidlet.pl`.

## Persisted output directory

Calling `res.write("results_run")` (and optionally `co.write("results_run/coexpression")` and
`res.plot("results_run/figures", coexpression=co)`) creates a flat, reviewable output tree:

```{eval-rst}
.. list-table::
   :widths: 28 72
   :header-rows: 1

   * - File / directory
     - Contents
   * - ``components.csv``
     - Variance terms (``_raw`` and corrected), shares, :math:`t_{U-1}` 95% jackknife CIs for all components/shares, ``eb_delta_attenuation``, and batch-blocked ``delta_perm_p``.
   * - ``coverage.csv``, ``retention.csv``
     - Donor eligibility, batch assignment, and cell-yield comparison between included and excluded donors.
   * - ``donors.csv``, ``profiles.csv``
     - Per-donor observed/standardised programme scores (plus ``comp_term`` / ``act_term``) and per-donor-identity counts, fractions, and means.
   * - ``reference.csv``, ``stratum_reference.csv``
     - Common and stratum-specific mean identity fractions.
   * - ``support.csv``, ``batch_sensitivity.csv``
     - ``min_cells`` threshold sweep and unadjusted vs donor-weighted batch-stratified decomposition.
   * - ``programme_checks.csv``, ``genes.csv``, ``gene_screen.csv``, ``rank_choice.csv``
     - Fold-screened split-half reproducibility, ``crossfit_min_cosine``, species-aware technical QC, depth :math:`|\rho|`, gene loadings, variance screen, and rank selection curve.
   * - ``programmes.npz``
     - Persisted :class:`~braidlet.DonorProgrammes` weights, scales, and discovery pseudo-cell reference.
   * - ``contrast/``
     - Zero-fill-free Shapley & Kitagawa–Oaxaca 3-way split (``contrast_split.csv``), adjusted per-identity contributions (``contrast_adjusted.csv``), CLR abundance (``contrast_composition.csv``), per-identity shifts (``contrast_shift.csv``), and ``contrast_diagnostics.json``.
   * - ``coexpression/``
     - Pair table (``coexpression_pairs.csv``), summary (``coexpression_summary.csv``), differential co-variation (``coexpression_differential.csv``), component matrices (``matrices/*.csv``), and ``coexpression_diagnostics.json``.
   * - ``baselines/``
     - Moderated pseudobulk DE (``de.csv``), CLR + Wilcoxon DA (``da.csv``), and integrated bridge tables (``interpretation.csv``, ``programme_de_overlap.csv``, ``identity_de_coverage.csv``, ``identity_da_bridge.csv``, ``milo_bridge.csv``).
   * - ``figures/``
     - Headless ``braidlet.pl`` PDF/PNG suite (``decomposition``, ``pairing``, ``contrast``, ``coexpression``, ``bridge``) plus ``source_data/*.csv``.
   * - ``diagnostics.json``, ``run.json``
     - Settings, versions, ``support_mode``, cross-fit correlations, warnings, and CLI parameters.
```
