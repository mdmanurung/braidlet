# User guide

`braidlet` is composed of donor-level statistical estimators built around one finite-sample
noise-corrected algebraic identity. In the user guide, we provide an overview of each method
with emphasis on the math behind the estimator, how each mathematical variable maps to code
and output columns, and how to interpret diagnostics in real cohorts.

:::{figure} /_static/tasks.png
:align: center
:alt: Overview of braidlet stages and tasks
:class: img-fluid

Overview of the three-stage `braidlet` workflow: cross-fitted programme discovery and donor
sufficient statistics (Stage 1), four-way variance and pairing decomposition (Stage 2), and
contrasts, bilinear co-variation, and external DE/DA/Milo/LEMUR bridges (Stage 3).
:::

## Variance decomposition & programme discovery

```{eval-rst}
.. list-table::
   :widths: 22 60 18
   :header-rows: 1

   * - Method
     - Tasks
     - Reference
   * - :doc:`/user_guide/models/variance_decomposition`
     - Cross-fitted donor programme discovery, noise-corrected four-way variance decomposition (:math:`V_{\text{obs}} = C + A + I + \Delta`), jackknife CIs, batch-blocked pairing permutation tests
     - :cite:p:`Lun2016`
   * - :doc:`/user_guide/models/eb_shrinkage`
     - 100% donor retention on sparse fine cell-type ontologies via strictly within-stratum Dirichlet–Multinomial and Gaussian–Gaussian EB BLUP shrinkage with ``posterior=True`` variance expectation
     - :cite:p:`Stephenson2021,Yazar2022`
```

## Exposure contrasts & longitudinal designs

```{eval-rst}
.. list-table::
   :widths: 22 60 18
   :header-rows: 1

   * - Method
     - Tasks
     - Reference
   * - :doc:`/user_guide/models/contrasts`
     - Covariate-adjusted two-group, continuous-exposure, and paired repeated-measures ``(1|donor)`` contrasts; zero-fill-free Shapley & Kitagawa–Oaxaca 3-way splits; wild-cluster bootstrap FDR; annotation-granularity sensitivity
     - :cite:p:`Kitagawa1955,Oaxaca1973,DerSimonian1986,Swamy1972,Webb2023`
```

## Co-variation & ecosystem bridging

```{eval-rst}
.. list-table::
   :widths: 22 60 18
   :header-rows: 1

   * - Method
     - Tasks
     - Reference
   * - :doc:`/user_guide/models/coexpression`
     - Polarized composition-deconfounded donor co-variation (:math:`r_{\text{obs}} = r_C + r_{A,\text{intra}} + r_{A,\text{inter}} + r_I + r_\Delta`), quadratic depth adjustment, pooled batch jackknife, differential co-variation
     - :cite:p:`Su2023,Benjamini1995`
   * - :doc:`/user_guide/models/bridges`
     - Built-in moderated pseudobulk DE and CLR DA; unified adapters linking ``PyDESeq2``, ``dreamlet``, ``crumblr``, ``scCODA``, ``Milo``, ``miloDE``, and ``LEMUR`` to ``braidlet`` regimes
     - :cite:p:`Love2014,Hoffman2021,Dann2022,AhlmannEltze2025`
```

## Background

- {doc}`/user_guide/background/pipeline_overview`
- {doc}`/user_guide/background/statistical_theory`
- {doc}`/user_guide/background/interpreting_results`
- {doc}`/user_guide/background/benchmarks_and_validation`
- {doc}`/user_guide/background/multi_atlas_synthesis`

## Glossary

::::{tab-set}

:::{tab-item} Analysis

An {class}`~braidlet.Analysis` is the primary container returned by {func}`~braidlet.analyse`
and {func}`~braidlet.estimate`. It stores tidy pandas DataFrames (`components`, `donors`,
`profiles`, `coverage`, `retention`, `support`, `batch_sensitivity`, `programme_checks`,
`genes`), an optional {class}`~braidlet.Contrast`, learned {class}`~braidlet.DonorProgrammes`,
and optional DE/DA/Milo bridges. Call `.write(out_dir)` to persist reviewable CSV/JSON/NPZ
artifacts and `.plot(out_dir)` to export headless PDF/PNG figures.
:::

:::{tab-item} DonorProgrammes

A {class}`~braidlet.DonorProgrammes` object stores varimax-rotated gene loadings, within-donor
standardisation scales, and the discovery pseudo-cell reference (`reference` and
`median_total`). Persist trained programmes with `.save("programmes.npz")` and project new
query cohorts onto the exact discovery scale using `DonorProgrammes.load(...).score(...)`.
:::
::::

::::{tab-set}

:::{tab-item} Contrast

A {class}`~braidlet.Contrast` holds zero-fill-free covariate-adjusted two-group, continuous, or
paired repeated-measures splits (`split`, `composition`, `shift`, `adjusted`, `diagnostics`).
Every binary contrast satisfies `total == composition + activity == direct_ref + indirect_ref + interaction_shift`
and `bulk_shift == total + pairing_cov_shift` identically over estimable identities.
:::

:::{tab-item} Coexpression

A {class}`~braidlet.Coexpression` container holds polarized pairwise donor co-variation results
(`pairs`, per-stratum correlation `matrices`, optional between-stratum `differential`, and
`diagnostics`). Every pair satisfies `r_obs == r_C + r_A + r_I + r_Delta` with
`r_A == r_A_intra + r_A_inter`, paired with exact leave-one-subject-out (or covariance-pooled
batch) jackknife SEs and Benjamini–Hochberg FDR.
:::
::::

```{toctree}
:hidden: true
:maxdepth: 2

models/variance_decomposition
models/eb_shrinkage
models/contrasts
models/coexpression
models/bridges
background/pipeline_overview
background/statistical_theory
background/interpreting_results
background/benchmarks_and_validation
background/multi_atlas_synthesis
```
