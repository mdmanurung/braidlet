# User guide

`braidlet` v1.0 unifies single-cell donor variance partitioning, multi-tier contrasts,
parent-to-child shift telescoping, and annotation QC around one identifiable cell-level
**Tree-Structured Bilinear Hierarchical Mixed Model (Tree-BHDM)**.

:::{figure} /_static/tasks.png
:align: center
:alt: Unified braidlet v1.0 Tree-BHDM architecture overview
:class: img-fluid

Architecture of `braidlet` v1.0: single-pass extract-and-detach streaming (Level 1),
Tree-Logistic-Normal composition plus Global/Branch/Leaf Tree-BP activity (Level 2), and one
`Braidlet` object exposing multi-tier variance, contrasts, telescoping, audits, and bridges.
:::

## Core model & workflows

```{eval-rst}
.. list-table::
   :widths: 26 56 18
   :header-rows: 1

   * - Guide
     - Scope
     - References
   * - :doc:`/user_guide/models/tree_bhdm`
     - Single-pass extract-and-detach streaming, exogenous Level-1 variance, node-wise Tree-Logistic-Normal (TLN), Global + Branch + Leaf Tree-BP, Law-of-Total-Variance ``batch_mode="adjust"``, exact tier-invariant :math:`V_{\text{obs}} = C + A + I + \Delta`
     - :cite:p:`Lun2016,Stephenson2021,Yazar2022`
   * - :doc:`/user_guide/models/contrasts_telescoping`
     - Adaptive frontier :math:`\mathcal{F}` with ``P::other`` residual pooling (100% tissue mass conservation), strictly univariate zero-leakage activity GLS, Louis observed-information EM wild-cluster bootstrap, bottom-up cascading telescoping
     - :cite:p:`Kitagawa1955,Oaxaca1973,DerSimonian1986,Webb2023`
   * - :doc:`/user_guide/models/audit_and_bridges`
     - 16k-row chunked 4-mode ``annotation_audit()`` (ESCHR top-2 margin, D-tier chain-rule entropy, active-edge bleed bounds, within-leaf margin gradient, advisory :math:`\mathcal{F}_{\text{qc}}`) and unified external DE/DA/Milo/miloDE/LEMUR ``bridge()``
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

:::{tab-item} Braidlet

The primary model container returned by {func}`~braidlet.fit`, {meth}`~braidlet.Braidlet.from_h5ad`,
{meth}`~braidlet.Braidlet.from_scores`, or {meth}`~braidlet.Braidlet.load`. Holds only immutable
leaf sufficient statistics and ontology metadata (never pins `AnnData` or HDF5 handles in RAM)
and exposes `.variance()`, `.contrast()`, `.telescoping()`, `.celltypes()`, `.donors()`,
`.annotation_audit()`, `.bridge()`, `.summary()`, and `.save()`.
:::

:::{tab-item} DonorProgrammes

Stage-1 upstream varimax-rotated donor gene programmes discovered strictly prior to hierarchical
decomposition (preventing $GL(R)$ rotational non-identifiability and contrast leakage). Persisted
via `.save("programmes.npz")` and applied out-of-sample with `.score(...)`.
:::
::::

::::{tab-set}

:::{tab-item} TreeContrastResult

Returned by {meth}`~braidlet.Braidlet.contrast`. Contains `donor_split` (Shapley & Kitagawa–Oaxaca
3-way splits with Louis EM wild-cluster p-values), `celltypes` (node-level CLR abundance and
univariate WLS/GLS activity shifts across frontier $\mathcal{F}$ and ancestors), `telescoping`
(bottom-up parent-to-child turnover vs intrinsic shifts), `frontier_nodes`, `rolled_up_map`, and
`diagnostics`.
:::

:::{tab-item} AnnotationAuditResult

Returned by {meth}`~braidlet.Braidlet.annotation_audit`. Provides `nodes` (exposure and batch
confidence/margin drift), `edges` (active-edge directed bleed and analytical worst-case leakage
bounds), `tiers` ($D$-tier chain-rule entropy), `margin_gradients` (threshold-free within-leaf
slope against activity), and `recommended_frontier` ($\mathcal{F}_{\text{qc}}$). Never modifies
hard-tree estimators.
:::
::::

```{toctree}
:hidden: true
:maxdepth: 2

models/tree_bhdm
models/contrasts_telescoping
models/audit_and_bridges
background/pipeline_overview
background/statistical_theory
background/interpreting_results
background/benchmarks_and_validation
background/multi_atlas_synthesis
```
