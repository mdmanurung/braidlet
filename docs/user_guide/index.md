# User guide

`braidlet` fits a cell-level hierarchical mixed model to raw single-cell cohorts for
multi-tier donor variance partitioning, exposure contrasts, hierarchical lineage
decomposition, annotation quality control, and external-tool integration.

:::{figure} /_static/tasks.png
:align: center
:alt: Unified braidlet cell-level hierarchical mixed model workflow overview
:class: img-fluid

Overview of the `braidlet` workflow: single-pass streaming into immutable leaf-level
sufficient statistics, joint modeling of cell-type composition and cell-intrinsic gene
expression across ontology tiers, and one `Braidlet` object exposing variance partitioning,
exposure contrasts, hierarchical lineage decomposition, annotation audits, and external
bridges.
:::

## Core workflows

```{eval-rst}
.. list-table::
   :widths: 26 56 18
   :header-rows: 1

   * - Guide
     - Usage scope
     - References
   * - :doc:`/user_guide/models/tree_bhdm`
     - Configure ``bl.fit()``, multi-tier ``CellTypeTree`` ontologies, longitudinal ``sample_key`` designs, and multi-tier ``m.variance(tier="all", batch_mode="adjust")`` partitioning (:math:`V_{\text{obs}} = C + A + I + \Delta`).
     - :cite:p:`Lun2016,Stephenson2021,Yazar2022`
   * - :doc:`/user_guide/models/contrasts_telescoping`
     - Run binary or continuous ``m.contrast()`` tests with residual lineage pooling (``P::other``) and bottom-up ``m.telescoping()`` lineage decomposition.
     - :cite:p:`Kitagawa1955,Oaxaca1973,DerSimonian1986,Webb2023`
   * - :doc:`/user_guide/models/audit_and_bridges`
     - Run four-mode chunked ``m.annotation_audit()``, ingest HDProVI DRVI programs via ``from_hdprovi_drvi()``, and align external DE, DA, Milo, miloDE, and LEMUR tables in ``m.bridge()``.
     - :cite:p:`Love2014,Hoffman2021,Dann2022,AhlmannEltze2025`
```

## Interpreting outputs

- {doc}`/user_guide/background/interpreting_results`

## Glossary

::::{tab-set}

:::{tab-item} Braidlet

Primary model container returned by {func}`~braidlet.fit`, {meth}`~braidlet.Braidlet.from_h5ad`,
{meth}`~braidlet.Braidlet.from_hdprovi_drvi`, {meth}`~braidlet.Braidlet.from_scores`, or
{meth}`~braidlet.Braidlet.load`. It stores immutable leaf-level sufficient statistics and
ontology metadata without retaining `AnnData`, `MuData`, or open HDF5 handles in memory, and
exposes `.variance()`, `.contrast()`, `.telescoping()`, `.celltypes()`, `.donors()`,
`.annotation_audit()`, `.bridge()`, `.summary()`, and `.save()`.
:::

:::{tab-item} DonorProgrammes

Varimax-rotated donor gene programs learned upstream of hierarchical modeling via
{func}`~braidlet.tl.discover_programmes` or `bl.fit(..., programmes=...)`. Programs can be
saved using `.save("programmes.npz")` and projected onto external cohorts using `.score(...)`.
:::

:::{tab-item} DRVIProgramSpec

Normalized bundle returned by {func}`~braidlet.tl.adapt_hdprovi_drvi` for multi-seed
`consensus_drvi_programs()` or single-seed `get_split_effects()` outputs. It holds selected
program names, gene loadings, quality-control checks (`programme_checks`), diagnostics, and
either count-space projection weights (`score_source="raw_counts"`) or opt-in cell scores
(`"usage"` or `"z"`).
:::
::::

::::{tab-set}

:::{tab-item} TreeContrastResult

Result container returned by {meth}`~braidlet.Braidlet.contrast`. It holds `donor_split`
(donor-level composition and cell-intrinsic expression contrasts with wild-cluster bootstrap
*P* values), `celltypes` (node-level abundance and expression shifts across the adaptive
frontier and its ancestors), `telescoping` (parent-to-child lineage decomposition),
`frontier_nodes`, `rolled_up_map`, and `diagnostics`.
:::

:::{tab-item} AnnotationAuditResult

Result container returned by {meth}`~braidlet.Braidlet.annotation_audit`. It provides `nodes`
(exposure- and batch-associated confidence shifts), `edges` (directed cross-label spillover
and leakage bounds), `tiers` (per-tier entropy), `margin_gradients` (within-leaf expression
slopes against assignment uncertainty), and `recommended_frontier`. Audits are strictly
diagnostic and never alter primary model estimates.
:::
::::

```{toctree}
:hidden: true
:maxdepth: 2

models/tree_bhdm
models/contrasts_telescoping
models/audit_and_bridges
background/interpreting_results
```
