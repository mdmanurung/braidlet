# User guide

`braidlet` v1.0 unifies single-cell donor variance partitioning, multi-tier exposure contrasts,
hierarchical lineage decomposition, and annotation quality control within one identifiable
**cell-level hierarchical mixed model**.

:::{figure} /_static/tasks.png
:align: center
:alt: Unified braidlet v1.0 cell-level hierarchical mixed model architecture overview
:class: img-fluid

Architecture of `braidlet` v1.0: single-pass streaming with immediate input detachment (Level 1),
a tree-structured logistic-normal model for cell-type composition and a three-level (global,
branch, and leaf) Gaussian mixed model for cell-intrinsic expression (Level 2), and one
`Braidlet` object exposing multi-tier variance partitioning, exposure contrasts, hierarchical
lineage decomposition, annotation audits, and external tool bridges.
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
     - Single-pass streaming with immediate file detachment, exogenous sampling variance free of cell-level mean–variance confounding, node-wise tree-structured logistic-normal composition, three-level (global, branch, and leaf) Gaussian expression mixed model, law-of-total-variance batch adjustment (``batch_mode="adjust"``), and exact tier-invariant total variance :math:`V_{\text{obs}} = C + A + I + \Delta`
     - :cite:p:`Lun2016,Stephenson2021,Yazar2022`
   * - :doc:`/user_guide/models/contrasts_telescoping`
     - Adaptive resolution frontier :math:`\mathcal{F}` with residual lineage category (``P::other``) pooling (100% cell retention), strictly univariate leakage-free generalized least squares for cell-intrinsic expression, Louis observed-information EM wild-cluster bootstrap, and exact bottom-up hierarchical lineage decomposition
     - :cite:p:`Kitagawa1955,Oaxaca1973,DerSimonian1986,Webb2023`
   * - :doc:`/user_guide/models/audit_and_bridges`
     - 16k-row chunked 4-mode ``annotation_audit()`` (ESCHR top-2 confidence margin, :math:`D`-tier chain-rule entropy, active-edge cross-label spillover bounds, within-leaf margin gradient, and advisory frontier :math:`\mathcal{F}_{\text{qc}}`) and unified external differential expression, differential abundance, Milo, miloDE, and LEMUR ``bridge()`` adapters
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

Primary model container returned by {func}`~braidlet.fit`, {meth}`~braidlet.Braidlet.from_h5ad`,
{meth}`~braidlet.Braidlet.from_hdprovi_drvi`, {meth}`~braidlet.Braidlet.from_scores`, or
{meth}`~braidlet.Braidlet.load`. It stores only immutable leaf-level sufficient statistics and
ontology metadata—never retaining `AnnData`, `MuData`, or open HDF5 handles in memory—and
exposes `.variance()`, `.contrast()`, `.telescoping()`, `.celltypes()`, `.donors()`,
`.annotation_audit()`, `.bridge()`, `.summary()`, and `.save()`.
:::

:::{tab-item} DonorProgrammes

Upstream varimax-rotated donor gene programs learned prior to hierarchical modeling, preventing
$GL(R)$ rotational non-identifiability and contrast leakage. Saved via `.save("programmes.npz")`
and projected onto external cohorts with `.score(...)`.
:::
::::

::::{tab-set}

:::{tab-item} TreeContrastResult

Result container returned by {meth}`~braidlet.Braidlet.contrast`. It holds `donor_split`
(Shapley and Kitagawa–Oaxaca 3-way decompositions with Louis EM wild-cluster *P* values),
`celltypes` (node-level centered log-ratio abundance shifts and univariate weighted or
generalized least-squares cell-intrinsic expression shifts across frontier $\mathcal{F}$ and its
ancestors), `telescoping` (bottom-up hierarchical lineage decomposition separating fine-subtype
compositional shifts from within-subtype expression shifts), `frontier_nodes`, `rolled_up_map`,
and `diagnostics`.
:::

:::{tab-item} AnnotationAuditResult

Result container returned by {meth}`~braidlet.Braidlet.annotation_audit`. It provides `nodes`
(exposure- and batch-associated shifts in annotation confidence and margin), `edges` (directed
cross-label spillover across active lineage boundaries and analytical worst-case leakage bounds),
`tiers` ($D$-tier chain-rule entropy), `margin_gradients` (threshold-free within-leaf slopes
against cell-intrinsic expression), and `recommended_frontier` ($\mathcal{F}_{\text{qc}}$). It
is strictly diagnostic and never alters primary fixed-hierarchy estimates.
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
