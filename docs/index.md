# Documentation

`braidlet` v1.0 implements a **cell-level hierarchical mixed model** for single-cell RNA-seq
cohorts. It streams raw `AnnData` objects directly (in memory or from disk-backed `backed="r"`
HDF5 files) without prior pseudobulk aggregation. From a single `Braidlet` object, it computes
multi-tier donor variance partitioning, leakage-free exposure contrasts using a residual lineage
category (`P::other`), exact bottom-up hierarchical lineage decomposition, chunked annotation
quality-control audits, and bridges to external differential expression (DE), differential
abundance (DA), and neighborhood-level (Milo) tools.

`braidlet` exposes **6 top-level symbols** (`fit`, `Braidlet`, `DonorProgrammes`, `simulate`,
`pl`, `tl`) built solely on NumPy, SciPy, pandas, and AnnData:

- **One fit (`bl.fit`)**: Streams raw counts (or pre-computed scores) in a single pass into
  immutable sufficient statistics and immediately detaches `adata`.
- **One model (`Braidlet`)**: Provides `.variance(tier="all")`, `.contrast(exposure)`,
  `.telescoping()`, `.celltypes()`, `.donors()`, `.annotation_audit(adata)`, `.bridge(...)`,
  and offline `.save()` / `.load()`.
- **Plotting and low-level tools**: `bl.pl` (6 headless, colorblind-safe Okabe–Ito plots) and
  `bl.tl` (chunked streaming, `CellTypeTree`, upstream `discover_programmes`, and external DE,
  DA, and Milo adapters).

If you use `braidlet` in your research, please cite the `braidlet` repository and the
statistical foundations documented in {doc}`user_guide/index` and {doc}`references`.

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} Installation {octicon}`plug;1em;`
:link: installation
:link-type: doc

Install `braidlet` v1.0 and optional plotting or documentation dependencies.
:::

:::{grid-item-card} User guide {octicon}`info;1em;`
:link: user_guide/index
:link-type: doc

Mathematical specifications and graphical-model schematics for the cell-level hierarchical
mixed model, adaptive-frontier contrasts, hierarchical lineage decomposition, and chunked
annotation audits.
:::

:::{grid-item-card} API reference {octicon}`book;1em;`
:link: api/index
:link-type: doc

Complete signatures and docstrings for the 6 top-level exports, `Braidlet` methods,
`bl.pl`, `bl.tl`, and the `braidlet fit` CLI.
:::

:::{grid-item-card} Tutorials {octicon}`play;1em;`
:link: tutorials/index
:link-type: doc

Executed walkthroughs covering multi-tier variance partitioning, hierarchical lineage
decomposition, longitudinal contrasts, chunked annotation audits, offline `.save()`/`.load()`,
and external tool bridges.
:::

:::{grid-item-card} FAQ {octicon}`question;1em;`
:link: faq
:link-type: doc

Answers on irregular multi-tier cell ontologies, `batch_mode="adjust"`, the residual lineage
category (`P::other`), raw UMI counts, and scaling to `1.25M` cells in `2.72 GiB` RAM during
curated gene-set streaming (`19.8×` less than v0.9.0).
:::

:::{grid-item-card} GitHub {octicon}`mark-github;1em;`
:link: https://github.com/mdmanurung/braidlet

Report bugs, inspect benchmarks, or contribute on GitHub.
:::
::::

```{toctree}
:hidden: true
:maxdepth: 3
:titlesonly: true

installation
tutorials/index
faq
user_guide/index
api/index
developer/index
changelog
references
Issues <https://github.com/mdmanurung/braidlet/issues>
GitHub <https://github.com/mdmanurung/braidlet>
```
