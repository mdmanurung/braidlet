# Documentation

`braidlet` v1.0 is a cell-level **Tree-Structured Bilinear Hierarchical Mixed Model (Tree-BHDM)**
for single-cell RNA-seq cohorts. It streams raw `AnnData` (in-RAM or `backed="r"` HDF5) directly
without upstream pseudobulking, then produces unified multi-tier variance partitioning,
zero-leakage contrasts with `P::other` residual pooling, exact bottom-up branch telescoping,
chunked annotation QC audits, and ecosystem DE/DA/Milo bridges from one `Braidlet` object.

`braidlet` exposes exactly **6 top-level symbols** (`fit`, `Braidlet`, `DonorProgrammes`,
`simulate`, `pl`, `tl`) built purely on NumPy, SciPy, pandas, and AnnData:

- **One fit (`bl.fit`)**: Streams raw counts (or pre-computed scores) once into immutable
  sufficient statistics and detaches `adata`.
- **One model (`Braidlet`)**: `.variance(tier="all")`, `.contrast(exposure)`,
  `.telescoping()`, `.celltypes()`, `.donors()`, `.annotation_audit(adata)`, `.bridge(...)`,
  and offline `.save()` / `.load()`.
- **Plotting & low-level tools**: `bl.pl` (6 headless Okabe-Ito plots) and `bl.tl`
  (streaming, `CellTypeTree`, Stage-1 `discover_programmes`, and external DE/DA/Milo adapters).

If you find `braidlet` useful in your research, please cite the `braidlet` repository and the
statistical foundations documented in {doc}`user_guide/index` and {doc}`references`.

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} Installation {octicon}`plug;1em;`
:link: installation
:link-type: doc

Install `braidlet` v1.0 and optional plotting or documentation extras.
:::

:::{grid-item-card} User guide {octicon}`info;1em;`
:link: user_guide/index
:link-type: doc

Mathematical specifications and annotated graphical-model schematics for Tree-BHDM,
adaptive frontier contrasts, telescoping, and chunked annotation audits.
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

Live-executed walkthroughs covering hierarchical multi-tier variance, telescoping,
longitudinal contrasts, chunked annotation audits, offline `.save()`/`.load()`, and bridges.
:::

:::{grid-item-card} FAQ {octicon}`question;1em;`
:link: faq
:link-type: doc

Answers on messy multi-tier ontologies, `batch_mode="adjust"`, `P::other`, raw UMI counts,
and scaling to `1.25M` cells in `2.72 GiB` curated-stream RAM (`19.8×` less than v0.9.0).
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
