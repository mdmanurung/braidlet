# Documentation

`braidlet` (v1.1.1) implements a **cell-level hierarchical mixed model** for population
single-cell RNA-seq cohorts. It streams raw `AnnData` or duck-typed `MuData` objects directly
from memory or disk-backed `backed="r"` HDF5 files without prior pseudobulk aggregation. From a
single `Braidlet` object, it computes multi-tier inter-donor variance partitioning,
covariate-adjusted exposure contrasts using a residual lineage category (`P::other`), bottom-up
hierarchical lineage decomposition, chunked annotation quality-control audits, HDProVI DRVI
program analyses, and bridges to external differential expression (DE), differential abundance
(DA), and neighborhood-level (Milo) tools.

`braidlet` exposes **6 lazy-loaded top-level exports** (`fit`, `Braidlet`, `DonorProgrammes`,
`simulate`, `pl`, `tl`) built solely on NumPy, SciPy, pandas, and AnnData:

- **One fit (`bl.fit`, `Braidlet.from_hdprovi_drvi`)**: Streams raw counts, precomputed scores,
  or HDProVI DRVI decoder programs in a single pass into immutable sufficient statistics and
  immediately detaches `adata` or `MuData`.
- **One model (`Braidlet`)**: Provides `.variance(tier="all")`, `.contrast(exposure)`,
  `.telescoping()`, `.celltypes()`, `.donors()`, `.annotation_audit(adata)`, `.bridge(...)`,
  and offline `.save()` / `.load()`.
- **Plotting and low-level tools**: `bl.pl` (6 headless, colorblind-safe Okabe–Ito plots) and
  `bl.tl` (chunked streaming, `CellTypeTree`, `discover_programmes`, HDProVI DRVI adapters, and
  external DE, DA, and Milo adapters).

If you use `braidlet` in your research, please cite the `braidlet` repository and the methods
documented in {doc}`user_guide/index` and {doc}`references`.

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} Installation {octicon}`plug;1em;`
:link: installation
:link-type: doc

Install `braidlet` and optional plotting, development, or documentation extras.
:::

:::{grid-item-card} User guide {octicon}`info;1em;`
:link: user_guide/index
:link-type: doc

Model overview and usage guides for multi-tier variance partitioning, exposure contrasts,
hierarchical lineage decomposition, chunked annotation audits, and external tool bridges.
:::

:::{grid-item-card} API reference {octicon}`book;1em;`
:link: api/index
:link-type: doc

Signatures and docstrings for the 6 top-level exports, `Braidlet` methods, `bl.pl`, `bl.tl`,
and the `braidlet` CLI.
:::

:::{grid-item-card} Tutorials {octicon}`play;1em;`
:link: tutorials/index
:link-type: doc

Executed walkthroughs covering variance partitioning, hierarchical lineage decomposition,
longitudinal contrasts, annotation audits, offline `.save()`/`.load()`, and external bridges.
:::

:::{grid-item-card} FAQ {octicon}`question;1em;`
:link: faq
:link-type: doc

Practical answers on streaming large `.h5ad` files, irregular cell ontologies, `P::other`,
`batch_mode="adjust"`, non-destructive annotation audits, and HDProVI DRVI / `MuData` inputs.
:::

:::{grid-item-card} GitHub {octicon}`mark-github;1em;`
:link: https://github.com/mdmanurung/braidlet

Report bugs, browse source code, or contribute on GitHub.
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
