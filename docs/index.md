# Documentation

`braidlet` is a Python package for donor-level gene programme discovery, noise-corrected
composition / activity / pairing variance decomposition, Kitagawa–Oaxaca and Shapley exposure
contrasts, and composition-deconfounded donor co-variation in single-cell RNA-seq cohorts.
`braidlet` has two components:

-   High-level user workflows (`bl.analyse`, `bl.contrast`, `bl.coexpression`, `bl.bridge`) for
    end-to-end donor-level analysis of in-memory or `backed="r"` AnnData cohorts.
-   Low-level statistical, normalisation, sensitivity, and external-tool adapter primitives
    (`bl.tl` and `bl.pl`) built purely on NumPy, SciPy, pandas, and AnnData.

If you find `braidlet` useful in your research, please cite the `braidlet` repository and the
underlying statistical formulations documented in the {doc}`user_guide/index` and
{doc}`references`.

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} Installation {octicon}`plug;1em;`
:link: installation
:link-type: doc

New to _braidlet_? Check out the installation guide and optional plotting or docs extras.
:::

:::{grid-item-card} User guide {octicon}`info;1em;`
:link: user_guide/index
:link-type: doc

The user guide provides distilled mathematical descriptions of each estimator in braidlet
and connects the math directly to code and output columns.
:::

:::{grid-item-card} API reference {octicon}`book;1em;`
:link: api/index
:link-type: doc

The API reference contains complete signatures and docstrings for the user workflows,
low-level tools (`bl.tl`), plotting suite (`bl.pl`), and CLI.
:::

:::{grid-item-card} Tutorials {octicon}`play;1em;`
:link: tutorials/index
:link-type: doc

Step-by-step walkthroughs covering two-group, continuous, longitudinal, sparse-subtype EB,
co-variation, and multi-atlas PBMC workflows.
:::

:::{grid-item-card} FAQ {octicon}`question;1em;`
:link: faq
:link-type: doc

Quick answers on `batch_key` vs `covariate_keys`, raw counts, `rare_identity_strategy`,
`batch_mode="pool"`, and scaling to >1M cells.
:::

:::{grid-item-card} GitHub {octicon}`mark-github;1em;`
:link: https://github.com/mdmanurung/braidlet

Find a bug or want to request a feature? Visit our GitHub repository and issue tracker.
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
