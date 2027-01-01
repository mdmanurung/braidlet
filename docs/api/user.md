# User

Import `braidlet` as:

```python
import braidlet as bl
```

```{eval-rst}
.. currentmodule:: braidlet
```

## Core entry points

`braidlet` exposes six top-level symbols: {func}`~braidlet.fit`, {class}`~braidlet.Braidlet`,
{class}`~braidlet.DonorProgrammes`, {func}`~braidlet.simulate`, `braidlet.pl`, and
`braidlet.tl`.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   fit
   simulate
```

## Model containers

{class}`~braidlet.Braidlet` stores detached sufficient statistics and fitted hierarchical models
(created via {func}`~braidlet.fit`, {meth}`~braidlet.Braidlet.from_h5ad`,
{meth}`~braidlet.Braidlet.from_hdprovi_drvi`, {meth}`~braidlet.Braidlet.from_scores`, or
{meth}`~braidlet.Braidlet.load`; see {doc}`/tutorials/quick_start/data_loading` for HDProVI
DRVI and `MuData` ingestion). {class}`~braidlet.DonorProgrammes` stores out-of-fold donor gene
programs discovered from expression counts.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :template: autosummary/class.rst
   :nosignatures:

   Braidlet
   DonorProgrammes
```

## Plotting (`bl.pl`)

Six headless `matplotlib` plotting functions (installed via `pip install 'braidlet[plot]'`)
visualize variance partitioning, hierarchical lineage decomposition, donor-level
abundance–expression coupling, exposure contrasts, cell-type estimates, and concordance with
external tools. Each returns a `matplotlib` `Figure` and optionally exports `.pdf`, `.png`,
and source-data `.csv` files when `save=...` is provided.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   pl.variance
   pl.telescoping
   pl.pairing
   pl.contrast
   pl.celltypes
   pl.bridge
```
