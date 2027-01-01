# User

Import `braidlet` as:

```python
import braidlet as bl
```

```{eval-rst}
.. currentmodule:: braidlet
```

## Core entry points

`braidlet` v1.0 exposes 6 top-level symbols: {func}`~braidlet.fit`, {class}`~braidlet.Braidlet`,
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

Fitted cell-level hierarchical mixed models are stored in {class}`~braidlet.Braidlet`
(constructed via {func}`~braidlet.fit`, {meth}`~braidlet.Braidlet.from_h5ad`,
{meth}`~braidlet.Braidlet.from_hdprovi_drvi`, {meth}`~braidlet.Braidlet.from_scores`, or
{meth}`~braidlet.Braidlet.load`; see {doc}`/tutorials/quick_start/data_loading` for HDProVI
DRVI and `MuData` ingestion), and cross-fitted donor gene programs are stored in
{class}`~braidlet.DonorProgrammes`.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :template: autosummary/class.rst
   :nosignatures:

   Braidlet
   DonorProgrammes
```

## Plotting (`bl.pl`)

Six headless `matplotlib` plotting functions (available via `pip install 'braidlet[plot]'`)
operate directly on a {class}`~braidlet.Braidlet` object (or {class}`~braidlet.tl.BridgeResult`)
to visualize variance partitioning, hierarchical lineage decomposition, donor-level
abundance–expression coupling, exposure contrasts, cell-type estimates, and concordance with
external methods. Each function returns a `matplotlib` `Figure` and optionally writes `.pdf`,
`.png`, and source-data `.csv` files when `save=...` is supplied.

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
