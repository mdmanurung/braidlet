# User

Import `braidlet` as:

```python
import braidlet as bl
```

```{eval-rst}
.. currentmodule:: braidlet
```

## Core entry points

`braidlet` v1.0 exposes 6 top-level exports: {func}`~braidlet.fit`, {class}`~braidlet.Braidlet`,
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

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :template: autosummary/class.rst
   :nosignatures:

   Braidlet
   DonorProgrammes
```

## Plotting (`bl.pl`)

Six headless matplotlib helpers (requires `pip install 'braidlet[plot]'`) operating directly on
a {class}`~braidlet.Braidlet` object (or {class}`~braidlet.tl.BridgeResult`). Every helper
returns a matplotlib `Figure` and optionally writes `.pdf`, `.png`, and source-data `.csv` via
`save=...`.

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
