# User

Import `braidlet` as:

```python
import braidlet as bl
```

```{eval-rst}
.. currentmodule:: braidlet
```

## Workflows

High-level entry points operating directly on `AnnData` objects or cell-level score matrices.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   analyse
   coexpression
   estimate
   contrast
   bridge
```

## Baselines

Built-in covariate-adjusted pseudobulk differential expression and CLR differential abundance
baselines (supporting both independent donors and paired ``(1|donor)`` longitudinal designs).

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   pseudobulk_de
   differential_abundance
```

## Result containers

Tidy table and model containers returned by `braidlet` workflows.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :template: autosummary/class.rst
   :nosignatures:

   Analysis
   Coexpression
   Contrast
   DonorProgrammes
   InterpretationBridge
```

## Plotting (`bl.pl`)

Headless matplotlib figures (requires `pip install 'braidlet[plot]'`). Individual helpers
(`decomposition`, `pairing`, `contrast`, `coexpression`, `bridge`) return `(fig, source_data)`
tuples for customization, while {func}`~braidlet.pl.all` (and `res.plot(...)`) exports
publication-grade PDF/PNG figures alongside `source_data/*.csv`.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   pl.decomposition
   pl.pairing
   pl.contrast
   pl.coexpression
   pl.bridge
   pl.all
```

## Simulation

Built-in synthetic `AnnData` cohort generator covering ten ground-truth regimes
(`composition_only`, `activity_only`, `amplify`, `buffer`, `rare`, `continuous`, `confounded`,
`aliased`, `two_group`, and `longitudinal`).

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   simulate
```
