# Developer (`bl.tl`)

Import low-level primitives via:

```python
import braidlet as bl
```

```{eval-rst}
.. currentmodule:: braidlet
```

## Streaming, ontologies & annotation audits

Single-pass extract-and-detach streaming (`backed="r"` HDF5 ready), strict multi-tier ontology
trees, and 16k-row chunked 4-mode annotation QC audits (`< 29 MiB` RSS delta at 1.25M cells).

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   tl.stream_from_anndata
   tl.stream_from_scores
   tl.annotation_audit
   tl.annotate_telescoping_qc
```

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :template: autosummary/class.rst
   :nosignatures:

   tl.CellTypeTree
   tl.SufficientStats
   tl.AnnotationAuditResult
```

## Stage-1 programme discovery & normalisation

Decoupled upstream cross-fitted donor programme discovery, pooled `scran` / library size
factors, donor-signal gene screening, species-aware technical gene filters, and GMT scoring.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   tl.donor_moments
   tl.library_size_factors
   tl.gene_screen
   tl.discover_programmes
   tl.technical_genes
   tl.read_gmt
   tl.score_gene_sets
```

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :template: autosummary/class.rst
   :nosignatures:

   tl.DonorMoments
   tl.Discovery
```

## External tool adapters

Schema normalisers connecting external DE (`PyDESeq2` dicts/MultiIndex, `DESeq2`, `dreamlet`,
`edgeR`, `scanpy`), DA (`crumblr` unnamed index, `scCODA`, `propeller`), and neighbourhood
(`Milo`, `miloDE`, `LEMUR`) outputs to {meth}`braidlet.Braidlet.bridge`.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   tl.adapt_de
   tl.adapt_da
   tl.adapt_milo_da
   tl.adapt_milode
   tl.adapt_lemur
```

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :template: autosummary/class.rst
   :nosignatures:

   tl.BridgeResult
```
