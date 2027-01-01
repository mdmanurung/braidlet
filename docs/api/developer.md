# Developer (`bl.tl`)

Import low-level streaming, preprocessing, and adapter utilities via:

```python
import braidlet as bl
```

```{eval-rst}
.. currentmodule:: braidlet
```

## Streaming, ontologies & annotation audits

Low-level utilities for chunked extraction of detached sufficient statistics from `AnnData`
(including `backed="r"` HDF5 files) or precomputed score arrays, multi-tier cell-type
hierarchy validation, and annotation quality-control audits.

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

## Stage-1 program discovery & normalization

Utilities for pooled `scran` and library-size normalization, donor-level moments, gene
screening, out-of-fold donor gene-program discovery, technical gene filtering, and GMT
gene-set scoring.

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

Schema adapters mapping differential expression (`PyDESeq2`, `DESeq2`, `dreamlet`, `edgeR`,
`scanpy`, `HDProVI`), differential abundance (`crumblr`, `scCODA`, `propeller`, `HDProVI`),
neighborhood-level (`Milo`, `miloDE`, `LEMUR`), and HDProVI DRVI decoder outputs to
{class}`braidlet.Braidlet` and {meth}`braidlet.Braidlet.bridge`.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   tl.adapt_de
   tl.adapt_da
   tl.adapt_hdprovi_drvi
   tl.adapt_hdprovi_split_tests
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
   tl.DRVIProgramSpec
```
