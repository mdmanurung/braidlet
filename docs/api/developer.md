# Developer (`bl.tl`)

Import low-level streaming, preprocessing, and adapter utilities via:

```python
import braidlet as bl
```

```{eval-rst}
.. currentmodule:: braidlet
```

## Streaming, ontologies & annotation audits

Single-pass extract-and-detach streaming (supporting read-only backed HDF5 files with
`backed="r"`), strict multi-tier cell-type ontology trees, and four-mode annotation
quality-control (QC) audits processed in `16k`-row chunks (`0.2 MiB` resident set size [RSS]
delta at `1.25M` cells).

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

Decoupled upstream cross-fitted donor gene-program discovery, pooled `scran` and library-size
normalization factors, donor-level gene screening, species-aware technical gene filters, and
Gene Matrix Transposed (GMT) gene-set scoring.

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

Schema adapters connecting external differential expression (`PyDESeq2` dictionaries and
`MultiIndex` tables, `DESeq2`, `dreamlet`, `edgeR`, `scanpy`, `HDProVI`), differential
abundance (`crumblr` with unnamed indices, `scCODA`, `propeller`, `HDProVI`),
neighborhood-level (`Milo`, `miloDE`, `LEMUR`), and HDProVI DRVI split-additive RNA decoder
outputs to {class}`braidlet.Braidlet` and {meth}`braidlet.Braidlet.bridge`.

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
