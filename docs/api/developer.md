# Developer (`bl.tl`)

Import the low-level toolbox via:

```python
import braidlet as bl
```

```{eval-rst}
.. currentmodule:: braidlet
```

## Variance decomposition & uncertainty

Exact finite-sample noise-corrected estimators, jackknife standard errors, batch-blocked
permutation tests, and batch-stratified sensitivity checks.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   tl.decompose
   tl.decompose_coexpression
   tl.fraction_covariance
   tl.component_shares
   tl.jackknife
   tl.pairing_permutation_test
   tl.batch_stratified_decomposition
```

## Programme discovery & normalisation

Streaming donor sufficient-statistic aggregation, pooled `scran` / library size factors,
donor-signal gene screening, varimax programme discovery, species-aware technical gene
filters, and GMT gene-set scoring.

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

Schema normalisers and bridging utilities connecting external DE (`PyDESeq2`, `DESeq2`,
`dreamlet`, `edgeR`, `scanpy`), DA (`crumblr`, `scCODA`, `propeller`), and neighbourhood
(`Milo`, `miloDE`, `LEMUR`) outputs to `braidlet` regimes.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   tl.adapt_de
   tl.adapt_da
   tl.adapt_milo_da
   tl.adapt_milode
   tl.adapt_lemur
   tl.bridge_interpretation
   tl.bridge_milo
```
