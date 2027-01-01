# Pipeline Overview

`braidlet` v1.0 fits a unified **cell-level hierarchical mixed model** directly to raw
single-cell cohorts without upstream pseudobulking, carrying one compact statistical
representation from single-pass data ingestion through variance partitioning, exposure
contrasts, hierarchical lineage decomposition, and quality-control audits.

## End-to-end stages

1. **Single-pass streaming and detachment (`bl.fit`)**: Reads an in-memory or `backed="r"`
   `AnnData` object in one chunked pass using Chan's online merge algorithm, stores immutable
   leaf-level sufficient statistics `(counts, sums, sse, sum_inv_lib)`, and immediately
   releases `adata` from memory (requiring `2.72 GiB` peak resident memory for
   curated-programme streaming on the `1.25M`-cell OneK1K cohort, versus `54.1 GiB` in v0.9.0).
   Inputs may be curated `gene_sets` (dictionary or `.gmt`), Stage-1 out-of-fold
   `DonorProgrammes`, precomputed `scores_obsm` or `scores_obs`, or individual `genes`.
2. **Multi-tier ontology (`CellTypeTree`) and exogenous cell-level variance**: Constructs 1–5+
   annotation tiers from `identity_key=[L1, L2, ...]` or `identity_tree={child: parent}`,
   handling trailing missing annotations (as in the HLCA and Perez atlases), self-parent
   mappings, redundant same-label unary nodes, and directed acyclic graph label collisions.
   Exact parallel-axis aggregation populates all internal ancestor nodes in `< 1 ms`. Modeling
   cell-level sampling variance exogenously as
   $v_{sc,r} = (\hat a_{cr}\overline{\ell^{-1}}_{sc} + \hat b_{cr}) / n_{sc}$ retains
   single-cell donor–subtype observations ($n_{sc}=1$) without introducing cell-level
   mean–variance confounding.
3. **Hierarchical composition and cell-intrinsic expression models**: Node-wise tree-structured
   logistic-normal composition fits on an orthonormal Helmert isometric log-ratio basis
   (`O(m d^3)` block-Woodbury Laplace expectation-maximization) and three-level Gaussian
   expression mixed model fits spanning global, branch, and leaf effects (`O(L)` scalar or
   `O(M m^3)` matrix Woodbury expectation-maximization) share an exchangeable group correlation
   structure $R_g(\rho)$ for longitudinal `(1|donor)` and restricted maximum likelihood
   `(1|batch)` random effects.
4. **Tier-invariant variance partitioning (`m.variance`)**: Evaluates the exact full
   $L \times L$ Bayesian posterior expectation of $V_{\text{obs}} = C + A + I + \Delta$,
   conserving total observed donor variance $V_{\text{obs}}$ identically across all ontology
   tiers (`< 1e-12`) with exact four-term cross-tier transfers
   ($\Delta C + \Delta A + \Delta I + \Delta\Delta = 0$). Under `batch_mode="adjust"`,
   posterior random-effects batch adjustment removes between-batch variance while preserving
   conditional posterior covariance via the Law of Total Variance.
5. **Zero-leakage contrasts and hierarchical lineage decomposition (`m.contrast`,
   `m.telescoping`)**: Traverses the ontology top-down by unique biological donor support to
   select an adaptive frontier $\mathcal{F}$ with an explicit residual lineage category
   (`P::other`), maintaining 100% cell retention (`excluded_fraction_mass == 0.0`).
   Cell-intrinsic expression shifts are estimated with strictly univariate weighted or
   generalized least squares using nuisance-covariate (`Z`) weights, paired with Louis
   observed-information expectation-maximization wild-cluster bootstrap p-values, and then
   decomposed bottom-up into within-subtype cell-intrinsic expression changes and fine-subtype
   compositional shifts.
6. **Non-destructive audits, ecosystem bridges, and plotting**: Streams the four-mode
   `m.annotation_audit()` (`0.2 MiB` resident-memory increase across 1.25M cells), aligns
   external `PyDESeq2`, `dreamlet`, `crumblr`, `scCODA`, `Milo`, `miloDE`, and `LEMUR` results
   via `m.bridge()`, saves and reloads fitted objects offline via `m.save()` and
   `Braidlet.load()`, and generates figures headlessly via `bl.pl`.

## Persisted output directory (`m.save("fit_dir")`)

```{eval-rst}
.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - File
     - Contents
   * - ``manifest.json``, ``braidlet_meta.json``, ``tree.json``
     - Immutable schema version, donor, sample, and cell-type metadata, and the serialized ``CellTypeTree``.
   * - ``sufficient_stats.npz``, ``sample_obs.csv``
     - Compact leaf-level sufficient statistics and string-typed sample metadata (preserving leading-zero identifiers and sample-consistent ``NaN`` values).
   * - ``variance.csv``
     - Multi-tier ``V_obs = C + A + I + Delta`` estimates, jackknife confidence intervals, permutation p-values (``delta_perm_p``), four-term cross-tier transfers, unadjusted donor variance (``v_obs_unadjusted``), and global-axis and intraclass correlation metadata.
   * - ``contrast_split.csv``, ``contrast_celltypes.csv``, ``contrast_telescoping.csv``
     - Zero-leakage donor-level contrast decompositions (with Louis wild-cluster bootstrap p-values and false discovery rates), node-level centered log-ratio abundance and cell-intrinsic expression shifts (including ``P::other``), and bottom-up hierarchical lineage decomposition tables.
   * - ``genes.csv``, ``programme_checks.csv``, ``run.json``
     - Gene-set definitions and loadings, Stage-1 programme reproducibility and technical quality-control metrics, and command-line invocation metadata.
```
