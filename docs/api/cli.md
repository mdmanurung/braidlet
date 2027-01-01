# Command-Line Interface (CLI)

Installing `braidlet` provides the `braidlet` command-line executable with two lazy-loaded
subcommands (`fit` and `demo`). Running `braidlet --help` starts immediately without importing
`numpy`, `anndata`, or `matplotlib`.

## `braidlet demo`

Simulate and analyze a built-in synthetic single-cell cohort (including the two-tier
`hierarchical` scenario) and optionally export headless PDF and PNG figures:

```bash
braidlet demo \
  --scenario hierarchical \
  --n-donors 24 \
  --plots \
  --out results_demo
```

Available `--scenario` choices: `composition_only`, `activity_only`, `amplify`, `buffer`,
`rare`, `continuous`, `confounded`, `aliased`, `two_group`, `longitudinal`, `hierarchical`.

## `braidlet fit`

Stream an `.h5ad` file directly in read-only backed mode (`backed="r"`), fit the unified v1.0
cell-level hierarchical mixed model, save immutable offline sufficient statistics
(`manifest.json` and CSV/NPZ tables), and optionally run variance partitioning, exposure
contrasts, hierarchical lineage decomposition, and headless figure generation:

```bash
braidlet fit counts.h5ad \
  --donor patient_id \
  --identity-key pbmc_lineage author_cell_type \
  --gene-sets signatures.gmt \
  --batch-key Site \
  --exposure Status \
  --contrast-groups Healthy Covid \
  --covariates Site sex \
  --plots \
  --out results_covid
```

```{eval-rst}
.. list-table::
   :widths: 32 68
   :header-rows: 1

   * - Option
     - Description
   * - ``--donor COL`` (required)
     - Donor or subject identifier column in ``adata.obs``.
   * - ``--identity-key COL [COL ...]`` (required)
     - One or more cell-type annotation columns in ``adata.obs``, ordered from coarse to fine.
   * - ``--identity-tree FILE``
     - Optional JSON file mapping ``{child: parent}`` relationships for single-column cell-type ontologies.
   * - ``--sample-key COL``
     - Sample or visit identifier column for longitudinal repeated-measures models with a ``(1|donor)`` random intercept.
   * - ``--batch-key COL`` / ``--batch-mode adjust|unadjusted``
     - Technical batch or pool column and restricted maximum likelihood (REML) random-effects or fixed-effects batch adjustment under the law of total variance (default ``adjust``).
   * - ``--by COL``
     - Categorical stratification column for independent within-stratum variance partitioning.
   * - ``--exposure COL`` / ``--ref VAL`` / ``--contrast-groups REF ALT``
     - Binary or continuous exposure specification for zero-leakage contrasts and bottom-up hierarchical lineage decomposition.
   * - ``--covariates COL [...]``
     - Nuisance covariate columns adjusted in both the tree-structured logistic-normal composition model and the univariate weighted or generalized least-squares cell-intrinsic expression model.
   * - ``--gene-sets GMT`` / ``--scores-obsm KEY`` / ``--scores-obs COL [...]`` / ``--genes G [...]`` / ``--programmes auto|K``
     - Feature source: curated Gene Matrix Transposed (GMT) gene sets, precomputed cell scores, individual genes, or Stage-1 out-of-fold donor gene-program discovery.
   * - ``--on-collision error|disambiguate``
     - Strict tree validation (default ``error``) or automatic ``parent::child`` qualification for shared labels in directed acyclic graph (DAG) ontologies.
   * - ``--size-factors scran|library`` / ``--layer`` / ``--use-raw`` / ``--normalized``
     - Expression matrix source and per-cell normalization mode.
   * - ``--n-permutations P`` / ``--plots`` / ``--seed S`` / ``--threads N``
     - Permutation count, headless Okabe–Ito figures, random-number generator seed, and BLAS/OpenMP thread limit (default ``1``).
```
