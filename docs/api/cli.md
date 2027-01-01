# Command-Line Interface (CLI)

Installing `braidlet` provides the `braidlet` executable with two lazy-loaded subcommands
(`fit` and `demo`). Running `braidlet --help` exits immediately without importing `numpy`,
`anndata`, or `matplotlib`.

## `braidlet demo`

Simulate and analyze a built-in synthetic single-cell cohort and optionally export headless
PDF and PNG figures:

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

Stream an `.h5ad` file in read-only backed mode (`backed="r"`), fit the hierarchical mixed
model, save detached sufficient statistics and tables to `--out`, and optionally run exposure
contrasts and headless figure export:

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
     - Optional JSON file mapping ``{child: parent}`` relationships for single-column ontologies.
   * - ``--sample-key COL``
     - Sample or visit identifier column for repeated-measures designs with a donor random intercept.
   * - ``--batch-key COL`` / ``--batch-mode adjust|unadjusted``
     - Technical batch or pool column and batch adjustment mode (default ``adjust``).
   * - ``--by COL``
     - Categorical stratification column for independent within-stratum variance partitioning.
   * - ``--exposure COL`` / ``--ref VAL`` / ``--contrast-groups REF ALT``
     - Binary or continuous exposure specification for contrast and hierarchical lineage analysis.
   * - ``--covariates COL [...]``
     - Covariate columns adjusted in composition and cell-intrinsic expression contrast models.
   * - ``--gene-sets GMT`` / ``--scores-obsm KEY`` / ``--scores-obs COL [...]`` / ``--genes G [...]`` / ``--programmes auto|K``
     - Feature source: GMT gene sets, precomputed cell scores, individual genes, or donor gene-program discovery.
   * - ``--on-collision error|disambiguate``
     - Reject shared labels across parents (default ``error``) or qualify them as ``parent::child``.
   * - ``--size-factors scran|library`` / ``--layer`` / ``--use-raw`` / ``--normalized`` / ``--gene-symbol-col``
     - Expression matrix source, optional gene symbol column in ``adata.var``, and normalization mode.
   * - ``--n-permutations P`` / ``--plots`` / ``--seed S`` / ``--threads N``
     - Permutation count, optional headless figures, random seed, and BLAS/OpenMP thread limit (default ``1``).
   * - ``--out DIR`` (required)
     - New output directory for saved model files, summary tables, ``run.json``, and optional ``figures/``.
```
