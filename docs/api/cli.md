# Command-Line Interface (CLI)

Installing `braidlet` exposes the `braidlet` console script with two lazy-loaded subcommands
(`fit` and `demo`). `braidlet --help` starts immediately without importing `numpy`, `anndata`,
or `matplotlib`.

## `braidlet demo`

Run a built-in synthetic single-cell cohort (including the 2-tier `hierarchical` scenario) with
optional headless PDF/PNG plots:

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

Stream an `.h5ad` file directly in `backed="r"` mode, fit the unified v1.0 Tree-BHDM model,
save immutable offline sufficient statistics (`manifest.json` + CSV/NPZ tables), and optionally
run variance partitioning, exposure contrasts, telescoping, and headless figures:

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
     - Biological donor/subject ID column in ``adata.obs``.
   * - ``--identity-key COL [COL ...]`` (required)
     - One or more coarse-to-fine cell-type columns in ``adata.obs``.
   * - ``--identity-tree FILE``
     - Optional JSON mapping ``{child: parent}`` for single-column ontologies.
   * - ``--sample-key COL``
     - Capture/visit sample ID for longitudinal ``(1|donor)`` repeated-measures fits.
   * - ``--batch-key COL`` / ``--batch-mode adjust|unadjusted``
     - Batch/pool column and Law-of-Total-Variance REML/fixed batch adjustment (default ``adjust``).
   * - ``--by COL``
     - Categorical stratum column for independent within-stratum variance partitioning.
   * - ``--exposure COL`` / ``--ref VAL`` / ``--contrast-groups REF ALT``
     - Binary or continuous exposure for zero-leakage contrasts and bottom-up telescoping.
   * - ``--covariates COL [...]``
     - Nuisance covariate columns adjusted in both TLN composition and univariate WLS/GLS activity.
   * - ``--gene-sets GMT`` / ``--scores-obsm KEY`` / ``--scores-obs COL [...]`` / ``--genes G [...]`` / ``--programmes auto|K``
     - Feature source (curated GMT gene sets, pre-computed scores, individual genes, or Stage-1 OOF discovery).
   * - ``--on-collision error|disambiguate``
     - Strict tree validation (default ``error``) or ``parent::child`` qualification for DAG labels.
   * - ``--size-factors scran|library`` / ``--layer`` / ``--use-raw`` / ``--normalized``
     - Matrix source and per-cell normalisation mode.
   * - ``--n-permutations P`` / ``--plots`` / ``--seed S`` / ``--threads N``
     - Permutation count, headless Okabe-Ito plots, RNG seed, and BLAS/OMP thread cap (default ``1``).
```
