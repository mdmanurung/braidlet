# Command-Line Interface (CLI)

Installing `braidlet` exposes the `braidlet` console script with three subcommands (`demo`,
`analyse`, and `coexpression`). The CLI uses lazy imports so `braidlet --help` runs instantly
without loading `numpy`, `anndata`, or `matplotlib`.

## `braidlet demo`

Run a built-in synthetic scenario with optional baselines and headless plots:

```bash
braidlet demo \
  --scenario two_group \
  --out results_demo \
  --baselines \
  --plots
```

Available `--scenario` choices: `composition_only`, `activity_only`, `amplify` (default),
`buffer`, `rare`, `continuous`, `confounded`, `aliased`, `two_group`, `longitudinal`.

## `braidlet analyse`

Run end-to-end donor-level programme discovery (or curated `--gene-sets` / `--scores-obsm`),
variance decomposition, contrasts, baselines, and figures on an `.h5ad` file:

```bash
braidlet analyse counts.h5ad \
  --donor donor_id \
  --identity-key cell_type \
  --stratum condition \
  --batch-key batch \
  --covariates batch sex age \
  --rare-identity-strategy shrink \
  --species auto \
  --baselines \
  --plots \
  --out results_run
```

```{eval-rst}
.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Option
     - Description
   * - ``--donor COL`` (required)
     - Biological donor ID column in ``adata.obs``.
   * - ``--identity-key COL`` (required)
     - Disjoint cell-type or lineage label column in ``adata.obs``.
   * - ``--sample-key COL`` / ``--subject-key COL``
     - Capture/visit sample ID for repeated-measures ``(1|donor)`` longitudinal models.
   * - ``--stratum COL`` / ``--contrast-groups REF ALT``
     - Donor-constant stratum column (2 levels triggers contrast automatically).
   * - ``--batch-key COL`` / ``--covariates ...``
     - Batch column (permutation blocking + batch sensitivity) and linear nuisance covariates.
   * - ``--layer NAME`` / ``--use-raw`` / ``--normalized``
     - Matrix source selection (``--normalized`` supported with ``--gene-sets`` or ``--scores-obsm``).
   * - ``--backed``
     - Open ``.h5ad`` in streaming ``backed="r"`` HDF5 mode for >200k-cell atlases.
   * - ``--size-factors scran|library``
     - Cell normalisation (default ``scran`` pooled deconvolution).
   * - ``--rare-identity-strategy``
     - ``drop_donors`` (default), ``collapse_other``, ``drop_identities``, or ``shrink`` (within-stratum EB).
   * - ``--coarse-identities FILE``
     - JSON mapping ``{fine: coarse}`` for annotation-granularity sensitivity checks.
   * - ``--gene-sets GMT`` / ``--scores-obsm KEY``
     - Bypass discovery and score curated GMT gene sets or pre-computed ``obsm`` scores.
   * - ``--n-programmes K`` / ``--n-genes G``
     - Programme rank (default auto-selected) and screened gene count (default ``3000``).
   * - ``--min-cells N`` / ``--min-donors D`` / ``--min-donor-frac F``
     - Cell, donor, and rare-identity support thresholds (defaults ``2``, ``10``, ``0.8``).
   * - ``--n-permutations P`` / ``--seed S`` / ``--no-crossfit``
     - Permutation count (default ``999``), RNG seed, and optional in-sample discovery override.
   * - ``--baselines`` / ``--plots`` / ``--save-h5ad``
     - Compute built-in DE/DA bridge, render 5 core PDF/PNG figures, and save ``scored.h5ad``.
   * - ``--threads N``
     - Set ``OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS`` (default ``1``).
```

## `braidlet coexpression`

Decompose donor-level gene pairs, GMT regulons, or CollecTRI/LIANA edge lists directly from an
`.h5ad` file:

```bash
braidlet coexpression counts.h5ad \
  --donor donor_id \
  --identity-key cell_type \
  --stratum condition \
  --batch-key batch \
  --batch-mode pool \
  --pairs-csv collectri_edges.csv \
  --eb-shrink \
  --plots \
  --out results_grn
```

Key options: `--features ...`, `--pairs-csv FILE`, `--gene-sets GMT`, `--scores-obsm KEY`,
`--max-features N` (default `250`; `0` disables the cap), `--batch-mode block|pool` (defaults to
`pool` whenever `--batch-key` is supplied), `--contrast-groups REF ALT`, `--eb-shrink`,
`--no-adjust-depth`, `--min-cells`, `--min-donors`, `--n-permutations`, `--seed`, `--plots`,
`--threads`.
