"""Command-line interface for braidlet v1.0: ``braidlet fit`` and ``braidlet demo``."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

_SCENARIOS = (
    "composition_only",
    "activity_only",
    "amplify",
    "buffer",
    "rare",
    "continuous",
    "confounded",
    "aliased",
    "two_group",
    "longitudinal",
    "hierarchical",
)


def _set_thread_env(threads: int) -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = str(threads)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="braidlet",
        description=(
            "Cell-level tree-structured bilinear hierarchical mixed model for single-cell cohorts."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fit_cmd = sub.add_parser("fit", help="Fit braidlet v1.0 on an .h5ad file (backed='r' ready).")
    fit_cmd.add_argument("h5ad", type=Path)
    fit_cmd.add_argument("--donor", required=True, help="Donor/subject column in adata.obs")
    fit_cmd.add_argument(
        "--identity-key",
        required=True,
        nargs="+",
        help="One or more coarse->fine identity columns in adata.obs",
    )
    fit_cmd.add_argument("--identity-tree", type=Path, help="JSON mapping child -> parent")
    fit_cmd.add_argument("--sample-key", help="Sample/visit column for repeated measures")
    fit_cmd.add_argument("--batch-key", help="Donor-level batch/pool column")
    fit_cmd.add_argument("--batch-mode", choices=("adjust", "unadjusted"), default="adjust")
    fit_cmd.add_argument("--by", help="Categorical stratum column for within-stratum variance")
    fit_cmd.add_argument("--exposure", help="Exposure column for zero-leakage contrast")
    fit_cmd.add_argument("--ref", help="Reference group label for binary contrast")
    fit_cmd.add_argument("--contrast-groups", nargs=2, metavar=("REF", "ALT"))
    fit_cmd.add_argument("--covariates", nargs="+", help="Covariate columns for contrast")
    fit_cmd.add_argument("--gene-sets", type=Path, help="GMT file of curated gene sets")
    fit_cmd.add_argument("--scores-obsm", help="Pre-computed cell score key in adata.obsm")
    fit_cmd.add_argument("--scores-obs", nargs="+", help="Pre-computed cell score column(s) in obs")
    fit_cmd.add_argument("--genes", nargs="+", help="Individual gene names to decompose")
    fit_cmd.add_argument("--programmes", default=None, help="'auto' or integer rank for Stage-1")
    fit_cmd.add_argument("--layer", help="Count or expression layer (default X)")
    fit_cmd.add_argument("--use-raw", action="store_true")
    fit_cmd.add_argument("--normalized", action="store_true")
    fit_cmd.add_argument("--gene-symbol-col")
    fit_cmd.add_argument("--size-factors", choices=("scran", "library"), default="scran")
    fit_cmd.add_argument("--on-collision", choices=("error", "disambiguate"), default="error")
    fit_cmd.add_argument("--n-permutations", type=int, default=199)
    fit_cmd.add_argument("--plots", action="store_true")
    fit_cmd.add_argument("--out", required=True, type=Path)
    fit_cmd.add_argument("--seed", type=int, default=0)
    fit_cmd.add_argument("--threads", type=int, default=1)

    demo_cmd = sub.add_parser("demo", help="Run a synthetic single-cell demo.")
    demo_cmd.add_argument("--scenario", choices=_SCENARIOS, default="amplify")
    demo_cmd.add_argument("--n-donors", type=int, default=32)
    demo_cmd.add_argument("--n-permutations", type=int, default=99)
    demo_cmd.add_argument("--plots", action="store_true")
    demo_cmd.add_argument("--out", required=True, type=Path)
    demo_cmd.add_argument("--seed", type=int, default=0)
    demo_cmd.add_argument("--threads", type=int, default=1)

    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a new output directory")
    if args.threads < 1:
        parser.error("--threads must be positive")

    # Enforce BLAS/OMP thread limits BEFORE importing numpy/scipy/anndata.
    _set_thread_env(args.threads)

    from .api import fit
    from .simulation import simulate

    if args.command == "demo":
        adata = simulate(args.scenario, n_donors=args.n_donors, seed=args.seed)
        id_cols = ["lineage", "identity"] if "lineage" in adata.obs.columns else "identity"
        s_key = "sample" if "sample" in adata.obs.columns else None
        model = fit(
            adata,
            "donor",
            id_cols,
            sample_key=s_key,
            batch_key="batch",
            scores_obsm="true_scores",
            feature_names=("P1", "P2"),
            seed=args.seed,
        )
        vdf = model.variance(n_permutations=args.n_permutations, seed=args.seed)
        con = None
        if args.scenario in ("two_group", "longitudinal", "hierarchical"):
            con = model.contrast(
                "stratum", covariates=("batch",), n_permutations=args.n_permutations, seed=args.seed
            )
    else:
        id_key = args.identity_key[0] if len(args.identity_key) == 1 else list(args.identity_key)
        id_tree = (
            json.loads(args.identity_tree.read_text(encoding="utf-8"))
            if args.identity_tree is not None
            else None
        )
        prog_arg = args.programmes
        if prog_arg is not None and prog_arg != "auto":
            prog_arg = int(prog_arg)
        model = fit(
            args.h5ad,
            args.donor,
            id_key,
            identity_tree=id_tree,
            sample_key=args.sample_key,
            batch_key=args.batch_key,
            gene_sets=args.gene_sets,
            programmes=prog_arg,
            scores_obsm=args.scores_obsm,
            scores_obs=args.scores_obs,
            genes=args.genes,
            layer=args.layer,
            use_raw=args.use_raw,
            normalized=args.normalized,
            gene_symbol_col=args.gene_symbol_col,
            size_factors=args.size_factors,
            on_collision=args.on_collision,
            seed=args.seed,
        )
        vdf = model.variance(
            by=args.by,
            batch_mode=args.batch_mode,
            n_permutations=args.n_permutations,
            seed=args.seed,
        )
        con = None
        if args.exposure is not None:
            con = model.contrast(
                args.exposure,
                ref=args.ref,
                contrast_groups=tuple(args.contrast_groups) if args.contrast_groups else None,
                covariates=args.covariates,
                n_permutations=args.n_permutations,
                seed=args.seed,
            )

    model.save(args.out)
    if args.plots:
        from . import pl

        fig_dir = args.out / "figures"
        pl.variance(model, save=fig_dir / "variance")
        pl.pairing(model, save=fig_dir / "pairing")
        if con is not None:
            pl.contrast(model, save=fig_dir / "contrast")
            pl.celltypes(model, save=fig_dir / "celltypes")
            if not con.telescoping.empty:
                pl.telescoping(model, save=fig_dir / "telescoping")

    (args.out / "run.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8"
    )
    print(repr(model))
    if not vdf.empty:
        print(model.summary().to_string(index=False))


if __name__ == "__main__":
    main()
