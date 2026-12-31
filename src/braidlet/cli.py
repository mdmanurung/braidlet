"""Command-line interface: analyse an AnnData file, decompose GRNs, or run a synthetic demo."""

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
)


def _set_thread_env(threads: int) -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = str(threads)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="braidlet",
        description="Donor-level programme discovery, variance/contrast, and GRN decomposition.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("demo", "analyse"):
        cmd = sub.add_parser(name)
        if name == "demo":
            cmd.add_argument("--scenario", choices=_SCENARIOS, default="amplify")
        else:
            cmd.add_argument("h5ad", type=Path)
            cmd.add_argument("--donor", required=True)
            cmd.add_argument("--identity-key", required=True, help="Cell identity labels in obs")
            cmd.add_argument("--layer", help="Count or expression layer (default X)")
            cmd.add_argument("--use-raw", action="store_true", help="Read counts from adata.raw")
            cmd.add_argument(
                "--normalized",
                action="store_true",
                help="Treat matrix as pre-normalised log expression (for --gene-sets)",
            )
            cmd.add_argument("--stratum", help="Donor group in obs (two levels triggers contrast)")
            cmd.add_argument("--identity-levels", nargs="+", help="Expected identity levels")
            cmd.add_argument(
                "--coarse-identities", type=Path, help="JSON mapping identity -> coarse label"
            )
            cmd.add_argument("--covariates", nargs="+", help="Sample-level obs covariates")
            cmd.add_argument(
                "--contrast-groups", nargs=2, metavar=("REF", "ALT"), help="Two strata to contrast"
            )
            cmd.add_argument("--sample-key", help="Sample/visit ID in obs for repeated measures")
            cmd.add_argument("--subject-key", help="Subject ID alias when --donor holds samples")
            cmd.add_argument("--centre-within-donor", action="store_true")
            cmd.add_argument("--gene-symbol-col", help="var column holding gene symbols")
            cmd.add_argument("--scores-obsm", help="Use pre-computed cell scores in adata.obsm")
            cmd.add_argument("--gene-sets", type=Path, help="Score curated GMT gene sets")
            cmd.add_argument("--backed", action="store_true", help="Open h5ad in backed='r' mode")
            cmd.add_argument("--no-contrast", action="store_true")
            cmd.add_argument("--save-h5ad", action="store_true")
            cmd.add_argument(
                "--key-added", default="braidlet", help="Prefix for stored obs/obsm/uns keys"
            )
        cmd.add_argument("--batch-key", help="Donor-level batch column for sensitivity check")
        cmd.add_argument("--species", choices=("auto", "human", "mouse", "none"), default="auto")
        cmd.add_argument("--size-factors", choices=("scran", "library"), default="scran")
        cmd.add_argument(
            "--rare-identity-strategy",
            choices=("drop_donors", "collapse_other", "drop_identities", "shrink"),
            default="drop_donors",
        )
        cmd.add_argument("--min-donor-frac", type=float, default=0.8)
        cmd.add_argument("--n-permutations", type=int, default=199)
        cmd.add_argument("--no-screen-in-folds", action="store_true")
        cmd.add_argument("--baselines", action="store_true")
        cmd.add_argument("--plots", action="store_true")
        cmd.add_argument("--out", required=True, type=Path)
        cmd.add_argument("--programmes", default="auto")
        cmd.add_argument("--genes", type=int, default=3000)
        cmd.add_argument("--min-cells", type=int, default=2)
        cmd.add_argument("--min-donors", type=int, default=5)
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--threads", type=int, default=1)

    co_cmd = sub.add_parser("coexpression", help="Decompose donor-level co-expression / GRNs.")
    co_cmd.add_argument("h5ad", type=Path)
    co_cmd.add_argument("--donor", required=True)
    co_cmd.add_argument("--identity-key", required=True)
    co_cmd.add_argument("--sample-key", help="Sample/visit ID in obs for repeated measures")
    co_cmd.add_argument("--stratum", help="Donor group in obs (two levels triggers differential)")
    co_cmd.add_argument("--batch-key", help="Donor-level batch column")
    co_cmd.add_argument(
        "--batch-mode",
        choices=("block", "pool"),
        default=None,
        help="Batch handling (defaults to 'pool' when --batch-key is given)",
    )
    co_cmd.add_argument("--layer", help="Count or expression layer (default X)")
    co_cmd.add_argument("--use-raw", action="store_true")
    co_cmd.add_argument("--normalized", action="store_true")
    co_cmd.add_argument("--gene-symbol-col")
    co_cmd.add_argument("--scores-obsm")
    co_cmd.add_argument("--features", nargs="+", help="Gene or feature names to decompose")
    co_cmd.add_argument("--gene-sets", type=Path, help="GMT gene-set file for regulon pairs")
    co_cmd.add_argument(
        "--pairs-csv",
        type=Path,
        help="CSV/TSV edge list (source/target or ligand/receptor columns)",
    )
    co_cmd.add_argument("--contrast-groups", nargs=2, metavar=("REF", "ALT"))
    co_cmd.add_argument("--min-cells", type=int, default=2)
    co_cmd.add_argument("--min-donors", type=int, default=5)
    co_cmd.add_argument("--eb-shrink", action="store_true")
    co_cmd.add_argument(
        "--max-features",
        type=int,
        default=250,
        help="Feature count guard (default 250; set 0 to disable)",
    )
    co_cmd.add_argument("--n-permutations", type=int, default=199)
    co_cmd.add_argument("--strong-r", type=float, default=0.45)
    co_cmd.add_argument("--diff-r", type=float, default=0.35)
    co_cmd.add_argument("--backed", action="store_true")
    co_cmd.add_argument("--plots", action="store_true")
    co_cmd.add_argument("--out", required=True, type=Path)
    co_cmd.add_argument("--seed", type=int, default=0)
    co_cmd.add_argument("--threads", type=int, default=1)

    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a new output directory")
    if args.threads < 1:
        parser.error("--threads must be positive")

    # Apply BLAS/OMP thread limits BEFORE importing numpy, scipy, or anndata.
    _set_thread_env(args.threads)

    import anndata as ad

    if args.command == "coexpression":
        import pandas as pd

        from ._coexpression import coexpression
        from .donor import read_gmt

        adata = ad.read_h5ad(args.h5ad, backed="r" if args.backed else None)
        try:
            features = args.features
            if args.gene_sets is not None:
                features = read_gmt(args.gene_sets)
            pairs = None
            if args.pairs_csv is not None:
                sep = "\t" if args.pairs_csv.suffix.lower() in (".tsv", ".txt") else ","
                pairs = pd.read_csv(args.pairs_csv, sep=sep)
            max_feat = None if args.max_features <= 0 else int(args.max_features)
            res = coexpression(
                adata,
                features=features,
                donor_key=args.donor,
                identity_key=args.identity_key,
                sample_key=args.sample_key,
                stratum_key=args.stratum,
                batch_key=args.batch_key,
                batch_mode=args.batch_mode,
                layer=args.layer,
                use_raw=args.use_raw,
                normalized=args.normalized,
                gene_symbol_col=args.gene_symbol_col,
                scores_obsm=args.scores_obsm,
                pairs=pairs,
                contrast_groups=tuple(args.contrast_groups) if args.contrast_groups else None,
                min_cells=args.min_cells,
                min_donors=args.min_donors,
                eb_shrink=args.eb_shrink,
                max_features=max_feat,
                n_permutations=args.n_permutations,
                strong_r=args.strong_r,
                diff_r=args.diff_r,
                seed=args.seed,
            )
            res.write(args.out)
            if args.plots and not res.pairs.empty:
                res.plot(args.out / "coexpression")
        finally:
            if args.backed and getattr(adata, "file", None) is not None:
                adata.file.close()
        summ = res.summary()
        if not summ.empty:
            print(summ.to_string(index=False))
        else:
            print("No estimable co-expression strata.")
        (args.out / "run.json").write_text(
            json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8"
        )
        return

    from .analysis import analyse
    from .simulation import simulate

    if args.programmes != "auto":
        args.programmes = int(args.programmes)

    demo = args.command == "demo"
    a = (
        simulate(args.scenario, seed=args.seed)
        if demo
        else ad.read_h5ad(args.h5ad, backed="r" if args.backed else None)
    )
    if demo:
        options = {"identity_key": "identity"}
        if args.scenario in ("two_group", "longitudinal"):
            options.update(
                stratum_key="stratum",
                batch_key=args.batch_key or "batch",
                covariate_keys=["batch"],
            )
            if args.scenario == "longitudinal":
                options["sample_key"] = "sample"
        elif args.batch_key:
            options["batch_key"] = args.batch_key
    else:
        coarse = (
            json.loads(args.coarse_identities.read_text(encoding="utf-8"))
            if args.coarse_identities is not None
            else None
        )
        options = {
            "layer": args.layer,
            "use_raw": args.use_raw,
            "normalized": args.normalized,
            "sample_key": args.sample_key,
            "stratum_key": args.stratum,
            "identity_key": args.identity_key,
            "identity_levels": args.identity_levels,
            "batch_key": args.batch_key,
            "subject_key": args.subject_key,
            "centre_within_donor": args.centre_within_donor,
            "gene_symbol_col": args.gene_symbol_col,
            "scores_obsm": args.scores_obsm,
            "gene_sets": args.gene_sets,
            "covariate_keys": args.covariates,
            "coarse_identities": coarse,
            "contrast": False if args.no_contrast else None,
            "contrast_groups": tuple(args.contrast_groups) if args.contrast_groups else None,
            "store": args.save_h5ad,
            "key_added": args.key_added,
        }

    try:
        r = analyse(
            a,
            "donor" if demo else args.donor,
            n_programmes=args.programmes,
            n_genes=args.genes,
            species=args.species,
            size_factors=args.size_factors,
            screen_in_folds=not args.no_screen_in_folds,
            rare_identity_strategy=args.rare_identity_strategy,
            min_donor_frac=args.min_donor_frac,
            n_permutations=args.n_permutations,
            baselines=args.baselines,
            min_cells=args.min_cells,
            min_donors=args.min_donors,
            seed=args.seed,
            **options,
        )
        r.write(args.out)
        if args.plots:
            r.plot(args.out / "figures")
        if not demo and args.save_h5ad:
            a.write_h5ad(args.out / "scored.h5ad")
    finally:
        if not demo and args.backed and getattr(a, "file", None) is not None:
            a.file.close()

    print(
        f"{r.diagnostics['status']}: {r.diagnostics['retained']}/{r.diagnostics['donors']} donors"
    )
    for warning in r.diagnostics["warnings"]:
        print("Caution —", warning)
    if not r.components.empty:
        cols = [
            "stratum",
            "programme",
            "observed",
            "composition",
            "activity",
            "interaction",
            "delta",
            "delta_low",
            "delta_high",
            "retained_share",
        ]
        print(r.components[cols].to_string(index=False))
    else:
        print("No estimable stratum. Inspect coverage.csv before changing eligibility.")
    (args.out / "run.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
