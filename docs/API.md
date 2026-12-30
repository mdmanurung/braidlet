# API and CLI Reference (`braidlet 0.9.0`)

## Core Top-Level API (`import braidlet as bl`)
Top-level `bl.__all__` exposes **15 symbols**:
- **Workflows**: `bl.analyse(...) -> Analysis`, `bl.coexpression(...) -> Coexpression`, `bl.estimate(...) -> Analysis`, `bl.contrast(...) -> Contrast`, `bl.bridge(res, de=..., da=..., milo_da=..., milode=..., lemur=...) -> Analysis`, `bl.simulate(...) -> AnnData`
- **Built-in DE / DA**: `bl.pseudobulk_de(...) -> pd.DataFrame`, `bl.differential_abundance(...) -> pd.DataFrame`
- **Result objects**: `Analysis` (`.summary()`, `.bridge_with(...)`, `.write(dir)`, `.plot(dir, coexpression=...)`), `Coexpression` (`.summary()`, `.write(dir)`, `.plot()`), `Contrast`, `DonorProgrammes` (`.save()`/`.load()`), `InterpretationBridge`
- **Namespaces**: `bl.pl` (`5` core headless plots, lazy `matplotlib`) and `bl.tl` (low-level stats, discovery, sensitivity & adapters).

## High-Level Signatures
- `bl.analyse(adata, donor_key, *, identity_key, sample_key=None, stratum_key=None, batch_key=None, subject_key=None, layer=None, use_raw=False, normalized=False, covariate_keys=None, gene_symbol_col=None, scores_obsm=None, gene_sets=None, n_programmes="auto", n_genes=3000, species="auto", size_factors="scran", screen_in_folds=True, centre_within_donor=False, rare_identity_strategy="drop_donors", min_donor_frac=0.8, contrast=None, contrast_groups=None, coarse_identities=None, baselines=False, min_cells=2, min_donors=5, reference=None, identity_levels=None, support_thresholds=(2, 5, 10, 20), n_permutations=199, store=False, key_added="braidlet", seed=0)` -> `Analysis`
- `bl.coexpression(adata, features=None, donor_key="", identity_key="", *, sample_key=None, stratum_key=None, batch_key=None, batch_mode="block", layer=None, use_raw=False, normalized=False, adjust_depth=True, gene_symbol_col=None, scores_obsm=None, pairs=None, contrast_groups=None, min_cells=2, min_donors=5, eb_shrink=False, max_features=250, n_permutations=199, max_perm_pairs=250, strong_r=0.45, diff_r=0.35, seed=0)` -> `Coexpression`
- `bl.estimate(scores, donors, identities, *, strata=None, batches=None, subjects=None, names=None, min_cells=2, min_donors=5, eb_shrink=False, reference=None, identity_levels=None, support_thresholds=(2, 5, 10, 20), n_permutations=199, seed=0)` -> `Analysis`
- `bl.contrast(scores, donors, identities, groups, *, subjects=None, covariates=None, names=None, min_cells=2, identity_levels=None, reference=None, contrast_groups=None, exposure_type="auto", coarse=None, resolution_tolerance=0.10, precision_weights=True, n_permutations=999, seed=0)` -> `Contrast`
- `bl.bridge(analysis, *, de=None, da=None, milo_da=None, milode=None, lemur=None, cell_identities=None, auto_adapt=True, attach=True, top_k=30, fdr_cutoff=0.05)` -> `Analysis`
- `bl.pseudobulk_de(adata, donor_key, identity_key, group_key=None, *, sample_key=None, stratum_key=None, covariates=None, covariate_keys=None, gene_symbol_col=None, contrast_groups=None, layer=None, use_raw=False, reference=None, min_cells=2, min_donors=5, min_counts=10, min_donors_expressed=3, moderate=True)` -> `pd.DataFrame`
- `bl.differential_abundance(adata, donor_key, identity_key, group_key=None, *, sample_key=None, stratum_key=None, covariates=None, covariate_keys=None, contrast_groups=None, reference=None, pseudocount=0.5)` -> `pd.DataFrame`

## Plotting (`bl.pl`, requires `pip install 'braidlet[plot]'`)
5 concise core headless figures (`pdf` + `png` + `source_data/*.csv`):
- `bl.pl.decomposition(res)` — variance share bars + $\Delta$ jackknife forest plot
- `bl.pl.pairing(res)` — donor composition-vs-activity scatter + per-identity coupling lollipop
- `bl.pl.contrast(res.contrast)` — Shapley/Kitagawa–Oaxaca bars + CLR-vs-shift scatter
- `bl.pl.coexpression(co)` — 3-panel bilinear GRN edge attribution, regime scatter, split heatmap
- `bl.pl.bridge(res, de=..., da=..., milo_bridge=...)` — 2×2 synthesis linking variance, contrast, DE/DA, and Milo/LEMUR
- `bl.pl.all(res, out_dir, formats=("pdf", "png"), *, de=None, da=None, bridge=None, milo_bridge=None, coexpression=None)`

## Low-Level Tools (`bl.tl`)
- **Variance & co-expression**: `bl.tl.decompose`, `bl.tl.decompose_coexpression`, `bl.tl.fraction_covariance`, `bl.tl.component_shares`, `bl.tl.jackknife`, `bl.tl.pairing_permutation_test`, `bl.tl.batch_stratified_decomposition`
- **Discovery & gene sets**: `bl.tl.donor_moments`, `bl.tl.library_size_factors`, `bl.tl.gene_screen`, `bl.tl.discover_programmes`, `bl.tl.technical_genes`, `bl.tl.read_gmt`, `bl.tl.score_gene_sets`
- **Adapters**: `bl.tl.adapt_de`, `bl.tl.adapt_da`, `bl.tl.adapt_milo_da`, `bl.tl.adapt_milode`, `bl.tl.adapt_lemur`, `bl.tl.bridge_interpretation`, `bl.tl.bridge_milo`

## CLI
- `braidlet demo [--scenario <name>] --out <dir> [--batch-key COL] [--species auto|human|mouse|none] [--size-factors scran|library] [--rare-identity-strategy drop_donors|collapse_other|drop_identities|shrink] [--no-screen-in-folds] [--n-permutations N] [--baselines] [--plots] [--threads N]`
- `braidlet analyse <h5ad> --donor COL --identity-key COL --out <dir> [--sample-key COL] [--layer NAME] [--use-raw] [--normalized] [--stratum COL] [--identity-levels ...] [--batch-key COL] [--subject-key COL] [--centre-within-donor] [--gene-symbol-col COL] [--covariates ...] [--contrast-groups REF ALT] [--coarse-identities FILE] [--scores-obsm KEY | --gene-sets GMT] [--backed] [--size-factors scran|library] [--rare-identity-strategy drop_donors|collapse_other|drop_identities|shrink] [--min-donor-frac F] [--no-screen-in-folds] [--n-permutations N] [--no-contrast] [--species auto|human|mouse|none] [--baselines] [--plots] [--save-h5ad] [--key-added PREFIX] [--threads N]`
- `braidlet coexpression <h5ad> --donor COL --identity-key COL --out <dir> [--features ... | --pairs-csv FILE | --gene-sets GMT | --scores-obsm KEY] [--sample-key COL] [--stratum COL] [--batch-key COL] [--batch-mode block|pool] [--layer NAME] [--use-raw] [--normalized] [--contrast-groups REF ALT] [--eb-shrink] [--n-permutations N] [--plots] [--threads N]`
