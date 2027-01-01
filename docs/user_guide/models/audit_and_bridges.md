# Chunked Four-Mode Annotation Audit and Ecosystem Bridges

`braidlet` enforces a strict **separation principle**: cell-type composition and cell-intrinsic
expression estimates derived from discrete cell-type assignments are never altered by soft
classifier probabilities or confidence-score filtering, both of which introduce systematic bias
when annotation uncertainty shifts across disease states or batches. Instead,
`m.annotation_audit(adata, ...)` quantifies annotation uncertainty non-destructively, while
`m.bridge(...)` aligns `braidlet` outputs with external differential expression, differential
abundance, and neighborhood analysis tools.

:::{figure} figures/audit_and_bridges_model.png
:align: center
:alt: Four-mode chunked annotation audit and external differential expression, differential abundance, Milo, and LEMUR adapters
:class: img-fluid

Four-mode chunked streaming annotation audit (`0.2 MiB` resident-memory increase across 1.25M
cells, left) and unified external-tool adapters in `m.bridge()` (right).
:::

## Four-mode chunked `annotation_audit()`

`m.annotation_audit()` streams cells in `16,384`-row chunks (running in `11.5 s` and
increasing resident memory by `0.2 MiB` on `1.25M` cells) and supports four uncertainty input
modes:

1. **Leaf assignment probabilities (`probs_obsm`)**: Aligns DataFrame columns by cell-type
   label and computes the top-two assignment-uncertainty margin (as in ESCHR),
   $u_i = 1 - (q_{i,(1)} - q_{i,(2)})$, the $D$-tier chain-rule entropy
   $H(L\mid i) = H(P\mid i) + H(L\mid P, i)$, directed boundary spillover across active sibling
   pairs ($\Delta M_{s,jk}$), and worst-case static and differential expression leakage bounds
   ($M_{jk}|\hat\mu_k - \hat\mu_j|$).
2. **Per-tier scalar confidence scores (`conf_obs`)**: Accepts cell-level mapping scores per
   ontology tier, such as Azimuth multi-level confidence scores.
3. **Per-tier probability marginals (`tier_probs_obsm`)**: Accepts multi-level posterior
   probabilities, such as `schist` outputs, and automatically evaluates cross-tier marginal
   coherence (issuing a warning when the $L_1$ discrepancy exceeds `0.05`).
4. **Nearest-neighbor graph only (`connectivities_obsp`)**: Removes self-loops ($W_{ii} = 0$)
   and streams one-step sparse matrix multiplication, $\tilde Q = D_W^{-1} W Z_{\text{hard}}$,
   to estimate local boundary mixing without calibrated probabilities
   (`calibrated_probs=False`).

When `cell_scores` are supplied, `m.annotation_audit()` estimates the threshold-free
within-subtype slope of cell-intrinsic expression against assignment uncertainty,
$\hat\beta_{sc,r} = \operatorname{Cov}_{i \in (s,c)}(y_{ir}, u_i) / \operatorname{Var}_{i \in (s,c)}(u_i)$,
to distinguish boundary spillover from uniform cell-intrinsic expression changes. It also
proposes an advisory unconfounded frontier, `recommended_frontier` ($\mathcal{F}_{\text{qc}}$),
and attaches non-destructive `telescoping_qc_status` flags (`clean`, `caution_bleed`, or
`artifact_risk`) when passed to `m.telescoping(audit=True)`.

## Unified ecosystem bridge (`m.bridge`)

`m.bridge(de=..., da=..., milo=..., milode=..., lemur=...)` automatically ingests standard
result tables from widely used single-cell analysis packages:

- **Differential expression**: `PyDESeq2` (`dict[cell_type, DataFrame]`, `MultiIndex`, or
  DataFrame), `DESeq2`, `dreamlet`, `edgeR`, `scanpy.get.rank_genes_groups_df`, and
  `HDProVI.differential_expression` (`eb_lfc`, `eb_fdr`, `eb_pvalue`, auto-unwrapping
  `{"rna": DataFrame, "protein": DataFrame}` dicts).
- **Differential abundance**: `crumblr` (including tables with an unnamed string index),
  `scCODA` (`Inclusion probability`), `propeller`, and `HDProVI.differential_abundance_test`
  (`log2fc`, `pvalue`, `padj`).
- **Neighborhood analyses**: `Milo` (`nhood_adata.obs` or `mdata["milo"].obs`), `miloDE`, and
  `LEMUR` (`find_de_neighborhoods`).
- **HDProVI DRVI decoder programs**: {meth}`~braidlet.Braidlet.from_hdprovi_drvi` (or
  {func}`~braidlet.fit` with `drvi=...`) and {func}`~braidlet.tl.adapt_hdprovi_drvi` ingest
  multi-seed `consensus_drvi_programs()` and single-seed `get_split_effects()` outputs with zero
  `hdprovi`/`torch`/`mudata` dependencies, defaulting to count-space projection onto raw UMI
  counts (`score_source="raw_counts"`) for shrinkage-free formal donor-level inference and
  supporting opt-in neural posterior knockout usages (`score_source="usage"`, with an explicit
  caveat warning). Use {func}`~braidlet.tl.adapt_hdprovi_split_tests` to align
  `HDProVI.test_split_effects()` tables alongside `braidlet` contrasts.

Cross-method concordance can be plotted directly with {func}`~braidlet.pl.bridge`.
