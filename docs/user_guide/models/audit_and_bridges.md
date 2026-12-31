# Chunked 4-Mode Annotation Audit & Ecosystem Bridges

`braidlet` enforces a strict **separation principle**: hard-tree composition and activity
estimators are never perturbed by soft classifier weights or confidence censoring (both of which
introduce systematic bias when annotation uncertainty shifts with disease or batch). Instead,
`m.annotation_audit(adata, ...)` quantifies uncertainty non-destructively, and `m.bridge(...)`
connects `braidlet` outputs to external DE, DA, and neighbourhood tools.

:::{figure} figures/audit_and_bridges_model.png
:align: center
:alt: Chunked 4-mode annotation audit and external DE/DA/Milo/LEMUR bridges
:class: img-fluid

Four-mode chunked streaming annotation audit (`< 29 MiB` RSS delta at 1.25M cells, left) and
unified external-tool adapters in `m.bridge()` (right).
:::

## Four-mode chunked `annotation_audit()`

Streams cells in `16,384`-row chunks (verified at `4.9 s` and `28.2 MiB` RSS delta on `1.25M`
cells) across four input modes:

1. **Leaf probabilities (`probs_obsm`)**: DataFrame columns aligned by label name; computes
   ESCHR top-2 margin $u_i = 1 - (q_{i,(1)} - q_{i,(2)})$, $D$-tier chain-rule entropy
   $H(L\mid i) = H(P\mid i) + H(L\mid P, i)$, active-edge directed bleed $\Delta M_{s,jk}$, and
   worst-case static/differential leakage bounds $M_{jk}|\hat\mu_k - \hat\mu_j|$.
2. **Per-tier scalar confidences (`conf_obs`)**: e.g. Azimuth multi-level mapping scores.
3. **Per-tier probability marginals (`tier_probs_obsm`)**: e.g. `schist` multi-level posteriors,
   with automatic cross-tier marginal coherence checks ($L_1$ warning above `0.05`).
4. **Graph-only (`connectivities_obsp`)**: Strips self-loops ($W_{ii} = 0$) and streams 1-step
   sparse SpMM $\tilde Q = D_W^{-1} W Z_{\text{hard}}$ (`calibrated_probs=False`).

When `cell_scores` are supplied, computes the threshold-free within-leaf margin-activity slope
$\hat\beta_{sc,r} = \operatorname{Cov}_{i \in (s,c)}(y_{ir}, u_i) / \operatorname{Var}_{i \in (s,c)}(u_i)$
to separate boundary bleed from uniform intrinsic activation, emits an advisory unconfounded
frontier `recommended_frontier` ($\mathcal{F}_{\text{qc}}$), and attaches non-destructive
`telescoping_qc_status` (`clean` / `caution_bleed` / `artifact_risk`) when passed to
`m.telescoping(audit=True)`.

## Unified ecosystem bridge (`m.bridge`)

`m.bridge(de=..., da=..., milo=..., milode=..., lemur=...)` auto-adapts standard schemas from:

- **DE**: `PyDESeq2` (`dict[cell_type, DataFrame]`, `MultiIndex`, or DataFrame), `DESeq2`,
  `dreamlet`, `edgeR`, and `scanpy.get.rank_genes_groups_df`.
- **DA**: `crumblr` (including unnamed string index), `scCODA` (`Inclusion probability`), and
  `propeller`.
- **Neighbourhood tools**: `Milo` (`nhood_adata.obs` / `mdata["milo"].obs`), `miloDE`, and
  `LEMUR` (`find_de_neighborhoods`).

Visualize concordance directly with `bl.pl.bridge(br)`.
