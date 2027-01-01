# braidlet

**Cell-level hierarchical mixed-effects modeling for multi-tier cell-type composition, cell-intrinsic gene expression, donor abundance–expression coupling, and covariate-adjusted contrasts in population single-cell RNA-seq.**

`braidlet` (v1.1.1) streams raw single-cell `AnnData` or duck-typed `MuData` objects directly from memory or disk (`backed="r"` HDF5) without upstream pseudobulking. The package exposes **6 lazy-loaded top-level exports** (`fit`, `Braidlet`, `DonorProgrammes`, `simulate`, `pl`, `tl`) and requires only NumPy, SciPy, pandas, and AnnData.

## Capabilities

1. **Multi-tier variance partitioning (`m.variance(tier="all")`)**: Partitions total inter-donor variance into cell-type composition, cell-intrinsic expression, composition–expression interaction, and donor abundance–expression coupling across coarse and fine annotation tiers, conserving total variance across tiers with optional `(1|batch)` random-effects adjustment (`batch_mode="adjust"`).
2. **Covariate-adjusted contrasts retaining all cells (`m.contrast()`)**: Walks multi-tier cell ontologies by per-arm donor support and pools sparse subtypes into an explicit residual lineage category (`P::other`, excluded from leaf Benjamini–Hochberg FDR) without cross-arm signal leakage, pairing univariate weighted or `(1|donor)` mixed-effects regressions with marginal logistic-normal g-computation and donor-clustered wild bootstrap inference.
3. **Hierarchical lineage decomposition (`m.telescoping()`)**: Recurses bottom-up to partition each broad lineage shift into within-subtype expression change versus fine-subtype compositional shift for binary and continuous exposures.
4. **Non-destructive chunked annotation audit (`m.annotation_audit()`)**: Streams soft leaf probabilities (`probs_obsm`), mapping confidences (`conf_obs`), multi-tier marginals (`tier_probs_obsm`), or nearest-neighbor connectivities (`connectivities_obsp`) to flag boundary spillover without altering hard-label estimates.
5. **External-tool bridges & HDProVI DRVI support (`m.bridge()`, `Braidlet.from_hdprovi_drvi()`)**: Adapts outputs from `PyDESeq2`, `DESeq2`, `dreamlet`, `edgeR`, `scanpy`, `HDProVI` (including `consensus_drvi_programs()` and `get_split_effects()`), `crumblr`, `scCODA`, `propeller`, `Milo`, `miloDE`, and `LEMUR`.

## Installation

Requires Python ≥ 3.10. `matplotlib` is an optional `[plot]` extra.

```bash
pip install "git+https://github.com/mdmanurung/braidlet.git"
pip install -e ".[plot]"   # local clone with headless Okabe-Ito plotting suite
```

## Quickstart

### Python
```python
import braidlet as bl

adata = bl.simulate("hierarchical", n_donors=32, cells_per_donor=160, seed=0)
m = bl.fit(
    adata,
    donor_key="donor",
    identity_key=["lineage", "identity"],
    batch_key="batch",
    scores_obsm="true_scores",
    feature_names=("ISG_Global", "Cyto_Mixed"),
)
vdf = m.variance(tier="all", batch_mode="adjust")
con = m.contrast("stratum", ref="control", covariates=("batch",))
tele = m.telescoping()
bl.pl.variance(m, save="figures/variance")
m.save("saved_fit")   # reload offline via bl.Braidlet.load("saved_fit")
```

### CLI
```bash
braidlet demo --scenario hierarchical --plots --out results_demo
braidlet fit counts.h5ad --donor patient_id --identity-key lineage cell_type \
  --gene-sets signatures.gmt --batch-key Site --exposure Status \
  --contrast-groups Healthy Covid --covariates Site sex --plots --out results_covid
```

## Documentation

Usage guides, API reference, and executed tutorials are published at [https://mdmanurung.github.io/braidlet/](https://mdmanurung.github.io/braidlet/).
