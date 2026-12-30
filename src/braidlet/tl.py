"""Low-level statistical, discovery, sensitivity, and adapter tools (`braidlet.tl`)."""

from __future__ import annotations

from ._coexpression import decompose_coexpression
from .adapters import (
    adapt_da_table,
    adapt_de_table,
    adapt_lemur,
    adapt_milo_da,
    adapt_milode,
    bridge_milo,
)
from .baselines import bridge_interpretation
from .donor import (
    Discovery,
    DonorMoments,
    discover_programmes,
    donor_moments,
    gene_screen,
    library_size_factors,
    read_gmt,
    score_gene_sets,
    technical_genes,
)
from .sensitivity import batch_stratified_decomposition
from .stats import component_shares, decompose, fraction_covariance
from .uncertainty import jackknife, pairing_permutation_test

adapt_de = adapt_de_table
adapt_da = adapt_da_table

__all__ = [
    "Discovery",
    "DonorMoments",
    "adapt_da",
    "adapt_da_table",
    "adapt_de",
    "adapt_de_table",
    "adapt_lemur",
    "adapt_milo_da",
    "adapt_milode",
    "batch_stratified_decomposition",
    "bridge_interpretation",
    "bridge_milo",
    "component_shares",
    "decompose",
    "decompose_coexpression",
    "discover_programmes",
    "donor_moments",
    "fraction_covariance",
    "gene_screen",
    "jackknife",
    "library_size_factors",
    "pairing_permutation_test",
    "read_gmt",
    "score_gene_sets",
    "technical_genes",
]
