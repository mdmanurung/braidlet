"""Low-level streaming, ontology, programme discovery, and adapter tools (``braidlet.tl``)."""

from __future__ import annotations

from ._audit import AnnotationAuditResult, annotate_telescoping_qc, annotation_audit
from ._bridge import (
    BridgeResult,
    adapt_da_table,
    adapt_de_table,
    adapt_hdprovi_split_tests,
    adapt_lemur,
    adapt_milo_da,
    adapt_milode,
)
from ._hdprovi import DRVIProgramSpec, adapt_hdprovi_drvi
from ._stream import CellTypeTree, SufficientStats, stream_from_anndata, stream_from_scores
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

adapt_de = adapt_de_table
adapt_da = adapt_da_table

__all__ = [
    "AnnotationAuditResult",
    "BridgeResult",
    "CellTypeTree",
    "DRVIProgramSpec",
    "Discovery",
    "DonorMoments",
    "SufficientStats",
    "adapt_da",
    "adapt_da_table",
    "adapt_de",
    "adapt_de_table",
    "adapt_hdprovi_drvi",
    "adapt_hdprovi_split_tests",
    "adapt_lemur",
    "adapt_milo_da",
    "adapt_milode",
    "annotate_telescoping_qc",
    "annotation_audit",
    "discover_programmes",
    "donor_moments",
    "gene_screen",
    "library_size_factors",
    "read_gmt",
    "score_gene_sets",
    "stream_from_anndata",
    "stream_from_scores",
    "technical_genes",
]
