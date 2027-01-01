# Codebase guide

## Architecture overview

`braidlet` v1.1.0 exposes a frozen **6-symbol** top-level public API
(`src/braidlet/__init__.py`: `fit`, `Braidlet`, `DonorProgrammes`, `simulate`, `pl`, `tl`)
via lazy `__getattr__` loading, so `import braidlet` avoids importing `numpy`, `anndata`, or
`matplotlib` at startup:

| Module | Responsibility |
|---|---|
| `src/braidlet/__init__.py` | Lazy 6-symbol top-level public interface (`fit`, `Braidlet`, `DonorProgrammes`, `simulate`, `pl`, `tl`). |
| `src/braidlet/api.py` | User entry point `bl.fit()` and `Braidlet` model container (`.variance`, `.contrast`, `.telescoping`, `.annotation_audit`, `.bridge`, `.save`/`.load`). |
| `src/braidlet/_stream.py` | Multi-tier ontology tree (`CellTypeTree`), immutable `SufficientStats`, single-pass streaming (`stream_from_anndata`, `stream_from_scores`), and offline disk persistence. |
| `src/braidlet/_model.py` | Hierarchical mixed-model engine for tree-structured composition and expression estimation, batch adjustment, tier-invariant variance partitioning, exposure contrasts, and bottom-up hierarchical lineage decomposition. |
| `src/braidlet/_gls.py` | Ordinary, weighted, and single-random-effect `(1\|donor)` generalized least-squares solvers with Satterthwaite degrees of freedom. |
| `src/braidlet/_audit.py` | Chunked four-mode `annotation_audit()` (`probs_obsm`, `conf_obs`, `tier_probs_obsm`, `connectivities_obsp`) and `annotate_telescoping_qc()`. |
| `src/braidlet/_hdprovi.py` | Zero-dependency HDProVI DRVI decoder adapters (`adapt_hdprovi_drvi`, `DRVIProgramSpec`, `WeightedGeneProgrammes`) and duck-typed `MuData` view resolution (`resolve_mudata_view`). |
| `src/braidlet/_bridge.py` | Schema adapters for `bridge()` linking external outputs from `PyDESeq2`/`DESeq2`, `dreamlet`, `edgeR`, `scanpy`, `HDProVI`, `crumblr`, `scCODA`, `propeller`, `Milo`, `miloDE`, and `LEMUR`. |
| `src/braidlet/_core.py` | Count validation, backed HDF5 streaming helpers, Benjamini–Hochberg FDR control, and shared numerical utilities. |
| `src/braidlet/donor.py` | Pooled `scran` and library-size normalization, donor-level moments, gene screening, out-of-fold donor gene programs (`DonorProgrammes`), technical gene filters, and GMT gene-set scoring. |
| `src/braidlet/simulation.py` | Synthetic single-cell count and score simulators (`two_group`, `hierarchical`, `simpson`, `paired`, `continuous`, and related scenarios). |
| `src/braidlet/pl.py` | Six headless `matplotlib` plotting functions (`variance`, `telescoping`, `pairing`, `contrast`, `celltypes`, `bridge`) with source-data `.csv` export (optional `[plot]` extra). |
| `src/braidlet/tl.py` | Low-level developer subpackage exporting ontology, streaming, annotation-audit, program-discovery, and external-adapter utilities. |
| `src/braidlet/cli.py` | Command-line interface (`braidlet fit`, `braidlet demo`) with lazy imports. |

## Setting up a development environment

```bash
git clone https://github.com/mdmanurung/braidlet.git
cd braidlet
uv venv .venv --python 3.12
source .venv/bin/activate
pip install -e ".[dev,docs]"
```

## Running checks locally

All pull requests must pass linting, formatting, the full test suite, lazy-import verification,
core tests without `matplotlib`, and strict Sphinx documentation builds:

```bash
ruff check src tests
ruff format --check src tests
pytest -q
pytest -q --ignore=tests/test_plotting.py -k "not plot"
python -c "import sys, braidlet; assert not ({'numpy', 'matplotlib'} & set(sys.modules))"
sphinx-build -W --keep-going -b html docs docs/_build/html
```

## Writing NumPy docstrings

Public functions and classes use the NumPy docstring convention (`Parameters`, `Returns`,
`Attributes`, `Notes`, `Examples`) so `sphinx.ext.napoleon` and `sphinx_autodoc_typehints`
render API reference pages automatically.
