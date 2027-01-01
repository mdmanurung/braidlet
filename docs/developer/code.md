# Codebase guide

## Architecture overview

`braidlet` v1.1.0 exposes a frozen **6-symbol** top-level public API
(`src/braidlet/__init__.py`: `fit`, `Braidlet`, `DonorProgrammes`, `simulate`, `pl`, `tl`)
via lazy `__getattr__` loading, so `import braidlet` executes rapidly without importing
`numpy`, `anndata`, or `matplotlib`:

| Module | Responsibility |
|---|---|
| `src/braidlet/__init__.py` | Lazy 6-symbol top-level public interface (`fit`, `Braidlet`, `DonorProgrammes`, `simulate`, `pl`, `tl`). |
| `src/braidlet/api.py` | User entry point `bl.fit()` and unified `Braidlet` model container (`.variance`, `.contrast`, `.telescoping`, `.annotation_audit`, `.bridge`, `.save`/`.load`). |
| `src/braidlet/_stream.py` | `CellTypeTree` (multi-tier ontology validator supporting 1–5+ levels with irregular hierarchies), `SufficientStats`, single-pass Chan online streaming (`stream_from_anndata`, `stream_from_scores`), and offline `manifest.json` persistence. |
| `src/braidlet/_model.py` | Unified cell-level hierarchical mixed model engine: node-wise tree-structured logistic-normal (TLN) Laplace expectation–maximization (EM), three-level Gaussian expression mixed model (Tree-BP; global, branch, and leaf levels), exogenous cell-level non-negative least squares (NNLS) variance estimation, `(1\|batch)` posterior random-effects batch adjustment (BLUP) under the law of total variance, exact $L \times L$ tier-invariant variance partitioning, adaptive contrasts pooling rare subtypes into a residual lineage category (`P::other`) with a Louis observed-information EM wild-cluster bootstrap, and bottom-up hierarchical lineage decomposition. |
| `src/braidlet/_gls.py` | Minimal ordinary and weighted least-squares (OLS/WLS) solvers and a Woodbury single-random-effect `(1\|donor)` generalized least-squares (GLS) solver with Satterthwaite degrees of freedom and `NaN`-safe exposure handling. |
| `src/braidlet/_audit.py` | Non-destructive, four-mode `annotation_audit()` processed in `16k`-row chunks (`probs_obsm`, `conf_obs`, `tier_probs_obsm`, and zero-diagonal `connectivities_obsp`) and `annotate_telescoping_qc()`. |
| `src/braidlet/_hdprovi.py` | Zero-dependency HDProVI DRVI decoder adapters (`adapt_hdprovi_drvi`, `DRVIProgramSpec`, `WeightedGeneProgrammes`) and row-aligned duck-typed `MuData` facade (`resolve_mudata_view`). |
| `src/braidlet/_bridge.py` | Automatic schema adapters for `bridge()` supporting external outputs from `PyDESeq2`/`DESeq2`, `dreamlet`, `edgeR`, `scanpy`, `HDProVI` (DE, DA, and split tests), `crumblr`, `scCODA`, `propeller`, `Milo`, `miloDE`, and `LEMUR`. |
| `src/braidlet/_core.py` | Count validation, backed HDF5 streaming utilities, Benjamini–Hochberg false discovery rate (FDR) control, and shared numerical utilities. |
| `src/braidlet/donor.py` | Pooled `scran` and library-size normalization factors, donor-level moments, gene screening, cross-fitted varimax principal component analysis (`DonorProgrammes`), technical quality control, and Gene Matrix Transposed (GMT) gene-set scoring. |
| `src/braidlet/simulation.py` | Synthetic single-cell count and score simulators (`two_group`, `hierarchical`, `simpson`, `paired`, `continuous`). |
| `src/braidlet/pl.py` | Six headless Okabe–Ito `matplotlib` figures (`variance`, `telescoping`, `pairing`, `contrast`, `celltypes`, `bridge`) with `source_data/*.csv` export (optional `[plot]` dependency group). |
| `src/braidlet/tl.py` | Low-level developer subpackage exposing ontology, streaming, annotation-audit, program-discovery, and external-bridge functions. |
| `src/braidlet/cli.py` | Command-line interface (`braidlet fit`, `braidlet demo`) that avoids importing `numpy` at startup. |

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
