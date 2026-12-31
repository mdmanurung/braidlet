# Codebase guide

## Architecture overview

`braidlet` v1.0.0 is structured around a frozen **6-symbol** top-level public API
(`src/braidlet/__init__.py`: `fit`, `Braidlet`, `DonorProgrammes`, `simulate`, `pl`, `tl`)
using lazy `__getattr__` exports so `import braidlet` stays fast and never eagerly loads
`numpy`, `anndata`, or `matplotlib`:

| Module | Responsibility |
|---|---|
| `src/braidlet/__init__.py` | Lazy 6-export top-level public surface (`fit`, `Braidlet`, `DonorProgrammes`, `simulate`, `pl`, `tl`). |
| `src/braidlet/api.py` | User entry point `bl.fit()` and unified `Braidlet` model handle (`.variance`, `.contrast`, `.telescoping`, `.annotation_audit`, `.bridge`, `.save`/`.load`). |
| `src/braidlet/_stream.py` | `CellTypeTree` (1–5+ tier messy ontology validator), `SufficientStats`, single-pass Chan online streaming (`stream_from_anndata`, `stream_from_scores`), and `manifest.json` offline persistence. |
| `src/braidlet/_model.py` | Unified Tree-BHDM engine: node-wise TLN Laplace-EM, Global+Branch+Leaf Matrix Tree-BP, exogenous Level-1 NNLS, Law-of-Total-Variance `(1\|batch)` BLUP, exact $L \times L$ tier-invariant variance partitioning, adaptive `P::other` frontier contrasts with Louis observed-information EM wild-cluster bootstrap, and bottom-up branch telescoping. |
| `src/braidlet/_gls.py` | Minimal OLS/WLS and Woodbury 1-RE `(1\|donor)` GLS solvers with Satterthwaite df and NaN-safe exposure resolution. |
| `src/braidlet/_audit.py` | Non-destructive 4-mode `16k`-row chunked `annotation_audit()` (`probs_obsm`, `conf_obs`, `tier_probs_obsm`, zero-diagonal `connectivities_obsp`) and `annotate_telescoping_qc()`. |
| `src/braidlet/_bridge.py` | Auto-adapting ecosystem `bridge()` schemas for `PyDESeq2`/`DESeq2`, `dreamlet`, `edgeR`, `scanpy`, `crumblr`, `scCODA`, `propeller`, `Milo`, `miloDE`, and `LEMUR`. |
| `src/braidlet/_core.py` | Count validation, backed HDF5 streaming utilities, BH FDR, and shared numeric helpers. |
| `src/braidlet/donor.py` | `scran` / library size factors, donor moments, gene screening, cross-fitted varimax PCA (`DonorProgrammes`), technical QC, and GMT scoring. |
| `src/braidlet/simulation.py` | Synthetic single-cell count and score simulators (`two_group`, `hierarchical`, `simpson`, `paired`, `continuous`). |
| `src/braidlet/pl.py` | 6 headless Okabe-Ito matplotlib figures (`variance`, `telescoping`, `pairing`, `contrast`, `celltypes`, `bridge`) + `source_data/*.csv` export (optional `[plot]` extra). |
| `src/braidlet/tl.py` | Power-user / developer subpackage exposing tree, streaming, audit, discovery, and bridge primitives. |
| `src/braidlet/cli.py` | Zero-numpy-at-import CLI (`braidlet fit`, `braidlet demo`). |

## Setting up a development environment

```bash
git clone https://github.com/mdmanurung/braidlet.git
cd braidlet
uv venv .venv --python 3.12
source .venv/bin/activate
pip install -e ".[dev,docs]"
```

## Running checks locally

All pull requests must pass linting, formatting, full tests, lazy-import checks, no-matplotlib
core checks, and strict Sphinx documentation builds:

```bash
ruff check src tests
ruff format --check src tests
pytest -q
pytest -q --ignore=tests/test_plotting.py -k "not plot"
python -c "import sys, braidlet; assert not ({'numpy', 'matplotlib'} & set(sys.modules))"
sphinx-build -W --keep-going -b html docs docs/_build/html
```

## Writing NumPy docstrings

Public functions and classes use NumPy docstring format (`Parameters`, `Returns`, `Attributes`,
`Notes`, `Examples`) so `sphinx.ext.napoleon` and `sphinx_autodoc_typehints` render clean API
reference pages automatically.
