# Codebase guide

## Architecture overview

`braidlet` is structured around a frozen 15-symbol top-level public API (`src/braidlet/__init__.py`)
using lazy `__getattr__` exports so `import braidlet` stays fast and never eagerly loads
`numpy`, `anndata`, or `matplotlib`:

| Module | Responsibility |
|---|---|
| `src/braidlet/_core.py` | Count validation, backed HDF5 streaming views, donor-moment aggregation, EB shrinkage (`eb_shrink_stratum_moments`), BH FDR. |
| `src/braidlet/donor.py` | `scran` / library size factors, donor moments, gene screening, cross-fitted varimax PCA (`DonorProgrammes`), GMT scoring. |
| `src/braidlet/stats.py` | Exact finite-cell and multinomial noise-corrected variance decomposition (`decompose`, `fraction_covariance`, `component_shares`). |
| `src/braidlet/uncertainty.py` | Vectorized $O(DK^2J)$ jackknife with LOO EB refitting and batch/subject-blocked permutation tests. |
| `src/braidlet/sensitivity.py` | Support curves, reference checks, and EB-aware batch-stratified sensitivity. |
| `src/braidlet/_contrast.py` | Leak-free DerSimonian–Laird WLS, Woodbury 1-RE GLS `(1|donor)`, Satterthwaite df, single-GEMM wild-cluster bootstrap, Kitagawa–Oaxaca + Shapley splits. |
| `src/braidlet/_coexpression.py` | Polarized bilinear co-variation (`C`, `A_intra`, `A_inter`, `I`, `Delta`), quadratic depth adjustment, pooled batch jackknife, differential co-variation. |
| `src/braidlet/baselines.py` | Moderated pseudobulk DE, CLR + Wilcoxon DA, and `InterpretationBridge`. |
| `src/braidlet/adapters.py` | Auto-adapting schemas for `PyDESeq2`/`DESeq2`, `dreamlet`, `crumblr`, `scCODA`, `Milo`, `miloDE`, and `LEMUR`. |
| `src/braidlet/pl.py` | 5 headless Okabe-Ito matplotlib figures + `source_data/*.csv` export (optional `[plot]` extra). |
| `src/braidlet/cli.py` | Zero-numpy-at-import CLI (`braidlet demo`, `braidlet analyse`, `braidlet coexpression`). |

## Setting up a development environment

```bash
git clone https://github.com/mdmanurung/braidlet.git
cd braidlet
uv venv .venv --python 3.12
source .venv/bin/activate
pip install -e ".[dev,docs]"
```

## Running checks locally

All pull requests must pass linting, formatting, full tests, lazy-import checks, and strict
Sphinx documentation builds:

```bash
ruff check src tests
ruff format --check src tests
pytest -q
python -c "import sys, braidlet; assert not ({'numpy', 'matplotlib'} & set(sys.modules))"
sphinx-build -W --keep-going -b html docs docs/_build/html
```

## Writing NumPy docstrings

Public functions and classes use NumPy docstring format (`Parameters`, `Returns`, `Attributes`,
`Notes`, `Examples`) so `sphinx.ext.napoleon` and `sphinx_autodoc_typehints` render clean API
reference pages automatically.
