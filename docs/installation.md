# Installation

## Quick install

`braidlet` requires Python ≥ 3.10 (tested on 3.10–3.14) and depends only on `numpy`, `scipy`, `pandas`, and
`anndata` (no PyTorch, JAX, or GPU required). We recommend installing into a virtual environment
to avoid conflicts with other single-cell packages.

Install directly from GitHub:

```bash
pip install "git+https://github.com/mdmanurung/braidlet.git"
```

Or install from a local clone with the optional plotting suite:

```bash
git clone https://github.com/mdmanurung/braidlet.git
cd braidlet
pip install -e ".[plot]"
```

Don't know how to set up a virtual environment? Check out the [prerequisites](#prerequisites)
section below.

## Prerequisites

### Virtual environment

A virtual environment can be created with either `uv` or `conda`. We currently support
Python 3.10 – 3.14.

For `venv`, we recommend [uv](https://github.com/astral-sh/uv):

```bash
pip install -U uv
uv venv .venv --python 3.12
source .venv/bin/activate   # macOS and Linux
.venv\Scripts\activate      # Windows
```

For `conda`, we recommend [Miniforge](https://github.com/conda-forge/miniforge):

```bash
conda create -n braidlet-env python=3.12
conda activate braidlet-env
```

### Core vs plotting dependencies

The core `braidlet` package intentionally excludes `matplotlib` so headless HPC pipelines,
SLURM workers, and minimal containers stay lightweight. Importing `braidlet` does not eagerly
import `numpy`, `anndata`, or `matplotlib` (lazy top-level exports via `__getattr__`).

## Optional dependencies

`braidlet` provides three optional dependency groups via `pip`:

To include headless PDF/PNG figure generation (`braidlet.pl` and CLI `--plots`):

```bash
pip install -e ".[plot]"
```

To install development, linting (`ruff`), testing (`pytest`), and packaging tools:

```bash
pip install -e ".[dev]"
```

To build this Sphinx documentation locally:

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

## Verify installation

Confirm that the package, lazy imports, and CLI work cleanly:

```bash
python -c "import braidlet as bl; print(bl.__version__)"
braidlet --help
braidlet demo --scenario hierarchical --out /tmp/braidlet_smoke
```

## Large-cohort & HPC usage

For cohorts exceeding ~200,000 cells, pass the `.h5ad` file path directly to `bl.fit("atlas.h5ad", ...)`
or `braidlet fit atlas.h5ad ...`. `braidlet` opens the file in `backed="r"` mode automatically,
streams raw cell counts in bounded `16,384`-cell chunks into immutable sufficient statistics, and
closes the HDF5 handle immediately (extract-and-detach). On shared HPC clusters, align BLAS thread
variables with your allocated cores (`--threads 1` or `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`).
