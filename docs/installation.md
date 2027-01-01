# Installation

## Quick install

`braidlet` requires Python ≥ 3.10 (tested on Python 3.10–3.13) and depends only on `numpy`,
`scipy`, `pandas`, and `anndata` (no PyTorch, JAX, or GPU required). Top-level exports load
lazily, and `matplotlib` is kept optional so headless HPC workers stay lightweight.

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

## Virtual environment

Create a dedicated environment with [uv](https://github.com/astral-sh/uv) or
[Miniforge](https://github.com/conda-forge/miniforge) (Python 3.10–3.13):

```bash
# uv
pip install -U uv
uv venv .venv --python 3.12
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# conda / mamba
conda create -n braidlet-env python=3.12
conda activate braidlet-env
```

## Optional extras

Core features—including `MuData` views and HDProVI DRVI adapters—require no extra packages.
Three optional `pip` extras are available:

```bash
pip install -e ".[plot]"   # headless PDF/PNG plotting (braidlet.pl and CLI --plots)
pip install -e ".[dev]"    # development, ruff linting, and pytest suite
pip install -e ".[docs]"   # local Sphinx build (sphinx-build -b html docs docs/_build/html)
```

## Verify installation

Confirm that the package, lazy imports, and CLI work:

```bash
python -c "import braidlet as bl; print(bl.__version__)"
braidlet --help
braidlet demo --scenario hierarchical --out /tmp/braidlet_smoke
```

## Large-cohort & HPC usage

For large cohorts, pass the `.h5ad` path directly to `bl.fit("atlas.h5ad", ...)` or
`braidlet fit atlas.h5ad ...`. `braidlet` opens the file in disk-backed (`backed="r"`) mode,
streams raw cell counts in bounded `8,192`-cell chunks (`16,384`-cell chunks for
`annotation_audit()`) into compact sufficient statistics, and closes the HDF5 handle immediately
afterward. On shared HPC clusters, match BLAS threads to your allocated CPU cores (`--threads 1`
or `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`).
