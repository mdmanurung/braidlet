# Maintenance & releases

## Release checklist

Before tagging a new version of `braidlet`:

1. **Bump version** in `pyproject.toml` and fallback `__version__` in `src/braidlet/__init__.py`.
2. **Update `CHANGELOG.md`** (automatically included in {doc}`/changelog`).
3. **Verify tests and packaging**:

   ```bash
   ruff check src tests
   ruff format --check src tests
   pytest -q
   python -m build
   twine check dist/*
   ```

4. **Verify strict documentation build**:

   ```bash
   sphinx-build -W --keep-going -b html docs docs/_build/html
   ```

5. **Tag and push** to `main`; GitHub Actions runs `.github/workflows/tests.yml` across
   Python 3.10–3.13 (plus a no-`matplotlib` core job) and `.github/workflows/docs.yml` to build
   and deploy the documentation site.

## Reproducing benchmarks and multi-atlas figures

- **Synthetic NB calibration & Python head-to-head benchmarks**:
  `benchmarks/01_nb_calibration_and_eb.py`, `benchmarks/02_head_to_head_competitors.py`, and
  `benchmarks/03_render_benchmark_figures.py`.
- **Stephenson COVID-19 & TMS Mouse Spleen proof suite**:
  `scripts/01_compute-proof-tables.py` and `scripts/02_render-proof-figures.py`.
- **Multi-atlas PBMC synthesis & 500k backed `scran` benchmark**:
  `scripts/10_run-indonesia.py`, `scripts/11_run-onek1k.py`, `scripts/12_run-perez-sle.py`,
  `scripts/13_bench-backed-scran.py`, and `scripts/03_render-multi-atlas-figures.py`.
