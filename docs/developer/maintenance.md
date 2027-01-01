# Maintenance & releases

## Release checklist

Before tagging a new version of `braidlet`:

1. **Increment the version** in `pyproject.toml` and the fallback `__version__` in
   `src/braidlet/__init__.py`.
2. **Update `CHANGELOG.md`** and `docs/changelog.md`.
3. **Verify tests and package build**:

   ```bash
   ruff check src tests
   ruff format --check src tests
   pytest -q
   uv build --wheel
   ```

4. **Verify the strict documentation build**:

   ```bash
   sphinx-build -W --keep-going -b html docs docs/_build/html
   ```

5. **Tag and push** to `main`. GitHub Actions runs `.github/workflows/tests.yml` across
   Python 3.10–3.14 (including a core job without `matplotlib`) and
   `.github/workflows/docs.yml` to build and deploy the documentation site.

## Reproducing v1.0.0 validation and historical v0.9.0 benchmarks

- **v1.0.0 unit invariants (`U1–U12`) and API test suite**:
  `pytest -q tests/test_v1_invariants.py tests/test_v1_api.py`.
- **v1.0.0 Gamma–Poisson negative-binomial simulation suite (`S1–S8`) and falsification gates
  (`F1b`, `F2`)**:
  `benchmarks/v1_nb_suite.py` and `benchmarks/v1_falsification_gates.py`.
- **v1.0.0 Stephenson COVID-19 evaluation (`R1`) and 100-permutation null calibration
  (`R-Null-1`)**:
  `benchmarks/v1_stephenson_r1_and_null.py`.
- **v1.0.0 graphical model schematics**:
  `scripts/04_render-model-schematics.py`.
- **Historical v0.9.0 multi-atlas and comparator baseline** (preserved on git tag `v0.9.0`):
  `benchmarks/01_nb_calibration_and_eb.py`, `benchmarks/02_head_to_head_competitors.py`,
  and `scripts/10_run-indonesia.py` – `scripts/13_bench-backed-scran.py`.
