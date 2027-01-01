# Maintenance & releases

## Release checklist

Before tagging a new version of `braidlet`:

1. **Increment the version** in `pyproject.toml` and the fallback `__version__` in
   `src/braidlet/__init__.py`.
2. **Update `CHANGELOG.md`** and `docs/changelog.md`.
3. **Run tests and build the wheel**:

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
   Python 3.10–3.13 (including a core job without `matplotlib`) and
   `.github/workflows/docs.yml` to build and deploy the documentation site.
6. **Publish a GitHub Release** for the tag. `.github/workflows/publish.yml` builds the
   source distribution and wheel, verifies them with `twine check`, and publishes to PyPI
   via OpenID Connect (OIDC) Trusted Publishing (`pypi` environment).
