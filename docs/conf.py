"""Sphinx configuration for braidlet documentation (scvi-tools / scverse layout)."""

from __future__ import annotations

import importlib.util
import inspect
import os
import re
import subprocess
import sys
from datetime import datetime
from importlib.metadata import metadata
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src")]

# -- Project information -----------------------------------------------------

info = metadata("braidlet")
project = info["Name"]
author = info.get("Author") or "braidlet contributors"
copyright = f"{datetime.now():%Y}, {author}"
version = info["Version"]
release = info["Version"]
repository_url = "https://github.com/mdmanurung/braidlet"

bibtex_bibfiles = ["references.bib"]
bibtex_reference_style = "author_year"
templates_path = ["_templates"]
nitpicky = True
needs_sphinx = "7.0"

html_context = {
    "display_github": True,
    "github_user": "mdmanurung",
    "github_repo": "braidlet",
    "github_version": "main",
    "conf_py_path": "/docs/",
}

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.extlinks",
    "sphinx.ext.githubpages",
    "sphinx.ext.intersphinx",
    "sphinx.ext.linkcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",  # must follow napoleon
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.bibtex",
    "sphinxext.opengraph",
]

nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_execution_timeout = 180

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

ogp_site_url = "https://mdmanurung.github.io/braidlet/"
ogp_image = "https://mdmanurung.github.io/braidlet/_static/tasks.png"

autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
typehints_defaults = "braces"
always_use_bars_union = True

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_use_ivar = True
napoleon_preprocess_types = False

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
    "substitution",
]
myst_heading_anchors = 3
myst_url_schemes = ("http", "https", "mailto")

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]

extlinks = {
    "issue": (f"{repository_url}/issues/%s", "#%s"),
    "pr": (f"{repository_url}/pull/%s", "#%s"),
    "ghuser": ("https://github.com/%s", "@%s"),
}

# Skip remote intersphinx fetches when building offline (BRAIDLET_DOCS_OFFLINE=1)
intersphinx_timeout = 15
if os.environ.get("BRAIDLET_DOCS_OFFLINE") == "1":
    intersphinx_mapping: dict[str, tuple[str, None]] = {}
else:
    intersphinx_mapping = {
        "anndata": ("https://anndata.readthedocs.io/en/stable/", None),
        "matplotlib": ("https://matplotlib.org/stable/", None),
        "numpy": ("https://numpy.org/doc/stable/", None),
        "pandas": ("https://pandas.pydata.org/docs/", None),
        "python": ("https://docs.python.org/3", None),
        "scanpy": ("https://scanpy.readthedocs.io/en/stable/", None),
        "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    }

nitpick_ignore_regex = [
    (r"py:.*", r"pd\..*"),
    (r"py:.*", r"pandas\..*"),
    (r"py:.*", r"np\..*"),
    (r"py:.*", r"numpy\..*"),
    (r"py:.*", r"anndata\..*"),
    (r"py:.*", r"AnnData"),
    (r"py:.*", r"Path"),
    (r"py:.*", r"pathlib\..*"),
    (r"py:.*", r"matplotlib\..*"),
    (r"py:.*", r"Figure"),
    (r"py:.*", r"scipy\..*"),
    (r"py:.*", r"braidlet\._.*"),
    (r"py:.*", r"collections\.abc\..*"),
    (r"py:.*", r"Braidlet"),
    (r"py:.*", r"DonorProgrammes"),
    (r"py:.*", r"DRVIProgramSpec"),
    (r"py:.*", r"BridgeResult"),
    (r"py:.*", r"AnnotationAuditResult"),
    (r"py:.*", r"TreeContrastResult"),
    (r"py:.*", r"CellTypeTree"),
    (r"py:.*", r"SufficientStats"),
    (r"py:.*", r"DonorMoments"),
    (r"py:.*", r"Discovery"),
    (r"py:.*", r"Any"),
    (r"py:.*", r"Sequence"),
    (r"py:.*", r"Mapping"),
    (r"py:.*", r"Iterable"),
    (r"py:.*", r"Literal"),
    (r"py:.*", r"None"),
    (r"py:.*", r"bool"),
    (r"py:.*", r"int"),
    (r"py:.*", r"float"),
    (r"py:.*", r"str"),
    (r"py:.*", r"dict"),
    (r"py:.*", r"list"),
    (r"py:.*", r"tuple"),
    (r"py:.*", r"set"),
    (r"py:.*", r"object"),
]

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_book_theme"
html_title = "braidlet"
html_static_path = ["_static"]
html_css_files = ["css/override.css"]
html_show_sphinx = False
pygments_style = "default"

html_theme_options = {
    "repository_url": repository_url,
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": False,
    "show_toc_level": 2,
    "logo": {
        "image_light": "_static/logo.svg",
        "image_dark": "_static/logo_dark.svg",
    },
}

# -- Linkcode resolver -------------------------------------------------------


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT).strip().decode()


git_ref: str | None = None
try:
    git_ref = _git("name-rev", "--name-only", "--no-undefined", "HEAD")
    git_ref = re.sub(r"^(remotes/[^/]+|tags)/", "", git_ref)
except Exception:
    git_ref = None

if not git_ref or re.search(r"[\^~]", git_ref):
    try:
        git_ref = _git("rev-parse", "HEAD")
    except Exception:
        git_ref = "main"

_spec = importlib.util.find_spec("braidlet")
_braidlet_root = (
    os.path.dirname(_spec.origin) if (_spec and _spec.origin) else str(ROOT / "src" / "braidlet")
)


def linkcode_resolve(domain: str, info: dict[str, str]) -> str | None:
    """Resolve Python objects to GitHub source file line ranges."""
    if domain != "py":
        return None
    try:
        obj: Any = sys.modules[info["module"]]
        for part in info["fullname"].split("."):
            obj = getattr(obj, part)
        obj = inspect.unwrap(obj)
        if isinstance(obj, property):
            obj = inspect.unwrap(obj.fget)
        source_file = inspect.getsourcefile(obj)
        if source_file is None:
            return None
        path = os.path.relpath(source_file, start=_braidlet_root)
        src, lineno = inspect.getsourcelines(obj)
    except Exception:
        return None
    return f"{repository_url}/blob/{git_ref}/src/braidlet/{path}#L{lineno}-L{lineno + len(src) - 1}"
