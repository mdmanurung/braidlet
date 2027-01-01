"""Cell-level Tree-Structured Bilinear Hierarchical Mixed Model for single-cell cohorts.

Top-level API (6 lazy-loaded symbols):
- Workflows: ``fit``, ``simulate``
- Core classes: ``Braidlet``, ``DonorProgrammes``
- Submodules: ``pl`` (6 headless scientific plots, lazy matplotlib) and ``tl``
  (low-level streaming, ontology, discovery, and DE/DA/Milo adapter primitives)
"""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import pl, tl
    from .api import Braidlet, fit
    from .donor import DonorProgrammes
    from .simulation import simulate

try:
    __version__ = _pkg_version("braidlet")
except PackageNotFoundError:  # pragma: no cover - uninstalled source tree
    __version__ = "1.1.1"

_EXPORTS: dict[str, tuple[str, str]] = {
    "Braidlet": (".api", "Braidlet"),
    "DonorProgrammes": (".donor", "DonorProgrammes"),
    "fit": (".api", "fit"),
    "simulate": (".simulation", "simulate"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        obj = getattr(importlib.import_module(mod_name, __name__), attr)
        globals()[name] = obj
        return obj
    if name in ("tl", "pl"):
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module 'braidlet' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "Braidlet",
    "DonorProgrammes",
    "fit",
    "pl",
    "simulate",
    "tl",
]
