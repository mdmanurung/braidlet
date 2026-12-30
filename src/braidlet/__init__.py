"""Donor-level gene programme, variance, contrast, and co-variation decomposition.

Top-level API (15 lazy-loaded symbols):
- Workflows: ``analyse``, ``coexpression``, ``estimate``, ``contrast``, ``bridge``, ``simulate``
- Baselines: ``pseudobulk_de``, ``differential_abundance``
- Result types: ``Analysis``, ``Coexpression``, ``Contrast``, ``DonorProgrammes``,
                ``InterpretationBridge``
- Submodules: ``pl`` (5 headless plots, lazy matplotlib) and ``tl`` (low-level stats/adapters)
"""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import pl, tl
    from ._coexpression import Coexpression, coexpression
    from ._contrast import Contrast, contrast
    from .adapters import bridge
    from .analysis import Analysis, analyse, estimate
    from .baselines import InterpretationBridge, differential_abundance, pseudobulk_de
    from .donor import DonorProgrammes
    from .simulation import simulate

try:
    __version__ = _pkg_version("braidlet")
except PackageNotFoundError:  # pragma: no cover - uninstalled source tree
    __version__ = "0.9.0"

_EXPORTS: dict[str, tuple[str, str]] = {
    "Analysis": (".analysis", "Analysis"),
    "Coexpression": ("._coexpression", "Coexpression"),
    "Contrast": ("._contrast", "Contrast"),
    "DonorProgrammes": (".donor", "DonorProgrammes"),
    "InterpretationBridge": (".baselines", "InterpretationBridge"),
    "analyse": (".analysis", "analyse"),
    "bridge": (".adapters", "bridge"),
    "coexpression": ("._coexpression", "coexpression"),
    "contrast": ("._contrast", "contrast"),
    "differential_abundance": (".baselines", "differential_abundance"),
    "estimate": (".analysis", "estimate"),
    "pseudobulk_de": (".baselines", "pseudobulk_de"),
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
    "Analysis",
    "Coexpression",
    "Contrast",
    "DonorProgrammes",
    "InterpretationBridge",
    "analyse",
    "bridge",
    "coexpression",
    "contrast",
    "differential_abundance",
    "estimate",
    "pl",
    "pseudobulk_de",
    "simulate",
    "tl",
]
