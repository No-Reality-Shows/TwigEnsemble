"""Auditable, updatable ensembles of decision-tree path rules."""
from importlib.metadata import version

from ._ensemble import (
    HAS_NUMBA,
    RuleConstraint,
    TwigEnsembleClassifier,
    TwigEnsembleRegressor,
    TwigRule,
)

__version__ = version("twig-ensemble")

__all__ = [
    "TwigEnsembleClassifier",
    "TwigEnsembleRegressor",
    "RuleConstraint",
    "TwigRule",
    "HAS_NUMBA",
    "__version__",
]
