"""Fitting backends: each fills the results of a `Fitter`."""

from .nautilus import run_nautilus
from .numpyro import run_numpyro
from .optimize import run_optimize

METHODS = {
    "optimize": run_optimize,
    "numpyro": run_numpyro,
    "nautilus": run_nautilus,
}

__all__ = ["METHODS", "run_nautilus", "run_numpyro", "run_optimize"]
