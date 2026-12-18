"""profiterol.

PROfile Fitting of ICM Thermal and Extended Radio
Observations using joint Likelihoods.
"""

import jax

jax.config.update("jax_enable_x64", True)

from . import (  # noqa: E402
    cosmology,
    data,
    emission,
    external,
    fitter,
    models,
    priors,
    profiles,
)
from .fitter import Fitter  # noqa: E402

__version__ = "0.0.0"

__all__ = [
    "Fitter",
    "cosmology",
    "data",
    "emission",
    "external",
    "fitter",
    "models",
    "priors",
    "profiles",
]
