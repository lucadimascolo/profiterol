"""Results of other analyses, fitted as observations.

Inputs that are not data but the outcome of another fit (e.g. posterior
samples of Compton-y maps from `eszee`). They enter the likelihood like
the observations, and are added to the `Data` collection with them
(`Data(center, ...)`, which tells them apart by type, or
`Data.add_external`), to share its centre and masks; their parameters
are named `EXT<nn>_<name>`.
"""

from . import sz
from .sz import ComptonY

__all__ = ["ComptonY", "sz"]
