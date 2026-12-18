"""X-ray observations: the generic core and the instrument classes.

Planned: XMM-Newton (per camera; filter-wheel-closed particle background,
soft protons, analytic PSF) and eROSITA (per telescope module).
"""

from . import background
from .background import Flat, Physical, Template
from .base import Xray
from .chandra import Chandra

__all__ = ["Chandra", "Flat", "Physical", "Template", "Xray", "background"]
