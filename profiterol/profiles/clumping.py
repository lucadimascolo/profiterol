"""Profiles specific to the clumping factor C = <ne^2> / <ne>^2.

The clumping factor is dimensionless and at least one (C = 1 for a
smooth gas). Generic shapes (Constant, Piecewise, ...) also fit the
clumping slot; radii are in kpc.
"""

import jax.numpy as jp

from .base import Profile


class Clumping(Profile):
    """Base class of the profiles specific to the clumping factor."""

    _kinds = ("clumping",)


# --- Power-law excess
# -----------------------------------------------------------------------------
class PowerLaw(Clumping):
    """Clumping rising as a power law, C = 1 + delta (r / r0)^slope.

    `delta` is the excess over a smooth gas at the pivot radius `r0`
    [kpc], which is best kept fixed (e.g. near r500); with delta >= 0
    and slope > 0, C tends to one in the core and grows outwards, as in
    hydrodynamical simulations.
    """

    def __init__(self, delta=None, r0=None, slope=2.0):
        super().__init__()
        self._parameter("delta", delta, "", "Excess over one at r0")
        self._parameter("r0", r0, "kpc", "Pivot radius")
        self._parameter("slope", slope, "", "Slope of the excess")
        self._done()

    def profile(self, r, delta, r0, slope):
        """Evaluate the profile at radii r [kpc]."""
        return 1.00 + delta * jp.power(r / r0, slope)
