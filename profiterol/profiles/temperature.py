"""Profiles specific to the electron temperature [keV]; radii in kpc.

Generic shapes (Constant, Beta, ...) are in `profiles.generic`.
"""

import jax.numpy as jp

from .base import Profile


class Temperature(Profile):
    """Base class of the profiles specific to the electron temperature."""

    _kinds = ("temperature",)


# --- Vikhlinin et al. (2006)
# -----------------------------------------------------------------------------
class Vikhlinin06(Temperature):
    """Temperature model of Vikhlinin et al. (2006, eqs. 4-6).

    T = T0 [(x + tmin) / (x + 1)] (r / rt)^(-a) / [1 + (r / rt)^b]^(c / b),
    with x = (r / rcool)^acool. tmin is the ratio Tmin / T0 of the cool
    core.
    """

    def __init__(
        self,
        T0=None,
        rcool=None,
        acool=2.0,
        tmin=1.0,
        rt=None,
        a=0.0,
        b=2.0,
        c=0.0,
    ):
        super().__init__()
        self._parameter("T0", T0, "keV", "Temperature normalisation")
        self._parameter("rcool", rcool, "kpc", "Cool-core radius")
        self._parameter("acool", acool, "", "Cool-core slope")
        self._parameter("tmin", tmin, "", "Central temperature ratio")
        self._parameter("rt", rt, "kpc", "Transition radius")
        self._parameter("a", a, "", "Inner slope")
        self._parameter("b", b, "", "Width of the transition")
        self._parameter("c", c, "", "Outer slope")
        self._done()

    def profile(self, r, T0, rcool, acool, tmin, rt, a, b, c):
        """Evaluate the profile at radii r [kpc]."""
        x = jp.power(r / rcool, acool)
        core = (x + tmin) / (x + 1.00)
        outer = jp.power(r / rt, -a) * jp.power(1.00 + (r / rt) ** b, -c / b)
        return T0 * core * outer


# --- Polytropic
# -----------------------------------------------------------------------------
class Polytropic(Temperature):
    """Polytropic gas, T = T0 (ne / n0)^(gamma - 1): T a function of ne.

    The density must be given by a profile of its own. T0 is the
    temperature at the reference density `n0` [cm^-3], fixed by default
    (1e-3); `gamma` = 1 is isothermal, 5/3 adiabatic (constant entropy).
    """

    _needs = ("ne",)

    def __init__(self, T0=None, gamma=None, n0=1e-3):
        super().__init__()
        self._parameter("T0", T0, "keV", "Temperature at n0")
        self._parameter("gamma", gamma, "", "Polytropic index")
        self._parameter("n0", n0, "cm^-3", "Reference density")
        self._done()

    def profile(self, r, T0, gamma, n0, ne):
        """Evaluate the profile at radii r [kpc], for the density ne."""
        return T0 * jp.power(ne / n0, gamma - 1.00)
