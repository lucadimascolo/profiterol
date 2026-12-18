"""Profiles specific to the electron density [cm^-3]; radii in kpc.

Generic shapes (Beta, gNFW, ...) are in `profiles.generic`.
"""

import jax.numpy as jp

from .base import Profile


class Density(Profile):
    """Base class of the profiles specific to the electron density."""

    _kinds = ("density",)


# --- Double beta model
# -----------------------------------------------------------------------------
class DoubleBeta(Density):
    """Two beta models added in emission measure.

    The profile is::

        ne^2 = ne01^2 [1 + (r / rc1)^2]^(-3 beta1)
             + ne02^2 [1 + (r / rc2)^2]^(-3 beta2)
    """

    def __init__(
        self,
        ne01=None,
        rc1=None,
        beta1=2.0 / 3.0,
        ne02=None,
        rc2=None,
        beta2=2.0 / 3.0,
    ):
        super().__init__()
        self._parameter("ne01", ne01, "cm^-3", "Central density, first")
        self._parameter("rc1", rc1, "kpc", "Core radius, first")
        self._parameter("beta1", beta1, "", "Slope, first")
        self._parameter("ne02", ne02, "cm^-3", "Central density, second")
        self._parameter("rc2", rc2, "kpc", "Core radius, second")
        self._parameter("beta2", beta2, "", "Slope, second")
        self._done()

    def profile(self, r, ne01, rc1, beta1, ne02, rc2, beta2):
        """Evaluate the profile at radii r [kpc]."""
        ne2 = ne01**2 * jp.power(1.00 + (r / rc1) ** 2, -3.00 * beta1)
        ne2 += ne02**2 * jp.power(1.00 + (r / rc2) ** 2, -3.00 * beta2)
        return jp.sqrt(ne2)


# --- Vikhlinin et al. (2006)
# -----------------------------------------------------------------------------
class Vikhlinin06(Density):
    """Density model of Vikhlinin et al. (2006, eq. 3).

    The profile is::

        ne^2 = ne0^2 (r / rc)^(-alpha) / [1 + (r / rc)^2]^(3 beta - alpha / 2)
                   / [1 + (r / rs)^gamma]^(epsilon / gamma)
             + ne02^2 / [1 + (r / rc2)^2]^(3 beta2)

    The second term is off by default (ne02 = 0).
    """

    def __init__(
        self,
        ne0=None,
        rc=None,
        alpha=0.0,
        beta=2.0 / 3.0,
        rs=None,
        gamma=3.0,
        epsilon=0.0,
        ne02=0.0,
        rc2=1.0,
        beta2=2.0 / 3.0,
    ):
        super().__init__()
        self._parameter("ne0", ne0, "cm^-3", "Density normalisation")
        self._parameter("rc", rc, "kpc", "Core radius")
        self._parameter("alpha", alpha, "", "Inner cusp slope")
        self._parameter("beta", beta, "", "Beta slope")
        self._parameter("rs", rs, "kpc", "Steepening radius")
        self._parameter("gamma", gamma, "", "Width of the steepening")
        self._parameter("epsilon", epsilon, "", "Outer steepening")
        self._parameter("ne02", ne02, "cm^-3", "Second-core normalisation")
        self._parameter("rc2", rc2, "kpc", "Second-core radius")
        self._parameter("beta2", beta2, "", "Second-core slope")
        self._done()

    def profile(
        self, r, ne0, rc, alpha, beta, rs, gamma, epsilon, ne02, rc2, beta2
    ):
        """Evaluate the profile at radii r [kpc]."""
        x = r / rc
        ne2 = ne0**2 * jp.power(x, -alpha)
        ne2 *= jp.power(1.00 + x**2, -3.00 * beta + 0.50 * alpha)
        ne2 *= jp.power(1.00 + (r / rs) ** gamma, -epsilon / gamma)
        ne2 += ne02**2 * jp.power(1.00 + (r / rc2) ** 2, -3.00 * beta2)
        return jp.sqrt(ne2)
