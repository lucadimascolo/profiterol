"""Generic radial shapes, usable for any thermodynamic quantity.

The amplitude `norm` takes the units of the Cluster slot the profile is
put in (cm^-3 for density, keV for temperature, keV cm^-3 for pressure,
solar for metallicity). Radii are in kpc.
"""

import jax.numpy as jp

from .base import Profile


# --- Constant
# -----------------------------------------------------------------------------
class Constant(Profile):
    """Uniform profile, norm."""

    def __init__(self, norm=None):
        super().__init__()
        self._parameter("norm", norm, None, "Value")
        self._done()

    def profile(self, r, norm):
        """Evaluate the profile at radii r [kpc]."""
        return norm * jp.ones_like(r)


# --- Beta model
# -----------------------------------------------------------------------------
class Beta(Profile):
    """Beta model, norm [1 + (r / rc)^2]^(-3 beta / 2).

    The exponent follows the convention of the density beta model. The
    metallicity profile of Donahue et al. (2014), with exponent -3 b, is
    beta = 2 b.
    """

    def __init__(self, norm=None, rc=None, beta=2.0 / 3.0):
        super().__init__()
        self._parameter("norm", norm, None, "Central value")
        self._parameter("rc", rc, "kpc", "Core radius")
        self._parameter("beta", beta, "", "Slope")
        self._done()

    def profile(self, r, norm, rc, beta):
        """Evaluate the profile at radii r [kpc]."""
        return norm * jp.power(1.00 + (r / rc) ** 2, -1.50 * beta)


# --- Generalised NFW
# -----------------------------------------------------------------------------
class gNFW(Profile):
    """Generalised NFW (Nagai et al. 2007).

    norm / {(r / rs)^gamma [1 + (r / rs)^alpha]^((beta - gamma) / alpha)}

    The slopes default to the universal pressure profile of Arnaud et al.
    (2010).
    """

    def __init__(
        self, norm=None, rs=None, alpha=1.0510, beta=5.4905, gamma=0.3081
    ):
        super().__init__()
        self._parameter("norm", norm, None, "Normalisation")
        self._parameter("rs", rs, "kpc", "Scale radius")
        self._parameter("alpha", alpha, "", "Intermediate slope")
        self._parameter("beta", beta, "", "Outer slope")
        self._parameter("gamma", gamma, "", "Inner slope")
        self._done()

    def profile(self, r, norm, rs, alpha, beta, gamma):
        """Evaluate the profile at radii r [kpc]."""
        x = r / rs
        return norm / (
            jp.power(x, gamma)
            * jp.power(1.00 + x**alpha, (beta - gamma) / alpha)
        )


# --- Piecewise power law
# -----------------------------------------------------------------------------
class Piecewise(Profile):
    """Piecewise power law: free values at fixed radii, log-log interpolated.

    `radii` [kpc] are fixed and increasing; `values` takes one value per
    node, e.g. `priors.uniform(1, 30, shape=len(radii))`. The profile is
    constant beyond the first and last node. With the nodes spread over
    the radial range of the data, it follows structure that a smooth
    parametric shape cannot (e.g. a temperature dip).
    """

    def __init__(self, radii=None, values=None):
        super().__init__()
        self._parameter("radii", radii, "kpc", "Node radii (fixed)")
        self._parameter("values", values, None, "Values at the nodes")
        self._done()

    def profile(self, r, radii, values):
        """Evaluate the profile at radii r [kpc]."""
        x = jp.log(jp.asarray(radii, dtype=float))
        y = jp.log(values)
        return jp.exp(jp.interp(jp.log(r), x, y))
