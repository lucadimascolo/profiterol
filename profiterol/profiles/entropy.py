"""Profiles specific to the entropy K = kTe ne^(-2/3) [keV cm^2]; r in kpc.

Generic shapes (Beta, gNFW, Piecewise, ...) are in `profiles.generic`.
"""

import jax.numpy as jp
import numpy as np
from astropy import units as u

from .base import Profile


class Entropy(Profile):
    """Base class of the profiles specific to the entropy."""

    _kinds = ("entropy",)


# --- Cavagnolo et al. (2009)
# -----------------------------------------------------------------------------
class Cavagnolo09(Entropy):
    """Core entropy plus a power law (Cavagnolo et al. 2009, eq. 4).

    K = K0 + K100 (r / 100 kpc)^alpha: K0 is the excess above the power
    law in the core (near 0 for cool cores), K100 the entropy at 100 kpc
    without it.
    """

    def __init__(self, K0=None, K100=None, alpha=1.10):
        super().__init__()
        self._parameter("K0", K0, "keV cm^2", "Core entropy")
        self._parameter("K100", K100, "keV cm^2", "Power law at 100 kpc")
        self._parameter("alpha", alpha, "", "Power-law slope")
        self._done()

    def profile(self, r, K0, K100, alpha):
        """Evaluate the profile at radii r [kpc]."""
        return K0 + K100 * jp.power(r / 100.00, alpha)


# --- Baseline of gravitational collapse (Voit et al. 2005; Pratt et al. 2010)
# -----------------------------------------------------------------------------
class Baseline(Entropy):
    """The entropy of non-radiative collapse, for a mass M500.

    K = norm K500 (r / R500)^slope, with norm = 1.42 and slope = 1.1: the
    baseline of the non-radiative simulations of Voit et al. (2005),
    K/K200 = 1.32 (r/R200)^1.1, as scaled to R500 by Pratt et al. (2010,
    eq. 4; NFW with c500 = 3.2, fb = 0.15). K500 is their eq. 3::

        K500 = 106 keV cm^2 (M500 / 1e14 h70^-1 Msun)^(2/3) (1 / fb)^(2/3)
               E(z)^(-2/3) h70^(-4/3)

    and R500 = [3 M500 / (4 pi 500 rho_c(z))]^(1/3), with z and the
    cosmology of the Cluster. Cool cores and feedback raise the entropy
    above it in the core; use it as a reference or with `norm` free.

    Parameters
    ----------
    m500 : mass within R500, Msun.
    norm, slope : the baseline, 1.42 and 1.1 (fix or free them).
    fb : the baryon fraction of K500, 0.15 (Pratt et al. 2010).

    """

    def __init__(self, m500=None, norm=1.42, slope=1.10, fb=0.15):
        super().__init__()
        self._parameter("m500", m500, "Msun", "Mass within R500")
        self._parameter("norm", norm, "", "K(R500) / K500")
        self._parameter("slope", slope, "", "Power-law slope")
        self._parameter("fb", fb, "", "Baryon fraction of K500")
        self._done()

    def _setup(self, cluster):
        cosmo, z = cluster.cosmology, cluster.z
        rho = cosmo.critical_density(z).to_value(u.Msun / u.kpc**3)
        object.__setattr__(self, "_rho_c", float(rho))
        object.__setattr__(self, "_ez", float(cosmo.efunc(z)))
        object.__setattr__(self, "_h70", float(cosmo.H0.value) / 70.00)

    def r500(self, m500):
        """R500 [kpc] of a mass M500 [Msun] at the cluster's redshift."""
        if not hasattr(self, "_rho_c"):
            raise RuntimeError("Put the profile in a Cluster first.")
        return jp.power(3.00 * m500 / (4.00 * np.pi * 500.00 * self._rho_c),
                        1.00 / 3.00)

    def k500(self, m500, fb=0.15):
        """K500 [keV cm^2] of a mass M500 [Msun] (Pratt et al. 2010)."""
        if not hasattr(self, "_ez"):
            raise RuntimeError("Put the profile in a Cluster first.")
        m = m500 * self._h70 / 1e14
        return (106.00 * jp.power(m / fb, 2.00 / 3.00)
                * self._ez ** (-2.00 / 3.00) * self._h70 ** (-4.00 / 3.00))

    def profile(self, r, m500, norm, slope, fb):
        """Evaluate the profile at radii r [kpc]."""
        x = r / self.r500(m500)
        return norm * self.k500(m500, fb) * jp.power(x, slope)
