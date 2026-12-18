"""The astrophysical X-ray background: one sky shared by the observations.

Uniform on the scale of a cluster, the same for every observation of the
field, whatever the instrument: its parameters are physical (XSPEC
normalisations per arcmin^2) and belong to the `Data` collection
(`SKY_<name>`), not to one observation. Observations with a `Physical`
background fold it through their own responses and add it to their
particle background.

Components (Hickox & Markevitch 2006; McCammon et al. 2002; Snowden et
al. 2008):

- ``lhb``: Local Hot Bubble, unabsorbed APEC, kT ~ 0.1 keV;
- ``halo``: Galactic halo, absorbed APEC, kT ~ 0.2-0.3 keV;
- ``hot``: hotter foreground (e.g. towards the eROSITA bubbles), absorbed
  APEC, kT ~ 0.6-0.9 keV; off by default (norm 0);
- ``cxb``: the unresolved cosmic X-ray background, absorbed power law,
  photon index ~1.4-1.5.

The absorption is that of each observation (`nh`). APEC norms are
1e-14 / (4 pi D^2) int ne nH dV per arcmin^2, the power-law norm is in
photons/keV/cm^2/s at 1 keV per arcmin^2. For reference, the whole CXB is
~9.6e-7 in these units (11.6 photons/keV/cm^2/s/sr; De Luca & Molendi
2004); what is left after masking the detected sources depends on the
depth (~30-60% for a few tens of ks with Chandra). The defaults are wide
log-uniform priors: a field with little soft coverage cannot separate
the foreground components, so priors from ROSAT or eROSITA spectra of
the surroundings, and from source counts for the CXB, are worth giving.
"""

import numpy as np

from .. import priors
from ..profiles.base import _describe

# name: (spectrum, absorbed, shape parameter, description)
COMPONENTS = dict(
    lhb=("apec", False, "kT", "Local Hot Bubble"),
    halo=("apec", True, "kT", "Galactic halo"),
    hot=("apec", True, "kT", "hot foreground"),
    cxb=("powerlaw", True, "index", "unresolved cosmic X-ray background"),
)
# grid of photon indices of the power-law tables
INDICES = np.linspace(0.50, 3.50, 31)


class Sky:
    """The astrophysical background of the field, shared by observations.

    Each component has a normalisation and a shape parameter (temperature
    or photon index): a number (fixed), a prior (free) or a
    `priors.Function` (tied), as any parameter. A normalisation fixed at
    0 removes the component.

    Parameters
    ----------
    lhb, halo, hot : APEC normalisations per arcmin^2.
    cxb : power-law normalisation per arcmin^2 (photons/keV/cm^2/s at
        1 keV).
    lhb_kT, halo_kT, hot_kT : temperatures, keV.
    cxb_index : photon index.
    abundance : metallicity of the APEC components (solar).

    """

    id = "SKY"

    def __init__(
        self,
        lhb=None,
        halo=None,
        cxb=None,
        hot=0.00,
        lhb_kT=0.099,
        halo_kT=0.225,
        hot_kT=0.70,
        cxb_index=1.46,
        abundance=1.00,
    ):
        self.units = {}
        self.description = {}
        if lhb is None:
            lhb = priors.loguniform(1e-8, 1e-4)
        if halo is None:
            halo = priors.loguniform(1e-8, 1e-4)
        if cxb is None:
            cxb = priors.loguniform(1e-9, 1e-5)
        values = dict(lhb=lhb, halo=halo, hot=hot, cxb=cxb)
        shapes = dict(lhb=lhb_kT, halo=halo_kT, hot=hot_kT, cxb=cxb_index)
        for name, (spectrum, _, shape, text) in COMPONENTS.items():
            unit = ("photons/keV/cm^2/s/arcmin^2 at 1 keV"
                    if spectrum == "powerlaw" else "APEC norm / arcmin^2")
            self._parameter(name, values[name], unit,
                            f"{text}: normalisation")
            kind = "temperature" if shape == "kT" else "photon index"
            self._parameter(f"{name}_{shape}", shapes[name],
                            "keV" if shape == "kT" else "",
                            f"{text}: {kind}")
        self._parameter("abundance", abundance, "Zsun",
                        "metallicity of the APEC components")

    def _parameter(self, name, value, units, description):
        self.units[name] = units
        self.description[name] = description
        setattr(self, name, value)

    @property
    def parameters(self):
        """The parameters and their current values or priors."""
        return {name: getattr(self, name) for name in self.units}

    @property
    def active(self):
        """The components that are on (norm not fixed at 0)."""
        out = []
        for name in COMPONENTS:
            value = getattr(self, name)
            if isinstance(value, (int, float)) and value == 0:
                continue
            out.append(name)
        return out

    def __repr__(self):
        body = ", ".join(f"{n}={_describe(v)}"
                         for n, v in self.parameters.items())
        return f"Sky({body})"
