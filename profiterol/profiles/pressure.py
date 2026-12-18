"""Profiles specific to the electron pressure [keV cm^-3]; radii in kpc.

Generic shapes (gNFW, Beta, ...) are in `profiles.generic`.
"""

import astropy.constants as const
import jax.numpy as jp
import numpy as np
from astropy import units as u

from .base import Profile


class Pressure(Profile):
    """Base class of the profiles specific to the electron pressure."""

    _kinds = ("pressure",)


# --- Self-similar pressure profiles (as eszee's SelfSimilar)
# -----------------------------------------------------------------------------
# Per family: P500 = n_e kT500 = 250 fb (mu / mue) G rho_c(z) M500 / R500
# (A10 eq. 5); m = M500 / (mpiv hr^hm Msun), hr = H0(model) / H0; P0 times
# hr^hp; norm "R500": P0 is the pressure at R500. Per flavor: P500 times
# m^ap E(z)^ep (1 + z)^zp, alpha, beta and gamma times m^xm E(z)^xe
# (1 + z)^xz (x = a, b, g); missing exponents are 0. P0, c500, gamma, alpha,
# beta: A10 eq. 12 and Table C.2, P13 Table 1, M14 Table 5, G17 Tables 2 and
# A1, G19 Table 3, M25 Table 2 (best fits), M23 Table 1, P21 Table 3, B17
# Table 2, H21 Table 3, S23 and B12 Table 3 of S23. The table is eszee's
# (config.spatial.SelfSimilar.families).
DEFAULT_FAMILY = "A10"
DEFAULT_FLAVOR = "upp"

# G17 P0 from A10's fb = 0.175 to the simulation's, and to P500 at H0 = 70.4
_G17 = 0.175 / (0.0456 / 0.272) * (70.0 / 70.4) ** (8 / 3)

FAMILIES = {
    "A10": dict(
        reference="Arnaud et al. 2010, A&A 517, A92",
        mu=0.59,
        mue=1.14,
        fb=0.175,
        mpiv=3.00e14,
        hm=-1.00,
        hp=-1.50,  # eq. 12 for upp, assumed for cc and md
        H0=70.00,
        flavors={
            "upp": dict(
                P0=8.403,
                c500=1.177,
                gamma=0.3081,
                alpha=1.0510,
                beta=5.4905,
                ap=0.12,
            ),
            "cc": dict(
                P0=3.249,
                c500=1.128,
                gamma=0.7736,
                alpha=1.2223,
                beta=5.4905,
                ap=0.12,
            ),
            "md": dict(
                P0=3.202,
                c500=1.083,
                gamma=0.3798,
                alpha=1.4063,
                beta=5.4905,
                ap=0.12,
            ),
        },
    ),
    "P13": dict(
        reference="Planck Collaboration Int. V 2013, A&A 550, A131",
        mu=0.59,
        mue=1.14,
        fb=0.175,
        mpiv=3.00e14,
        hm=-1.00,
        hp=0.00,
        H0=70.00,
        flavors={
            "upp": dict(
                P0=6.41,
                c500=1.81,
                gamma=0.31,
                alpha=1.33,
                beta=4.13,
                ap=0.12,
            ),
            "cc": dict(
                P0=11.82,
                c500=0.60,
                gamma=0.31,
                alpha=0.76,
                beta=6.58,
                ap=0.12,
            ),
            "ncc": dict(
                P0=4.72,
                c500=2.19,
                gamma=0.31,
                alpha=1.82,
                beta=3.62,
                ap=0.12,
            ),
        },
    ),
    # eq. 5-6: n_e kT over a gas P500 = n_g kT500 (mue = mu); their
    # kT500 is measured in 0.15-1 R500, here self-similar
    "M14": dict(
        reference=("McDonald et al. 2014, ApJ 794, 67 (lz: z < 0.6, hz: "
                   "z > 0.6)"),
        mu=0.59,
        mue=0.59,
        fb=0.14,
        mpiv=3.00e14,
        hm=-1.00,
        hp=0.00,
        H0=70.00,
        flavors={
            "upp-lz": dict(
                P0=4.33,
                c500=2.59,
                gamma=0.26,
                alpha=1.63,
                beta=3.30,
                ap=0.12,
            ),
            "cc-lz": dict(
                P0=3.39,
                c500=3.42,
                gamma=0.62,
                alpha=2.31,
                beta=2.61,
                ap=0.12,
            ),
            "ncc-lz": dict(
                P0=5.10,
                c500=0.88,
                gamma=0.00,
                alpha=1.23,
                beta=7.58,
                ap=0.12,
            ),
            "upp-hz": dict(
                P0=3.47,
                c500=2.59,
                gamma=0.15,
                alpha=2.27,
                beta=3.48,
                ap=0.12,
            ),
            "cc-hz": dict(
                P0=3.70,
                c500=2.80,
                gamma=0.21,
                alpha=2.30,
                beta=3.34,
                ap=0.12,
            ),
            "ncc-hz": dict(
                P0=3.91,
                c500=1.50,
                gamma=0.05,
                alpha=1.70,
                beta=5.74,
                ap=0.12,
            ),
        },
    ),
    # eq. 3-4: A10's 1.65e-3 P500 (fb 0.175) with no h, in a WMAP7
    # simulation; P0 rescaled to its fb and to P500 at H0 = 70.4 (_G17)
    "G17": dict(
        reference="Gupta et al. 2017, MNRAS 469, 3069",
        mu=0.59,
        mue=1.14,
        fb=0.0456 / 0.272,
        mpiv=3.00e14,
        hm=-1.00,
        hp=0.00,
        H0=70.40,
        norm="R500",
        flavors={
            # Table 2
            "mps": dict(
                P0=0.1701 * _G17,
                c500=1.21,
                gamma=0.37,
                alpha=1.23,
                beta=5.06,
                ap=0.0105,  # alpha_P
                ep=-0.121,  # c_P
            ),
            # e-GNFW, Appendix A, Table A1
            "ext": dict(
                P0=0.1716 * _G17,
                c500=1.270,
                gamma=0.502,
                alpha=1.33,
                beta=4.77,
                ap=-0.051,  # alpha_P
                ep=-0.321,  # c_P
                gm=-0.050,  # gamma_1
                ge=-0.71,  # gamma_2
                bm=0.056,  # beta_1
                be=0.254,  # beta_2
            ),
        },
    ),
    # X-COP: P500 eq. 9, 3.426e-3 (M500 / 1e15 h70^-1)^2/3 E^8/3
    # (fb 0.16, mu 0.6, mue 1.14); hydrostatic masses, z < 0.1
    "G19": dict(
        reference="Ghirardini et al. 2019, A&A 621, A41 (X-COP)",
        mu=0.60,
        mue=1.14,
        fb=0.16,
        mpiv=1.00e15,
        hm=-1.00,
        hp=0.00,
        H0=70.00,
        flavors={
            "all": dict(
                P0=5.68, c500=1.49, gamma=0.43, alpha=1.33, beta=4.40
            ),
            "cc": dict(
                P0=6.03, c500=1.68, gamma=0.51, alpha=1.33, beta=4.37
            ),
            "ncc": dict(
                P0=7.96, c500=1.79, gamma=0.29, alpha=1.33, beta=4.05
            ),
        },
    ),
    # CHEX-MATE: P500 eq. 3, A10's with (M500 / 3e14 Msun)^delta,
    # ap = delta - 2/3; best fits (in brackets), not the means
    "M25": dict(
        reference="Munoz-Echeverria et al. 2025, A&A 704, A302 (CHEX-MATE)",
        mu=0.59,
        mue=1.14,
        fb=0.175,
        mpiv=3.00e14,
        hm=0.00,
        hp=0.00,
        H0=70.00,
        flavors={
            "ss": dict(
                P0=11.40, c500=1.69, gamma=0.31, alpha=0.94, beta=4.54
            ),
            "a10": dict(
                P0=25.63,
                c500=1.21,
                gamma=0.04,
                alpha=0.76,
                beta=5.46,
                ap=0.12,
            ),
            "free": dict(
                P0=5.55,
                c500=1.68,
                gamma=0.38,
                alpha=1.07,
                beta=4.47,
                ap=0.85 - 2 / 3,
            ),
        },
    ),
    # SPT + Planck stacks: eq. 2 writes P500 = (mu / mue) 1.65e-3
    # (0.52 A10); their profiles, as P13's at R500 (p(1) 0.20 vs
    # 0.19), take A10's; M < 3.6e14 (beta = 83) left out
    "M23": dict(
        reference=("Melin & Pratt 2023, A&A 678, A197 (lz: z < 0.6, hz: "
                   "z > 0.6, hm: M500 > 3.6e14)"),
        mu=0.59,
        mue=1.14,
        fb=0.175,
        mpiv=3.00e14,
        hm=-1.00,
        hp=0.00,
        H0=70.00,
        flavors={
            "all": dict(
                P0=10**0.23,
                c500=0.61,
                gamma=0.71,
                alpha=1.05,
                beta=6.32,
                ap=0.12,
            ),
            "lz": dict(
                P0=10**0.59,
                c500=1.07,
                gamma=0.55,
                alpha=1.05,
                beta=4.90,
                ap=0.12,
            ),
            "hz": dict(
                P0=10**1.11,
                c500=1.46,
                gamma=0.19,
                alpha=1.05,
                beta=5.06,
                ap=0.12,
            ),
            "hm": dict(
                P0=10**0.45,
                c500=0.82,
                gamma=0.62,
                alpha=1.05,
                beta=5.55,
                ap=0.12,
            ),
        },
    ),
    # PACT (Planck + ACT): P500 f(M) as P13; set P7
    "P21": dict(
        reference="Pointecouteau et al. 2021, A&A 651, A73 (PACT)",
        mu=0.59,
        mue=1.14,
        fb=0.175,
        mpiv=3.00e14,
        hm=-1.00,
        hp=0.00,
        H0=70.00,
        flavors={
            "upp": dict(
                P0=3.36,
                c500=1.18,
                gamma=0.31,
                alpha=1.08,
                beta=4.30,
                ap=0.12,
            ),
        },
    ),
    # Planck + X-ray stacks: fit to P / P500 (eq. 6), without f(M)
    "B17": dict(
        reference=("Bourdin et al. 2017, ApJ 843, 72 (lz: z < 0.5, hz: "
                   "z > 0.5)"),
        mu=0.59,
        mue=1.14,
        fb=0.175,
        mpiv=3.00e14,
        hm=-1.00,
        hp=0.00,
        H0=70.00,
        flavors={
            "lz": dict(
                P0=5.25, c500=1.18, gamma=0.31, alpha=1.27, beta=5.41
            ),
            "hz": dict(
                P0=6.23, c500=1.11, gamma=0.31, alpha=1.12, beta=5.36
            ),
        },
    ),
    # REXCESS with hydrostatic masses debiased on TNG (eq. 22, no
    # f(M)): for true M500
    "H21": dict(
        reference="He et al. 2021, ApJ 908, 91 (masses debiased on TNG)",
        mu=0.59,
        mue=1.14,
        fb=0.175,
        mpiv=3.00e14,
        hm=-1.00,
        hp=0.00,
        H0=70.00,
        flavors={
            "pm": dict(
                P0=5.048,
                c500=1.217,
                gamma=0.433,
                alpha=1.192,
                beta=5.490,
            ),
        },
    ),
    # P500 eq. 1, 3.68e-3 (M500 / 1e15 Msun)^2/3 E^8/3 (A10's);
    # log10 A = log10 A0 + a_m log10(M500 / 1e15) + a_z log10(1 + z)
    # for P0, alpha, beta (eq. 5), c500 = 1.4 and gamma = 0.3 fixed;
    # 0.05 < z < 0.6, 4e14 < M500 < 3e15
    "S23": dict(
        reference="Sayers et al. 2023, ApJ 944, 221",
        mu=0.59,
        mue=1.14,
        fb=0.175,
        mpiv=1.00e15,
        hm=-1.00,
        hp=0.00,
        H0=70.00,
        flavors={
            "obs": dict(
                P0=10**0.74,
                c500=1.4,
                gamma=0.3,
                alpha=10**0.12,
                beta=10**0.74,
                ap=-0.27,
                zp=2.10,
                am=0.12,
                az=-0.41,
                bm=0.15,
                bz=0.02,
            ),
        },
    ),
    # B12 "AGN feedback, Delta = 500" (their Table 1 and eq. 10),
    # refit by S23 in its form (S23 Table 3)
    "B12": dict(
        reference=("Battaglia et al. 2012, ApJ 758, 75 (refit by Sayers "
                   "et al. 2023)"),
        mu=0.59,
        mue=1.14,
        fb=0.175,
        mpiv=1.00e15,
        hm=-1.00,
        hp=0.00,
        H0=70.00,
        flavors={
            "agn": dict(
                P0=10**1.16,
                c500=1.4,
                gamma=0.3,
                alpha=10**-0.05,
                beta=10**0.73,
                ap=0.27,
                zp=-1.50,
                am=-0.05,
                az=0.50,
                bm=0.08,
                bz=0.25,
            ),
        },
    ),
}


# G, keV cm^-3 kpc^4 Msun^-2: G rho_c M500 / R500 in keV cm^-3
_G = const.G.to(u.keV / u.cm**3 * u.kpc**4 / u.Msun**2).value


class SelfSimilar(Pressure):
    """gNFW pressure profile of a cluster of mass M500, from a family.

    Pe(r) = P0 P500 p(c500 r / R500), with p the gNFW shape
    1 / {x^gamma [1 + x^alpha]^((beta - gamma) / alpha)},
    R500 = [3 M500 / (4 pi 500 rho_c(z))]^(1/3), and P500 and its scaling
    with mass and redshift those of a published family and flavor
    (`SelfSimilar.zoo()` lists them; default Arnaud et al. 2010, "upp").
    The family's values are the defaults of `p0`, `c500`, `alpha`, `beta`
    and `gamma`, which can be given as numbers, priors or ties like any
    parameter; the mass and redshift dependences of P500 and of the slopes
    (exponents ap, ep, zp, am, ..., gz of the table) stay those of the
    flavor. z and the cosmology are those of the Cluster the profile is put
    in; `m500` is in Msun.

    Parameters
    ----------
    m500 : mass within R500, Msun.
    family, flavor : str
        A family of `FAMILIES` and one of its flavors.
    p0, c500, alpha, beta, gamma : optional
        Override the family's values.

    """

    @classmethod
    def zoo(cls):
        """Print the families and flavors, their parameters and references."""
        for family, entry in FAMILIES.items():
            print(f"{family}  {entry['reference']}")
            flavors = entry["flavors"]
            keys = list(dict.fromkeys(k for v in flavors.values() for k in v))
            print(f"       {'flavor':8s}" + "".join(f"{k:>8s}" for k in keys))
            for flavor, v in flavors.items():
                print(f"       {flavor:8s}" + "".join(
                    f"{v[k]:8.5g}" if k in v else 8 * " " for k in keys))

    def __init__(self, m500=None, family=None, flavor=None, p0=None,
                 c500=None, alpha=None, beta=None, gamma=None):
        family = DEFAULT_FAMILY if family is None else family
        if family not in FAMILIES:
            raise ValueError(
                f"Unknown family {family!r}: see SelfSimilar.zoo()."
            )
        if flavor is None:
            flavors = FAMILIES[family]["flavors"]
            flavor = DEFAULT_FLAVOR if DEFAULT_FLAVOR in flavors else next(
                iter(flavors))
        if flavor not in FAMILIES[family]["flavors"]:
            raise ValueError(
                f"Unknown flavor {flavor!r} for {family}: see "
                "SelfSimilar.zoo()."
            )
        super().__init__()
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "flavor", flavor)
        object.__setattr__(self, "_scaling", FAMILIES[family])
        values = FAMILIES[family]["flavors"][flavor]
        object.__setattr__(self, "_values", values)

        def pick(given, key):
            return values[key] if given is None else given

        self._parameter("m500", m500, "Msun", "Mass within R500")
        self._parameter("p0", pick(p0, "P0"), "",
                        "Normalisation, in units of P500")
        self._parameter("c500", pick(c500, "c500"), "",
                        "Concentration, R500 / rs")
        self._parameter("alpha", pick(alpha, "alpha"), "",
                        "Intermediate slope")
        self._parameter("beta", pick(beta, "beta"), "", "Outer slope")
        self._parameter("gamma", pick(gamma, "gamma"), "", "Inner slope")
        self._done()

    def _setup(self, cluster):
        cosmo, z = cluster.cosmology, cluster.z
        rho = cosmo.critical_density(z).to_value(u.Msun / u.kpc**3)
        object.__setattr__(self, "_rho_c", float(rho))
        object.__setattr__(self, "_z", float(z))
        object.__setattr__(self, "_ez", float(cosmo.efunc(z)))
        object.__setattr__(self, "_hr", float(cosmo.H0.value)
                           / self._scaling["H0"])

    def _check_setup(self):
        if not hasattr(self, "_rho_c"):
            raise RuntimeError("Put the profile in a Cluster first.")

    def r500(self, m500):
        """R500 in kpc for M500 in Msun (at the cluster's z)."""
        self._check_setup()
        return jp.cbrt(3.0 * m500 / (4.0 * np.pi * 500.0 * self._rho_c))

    def p500(self, m500):
        """P500 in keV cm^-3, with the flavor's mass and z dependence."""
        self._check_setup()
        f, v = self._scaling, self._values
        p500 = (250.0 * f["fb"] * f["mu"] / f["mue"] * _G * self._rho_c
                * m500 / self.r500(m500))
        m = self._mass(m500)
        return (p500 * m ** v.get("ap", 0.0) * self._ez ** v.get("ep", 0.0)
                * (1.0 + self._z) ** v.get("zp", 0.0))

    def _mass(self, m500):
        f = self._scaling
        return m500 / (f["mpiv"] * self._hr ** f.get("hm", 0.0))

    def _slopes(self, m500, alpha, beta, gamma):
        """Return the slopes with the flavor's mass and z dependence."""
        v, m = self._values, self._mass(m500)
        return tuple(
            x * m ** v.get(f"{k}m", 0.0) * self._ez ** v.get(f"{k}e", 0.0)
            * (1.0 + self._z) ** v.get(f"{k}z", 0.0)
            for x, k in ((alpha, "a"), (beta, "b"), (gamma, "g"))
        )

    def profile(self, r, m500, p0, c500, alpha, beta, gamma):
        """Evaluate the profile at radii r [kpc]."""
        alpha, beta, gamma = self._slopes(m500, alpha, beta, gamma)
        p0 = p0 * self._hr ** self._scaling.get("hp", 0.0)
        if self._scaling.get("norm", "centre") == "R500":
            # p0 is the pressure at R500: divide by the shape there
            p0 = p0 * c500**gamma * (1.0 + c500**alpha) ** (
                (beta - gamma) / alpha)
        x = c500 * r / self.r500(m500)
        shape = 1.0 / (jp.power(x, gamma)
                       * jp.power(1.0 + x**alpha, (beta - gamma) / alpha))
        return p0 * self.p500(m500) * shape

    def __repr__(self):
        """Summary, with the family and flavor on the first line."""
        first, *rest = super().__repr__().split("\n")
        reference = self._scaling["reference"]
        first += f", {self.family} {self.flavor} ({reference})"
        return "\n".join([first] + rest)


# --- Polytropic
# -----------------------------------------------------------------------------
class Polytropic(Pressure):
    """Polytropic gas, Pe = P0 (ne / n0)^gamma: the pressure a function of ne.

    The density must be given by a profile of its own. P0 is the
    pressure at the reference density `n0` [cm^-3], fixed by default
    (1e-3); `gamma` = 1 is isothermal, 5/3 adiabatic (constant entropy).
    """

    _needs = ("ne",)

    def __init__(self, P0=None, gamma=None, n0=1e-3):
        super().__init__()
        self._parameter("P0", P0, "keV cm^-3", "Pressure at n0")
        self._parameter("gamma", gamma, "", "Polytropic index")
        self._parameter("n0", n0, "cm^-3", "Reference density")
        self._done()

    def profile(self, r, P0, gamma, n0, ne):
        """Evaluate the profile at radii r [kpc], for the density ne."""
        return P0 * jp.power(ne / n0, gamma)
