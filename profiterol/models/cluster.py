"""The 3D thermodynamic model of a galaxy cluster."""

import jax.numpy as jp
import numpyro.distributions as dist

from .. import cosmology as _cosmology
from ..priors import Function
from ..profiles.base import Profile
from ..profiles.generic import Constant

_THERMO = ("density", "temperature", "pressure", "entropy")
_KEYS = dict(density="ne", temperature="Te", pressure="Pe", entropy="K")
_SLOTS = _THERMO + ("metallicity", "clumping")


class Cluster:
    """A spherical cluster: thermodynamic profiles as functions of r [kpc].

    Exactly two of `density`, `temperature`, `pressure` and `entropy` are
    given; the other two follow from the ideal gas law for the electrons,
    Pe = ne kTe, and the definition of the entropy, K = kTe ne^(-2/3).
    Giving more over-determines the gas, giving fewer under-determines
    it: both raise a ValueError. A profile can also be a function of
    another quantity (e.g. a polytropic temperature of the density,
    `profiles.temperature.Polytropic`): that quantity must then be given
    by a profile of its own. `metallicity` defaults
    to a flat 0.3 solar; a number, a prior or a tie in its place is a
    uniform metallicity (`Constant(norm=...)`), e.g.
    `metallicity=priors.uniform(0.1, 0.6)`.

    `clumping` is the clumping factor C = <ne^2> / <ne>^2 of the gas
    (`profiles.clumping`); by default there is none (C = 1), and a
    number, a prior or a tie is a uniform C. The density profile is then
    the mean density <ne>, which sets the pressure and the entropy, while
    the X-ray emission goes as C ne^2. X-ray data alone cannot tell C from
    ne: a free C needs a prior or data linear in ne (the SZ effect).

    The redshift `z` is fixed: the observations precompute their geometry
    from it, with `cosmology` (an astropy Cosmology or the name of one;
    default flat LambdaCDM, H0 = 70, Om0 = 0.3). The centre is not part of
    the model: it is a property of the data (`Data(center=...)`).

    The parameters are named `<slot>_<name>`, e.g. `density_rc`. A
    parameter holding a number is fixed, a prior is free and a
    `priors.Function` is tied.
    """

    def __init__(
        self,
        z,
        density=None,
        temperature=None,
        pressure=None,
        entropy=None,
        metallicity=None,
        clumping=None,
        cosmology=None,
    ):
        if not isinstance(z, (int, float)) or z <= 0.00:
            raise ValueError(f"z must be a positive number (z={z!r}).")
        self.z = float(z)
        self.cosmology = _cosmology.get(cosmology)

        if metallicity is None:
            metallicity = Constant(norm=0.30)
        elif isinstance(metallicity, (int, float, dist.Distribution,
                                      Function)):
            metallicity = Constant(norm=metallicity)
        if isinstance(clumping, (int, float, dist.Distribution, Function)):
            clumping = Constant(norm=clumping)
        given = dict(
            density=density,
            temperature=temperature,
            pressure=pressure,
            entropy=entropy,
            metallicity=metallicity,
            clumping=clumping,
        )
        for slot, comp in given.items():
            if comp is None:
                continue
            if not isinstance(comp, Profile):
                raise TypeError(
                    f"{slot} must be a profile, not "
                    f"{type(comp).__name__}."
                )
            comp._check(slot)

        comps = [c for c in given.values() if c is not None]
        if len({id(c) for c in comps}) < len(comps):
            raise ValueError(
                "The same profile object fills two slots: give each slot "
                "its own profile."
            )

        thermo = [s for s in _THERMO if given[s] is not None]
        if len(thermo) > 2:
            raise ValueError(
                f"{', '.join(thermo)} are all given: the gas is "
                "over-determined (Pe = ne kTe, K = kTe ne^(-2/3)). Give "
                "exactly two of density, temperature, pressure and entropy."
            )
        if len(thermo) < 2:
            raise ValueError(
                f"Only {', '.join(thermo) or 'none'} of density, "
                "temperature, pressure and entropy given: give exactly two."
            )
        direct = {_KEYS[s] for s in thermo if not given[s]._needs}
        for slot in _SLOTS:
            comp = given[slot]
            if comp is None:
                continue
            missing = [q for q in comp._needs if q not in direct]
            if missing:
                raise ValueError(
                    f"The {slot} profile {type(comp).__name__} is a "
                    f"function of {', '.join(missing)}: give it with a "
                    "profile of its own (not derived, nor a function of "
                    "another quantity)."
                )

        for slot, comp in given.items():
            if comp is not None:
                comp._bind(slot)
                comp._setup(self)
        self.density = density
        self.temperature = temperature
        self.pressure = pressure
        self.entropy = entropy
        self.metallicity = metallicity
        self.clumping = clumping
        self.derived = tuple(s for s in _THERMO if given[s] is None)

    @property
    def profiles(self):
        """The given profiles, by slot."""
        return {
            s: getattr(self, s)
            for s in _SLOTS
            if getattr(self, s) is not None
        }

    @property
    def owners(self):
        """(profile, prefix) pairs, to name the parameters."""
        return [
            owner
            for slot, comp in self.profiles.items()
            for owner in comp._owners(f"{slot}_")
        ]

    @property
    def priors(self):
        """Every parameter of the model: value, prior or tie, by name."""
        return {
            prefix + name: getattr(comp, name)
            for comp, prefix in self.owners
            for name in comp.units
        }

    def __repr__(self):
        """Summary of the cluster and its profiles."""
        name = getattr(self.cosmology, "name", None) or "custom cosmology"
        lines = [
            f"Cluster at z = {self.z:g} ({name}), "
            f"{' and '.join(self.derived)} derived (Pe = ne kTe, "
            "K = kTe ne^(-2/3))"
        ]
        for comp in self.profiles.values():
            lines.append(repr(comp))
        return "\n".join(lines)

    def _evaluate(self, slot, r, pars, **needs):
        comp = getattr(self, slot)
        return comp.evaluate(r, pars, f"{slot}_",
                             **{q: needs[q] for q in comp._needs})

    def thermo(self, r, pars):
        """Thermodynamic profiles at radii r [kpc].

        `pars` is the dictionary of all the parameters, from
        `Fitter.extract`. Returns ne [cm^-3], Te [keV], Pe [keV cm^-3],
        Z [solar], the entropy K = Te ne^(-2/3) [keV cm^2], the clumping
        factor C and the density seen in X-rays, ne_x = sqrt(C) ne
        [cm^-3]. ne is the mean density.
        """
        r = jp.asarray(r)
        given = [s for s in _THERMO if getattr(self, s) is not None]
        out = {}
        # the profiles of r alone first, then those of other quantities
        for slot in sorted(given, key=lambda s: bool(
                getattr(self, s)._needs)):
            out[_KEYS[slot]] = self._evaluate(slot, r, pars, **out)
        ne, te, pe, k = (out.get(q) for q in ("ne", "Te", "Pe", "K"))
        if ne is None:
            if te is not None:
                ne = pe / te if pe is not None else jp.power(te / k, 1.50)
            else:
                ne = jp.power(pe / k, 0.60)
        if te is None:
            te = pe / ne if pe is not None else k * jp.power(ne, 2 / 3)
        out["ne"], out["Te"] = ne, te
        out["Pe"] = ne * te if pe is None else pe
        out["K"] = te * jp.power(ne, -2.00 / 3.00) if k is None else k
        out["Z"] = self._evaluate("metallicity", r, pars, **out)
        if self.clumping is None:
            out["C"] = jp.ones_like(out["ne"])
        else:
            out["C"] = self._evaluate("clumping", r, pars, **out)
        out["ne_x"] = jp.sqrt(out["C"]) * out["ne"]
        return out
