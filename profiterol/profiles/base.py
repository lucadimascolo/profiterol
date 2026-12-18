"""Base class of the radial profiles."""

import numpy as np
import numpyro.distributions as dist

from ..priors import Function

# Units of each Cluster slot: the amplitude of a generic profile takes them
SLOT_UNITS = dict(
    density="cm^-3",
    temperature="keV",
    pressure="keV cm^-3",
    metallicity="Zsun",
    clumping="",
)


class Profile:
    """A radial profile, r in kpc.

    Subclasses declare their parameters with `_parameter` and implement
    `profile(r, **pars)` as a pure JAX function of them. Each parameter
    holds a number or an array (fixed), a prior (free, possibly
    array-valued), a `priors.Function` (tied) or `None` (unset:
    `Model` refuses it).

    `_kinds` lists the `Cluster` slots the profile can fill; `None` means
    any. A parameter declared with `units=None` is the amplitude: its
    units are those of the slot the profile is put in.
    """

    _kinds = None

    def __init__(self):
        object.__setattr__(self, "_initialized", False)
        object.__setattr__(self, "_slot", None)
        self.units = {}
        self.description = {}
        self._amplitude = []

    def _parameter(self, name, value, units, description):
        if units is None:
            self._amplitude.append(name)
        self.units[name] = units
        self.description[name] = description
        object.__setattr__(self, name, value)

    def _done(self):
        object.__setattr__(self, "_initialized", True)

    def _check(self, slot):
        """Raise if the profile cannot fill the Cluster slot."""
        if self._kinds is not None and slot not in self._kinds:
            raise TypeError(
                f"{type(self).__name__} is a {' / '.join(self._kinds)} "
                f"profile and cannot be used as {slot}."
            )
        if self._slot is not None:
            raise ValueError(
                f"This {type(self).__name__} is already the {self._slot} of "
                "a cluster: build a new one (use priors.boundto to share "
                "parameters)."
            )

    def _bind(self, slot):
        """Attach to a Cluster slot: set the units of the amplitude."""
        self._check(slot)
        object.__setattr__(self, "_slot", slot)
        for name in self._amplitude:
            self.units[name] = SLOT_UNITS[slot]

    def _setup(self, cluster):
        """Take what the profile needs from its Cluster (z, cosmology)."""

    def __setattr__(self, name, value):
        """Set a parameter; refuse unknown public attributes after init."""
        if (
            self._initialized
            and not name.startswith("_")
            and name not in self.units
        ):
            raise AttributeError(
                f"{type(self).__name__} has no parameter '{name}'. "
                f"Parameters: {', '.join(self.units)}."
            )
        object.__setattr__(self, name, value)

    def __repr__(self):
        """One line per parameter with its state."""
        slot = self._slot or "unassigned"
        lines = [f"{type(self).__name__} ({slot})"]
        width = max((len(k) for k in self.units), default=0)
        for name, units in self.units.items():
            units = "slot units" if units is None else units or "-"
            lines.append(
                f"  {name:{width}s} [{units}] "
                f"{_describe(getattr(self, name))}: {self.description[name]}"
            )
        return "\n".join(lines)

    def profile(self, r, **pars):
        """Evaluate the profile at radii r [kpc]."""
        raise NotImplementedError


def _describe(value):
    """Short description of a parameter value."""
    if value is None:
        return "unset"
    if isinstance(value, dist.Distribution):
        shape = value.shape()
        size = f", shape {shape}" if shape else ""
        return f"free ({type(value).__name__}{size})"
    if isinstance(value, Function) or callable(value):
        return "tied"
    value = np.asarray(value)
    if value.ndim:
        return f"fixed, array of shape {value.shape}"
    return f"fixed = {float(value):.6g}"
