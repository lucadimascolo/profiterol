"""Base class of the radial profiles."""

import numpy as np
import numpyro.distributions as dist

from ..priors import Function

# Units of each Cluster slot: the amplitude of a generic profile takes them
SLOT_UNITS = dict(
    density="cm^-3",
    temperature="keV",
    pressure="keV cm^-3",
    entropy="keV cm^2",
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
    units are those of the slot the profile is put in. `_needs` lists the
    quantities of the cluster the profile is a function of, besides r
    (e.g. `("ne",)` for a polytropic temperature): `profile` takes them
    as keyword arguments, from the other profiles of the cluster.
    """

    _kinds = None
    _needs = ()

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

    def _owners(self, prefix):
        """(profile, prefix) pairs holding the parameters, to name them."""
        return [(self, prefix)]

    def evaluate(self, r, pars, prefix, **needs):
        """Evaluate with the parameters named `<prefix><name>` in `pars`."""
        return self.profile(
            r, **{name: pars[prefix + name] for name in self.units}, **needs
        )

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

    # --- composition: profile + profile, profile * profile (or a number)
    def __add__(self, other):
        """Sum of two profiles (`profiles.composite.Sum`)."""
        from .composite import Sum

        return Sum(self, other)

    def __radd__(self, other):
        """Sum with a number on the left."""
        from .composite import Sum

        return Sum(other, self)

    def __mul__(self, other):
        """Product of two profiles (`profiles.composite.Product`)."""
        from .composite import Product

        return Product(self, other)

    def __rmul__(self, other):
        """Product with a number on the left."""
        from .composite import Product

        return Product(other, self)


class Parent(Profile):
    """A profile made of other profiles (`children`), plus its own parameters.

    Its own parameters are named `<slot>_<name>`; those of child `key`
    `<slot>_<key>_<name>` (nested parents add their keys). The children
    are bound to the slot and set up with it.
    """

    def __init__(self, children):
        super().__init__()
        children = dict(children)
        for key, child in children.items():
            if not isinstance(child, Profile):
                raise TypeError(
                    f"{key}: a profile is needed, not {type(child).__name__}."
                )
            if child._slot is not None:
                raise ValueError(
                    f"This {type(child).__name__} is already the "
                    f"{child._slot} of a cluster: build a new one."
                )
        if len({id(c) for c in children.values()}) < len(children):
            raise ValueError("The same profile object appears twice.")
        object.__setattr__(self, "children", children)
        kinds = [c._kinds for c in children.values() if c._kinds is not None]
        if kinds:
            common = set(kinds[0]).intersection(*kinds[1:])
            if not common:
                raise TypeError(
                    "The profiles are specific to different quantities: "
                    f"{', '.join(' / '.join(k) for k in kinds)}."
                )
            object.__setattr__(self, "_kinds", tuple(sorted(common)))
        needs = dict.fromkeys(q for c in children.values() for q in c._needs)
        object.__setattr__(self, "_needs", tuple(needs))

    def _check(self, slot):
        super()._check(slot)
        for child in self.children.values():
            child._check(slot)

    def _bind(self, slot):
        super()._bind(slot)
        for child in self.children.values():
            child._bind(slot)

    def _setup(self, cluster):
        for child in self.children.values():
            child._setup(cluster)

    def _owners(self, prefix):
        out = [(self, prefix)] if self.units else []
        for key, child in self.children.items():
            out += child._owners(f"{prefix}{key}_")
        return out

    def _child(self, key, r, pars, prefix, needs):
        child = self.children[key]
        return child.evaluate(r, pars, f"{prefix}{key}_",
                              **{q: needs[q] for q in child._needs})

    def __repr__(self):
        """Describe the profile, then its children, indented."""
        lines = [super().__repr__()]
        for key, child in self.children.items():
            text = repr(child).replace("\n", "\n    ")
            lines.append(f"  [{key}] {text}")
        return "\n".join(lines)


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
