"""Profiles made by combining others: `a + b`, `a * b`, `Sum(a, b, mode=)`.

A sum adds its parts linearly (`a + b`, `Sum(a, b)`) or in quadrature,
sqrt(a^2 + b^2 + ...) (`Sum(a, b, mode="quadrature")`, e.g. densities
whose emission measures add, as in the published two-core models). A
number in a sum or product is a fixed `Constant`. The parts are named
by their position: in `density=Beta(...) + Beta(...)` the parameters are
`density_0_norm`, `density_0_rc`, ..., `density_1_beta`. Nested sums
and products are flattened. In a product only the first profile (not a
number) keeps the units of the slot: the others are dimensionless
factors.
"""

import numbers

import jax.numpy as jp
import numpyro.distributions as dist

from ..priors import Function
from .base import Parent, Profile


def _as_profile(part):
    if isinstance(part, Profile):
        return part
    if isinstance(part, (numbers.Real, dist.Distribution, Function)):
        from .generic import Constant

        const = Constant(norm=part)
        object.__setattr__(const, "_from_number", True)
        return const
    raise TypeError(
        f"Cannot combine a profile with a {type(part).__name__}."
    )


MODES = ("linear", "quadrature")


def _check_mode(mode):
    if mode not in MODES:
        raise ValueError(
            f"Unknown mode {mode!r}: use one of {', '.join(MODES)}."
        )
    return mode


def _combine(values, mode):
    """Add values linearly or in quadrature."""
    if mode == "linear":
        return sum(values)
    return jp.sqrt(sum(v**2 for v in values))


class _Combination(Parent):
    mode = None

    def __init__(self, *parts):
        if len(parts) < 2:
            raise ValueError("Combine at least two profiles.")
        flat = []
        for part in map(_as_profile, parts):
            # (a + b) + c -> a + b + c, for the same operation only
            if type(part) is type(self) and part.mode == self.mode:
                flat += list(part.children.values())
            else:
                flat.append(part)
        super().__init__({str(i): part for i, part in enumerate(flat)})
        self._done()

    def _values(self, r, pars, prefix, needs):
        return [self._child(key, r, pars, prefix, needs)
                for key in self.children]


class Sum(_Combination):
    """Sum of profiles: `Sum(a, b, ...)` or `a + b`, or in quadrature.

    mode : "linear" (default; also `a + b`) adds the parts; "quadrature"
    adds their squares and takes the root, sqrt(a^2 + b^2 + ...): e.g.
    two densities whose emission measures add (the published double beta
    model). The same option as `density.MultiBeta(mode=)`.
    """

    def __init__(self, *parts, mode="linear"):
        object.__setattr__(self, "mode", _check_mode(mode))
        super().__init__(*parts)

    def evaluate(self, r, pars, prefix, **needs):
        """Evaluate the sum of the parts."""
        return _combine(self._values(r, pars, prefix, needs), self.mode)


class Product(_Combination):
    """Product of profiles, e.g. `gNFW(...) * Beta(norm=1.0, ...)`.

    The first profile that is not a number carries the units of the
    slot; the others are dimensionless factors.
    """

    def _bind(self, slot):
        Profile._bind(self, slot)
        parts = list(self.children.values())
        carrier = next((p for p in parts
                        if not getattr(p, "_from_number", False)), parts[0])
        carrier._bind(slot)
        for part in parts:
            if part is carrier:
                continue
            part._check(slot)
            object.__setattr__(part, "_slot", slot)
            for name in part._amplitude:
                part.units[name] = ""

    def evaluate(self, r, pars, prefix, **needs):
        """Evaluate the product of the parts."""
        out = jp.ones_like(jp.asarray(r, dtype=float))
        for value in self._values(r, pars, prefix, needs):
            out = out * value
        return out
