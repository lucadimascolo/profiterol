"""Profiles specific to the electron density [cm^-3]; radii in kpc.

Generic shapes (Beta, gNFW, ...) are in `profiles.generic`.
"""

import jax.numpy as jp
import numpy as np
import numpyro.distributions as dist

from ..priors import Function, Ordered, ordered
from .base import Profile


class Density(Profile):
    """Base class of the profiles specific to the electron density."""

    _kinds = ("density",)


# --- Multiple beta models
# -----------------------------------------------------------------------------
class MultiBeta(Density):
    """Any number of beta models, adding up in density or in ne^2.

    With mode="linear" (default) the profile is::

        ne = sum_i ne0_i [1 + (r / rc_i)^2]^(-3 beta_i / 2)

    the density of gas of n components (the X-ray emission goes as the
    square of the total, cross terms included). With mode="quadrature"
    the components add in emission measure, as in the published double
    beta model (and the second core of `Vikhlinin06`)::

        ne^2 = sum_i ne0_i^2 [1 + (r / rc_i)^2]^(-3 beta_i)

    The same option as `composite.Sum(mode=)`.

    with `n` components. Each of `ne0`, `rc` and `beta` takes one value
    per component: an array, an array-valued prior, or a single prior,
    which is that of each component (independent draws). A single number
    is the same fixed value for all. A parameter listed in `common` (ne0
    or beta) is instead one value shared by all the components, e.g.
    `common=("beta",)` with `beta=priors.uniform(0.3, 1.5)` for one free
    slope.

    The components are interchangeable, so the core radii are kept in
    increasing order: `rc` takes one prior, the same for every radius
    (a scalar prior, or an array-valued one with equal entries), and the
    radii are drawn from it and sorted (`priors.ordered`). This removes
    the n! copies of each mode that relabelling the components would
    make; component k is the one with the k-th smallest radius, and `ne0`
    and `beta` follow that labelling (they need no ordering). Components
    known apart, each with its own prior, are a combination instead:
    `composite.Sum(Beta(...), Beta(...), mode=...)` (or `+` for linear).
    """

    def __init__(self, n, ne0=None, rc=None, beta=2.0 / 3.0, common=(),
                 mode="linear"):
        from .composite import _check_mode

        super().__init__()
        object.__setattr__(self, "mode", _check_mode(mode))
        if int(n) != n or n < 1:
            raise ValueError(f"n must be a positive integer (n={n}).")
        common = (common,) if isinstance(common, str) else tuple(common)
        bad = set(common) - {"ne0", "beta"}
        if bad:
            raise ValueError(
                f"common: only ne0 and beta can be shared, not "
                f"{', '.join(sorted(bad))} (the core radii are ordered)."
            )
        object.__setattr__(self, "n", int(n))
        object.__setattr__(self, "common", common)
        self._parameter("ne0", None, "cm^-3", "Central densities")
        self._parameter("rc", None, "kpc", "Core radii (increasing)")
        self._parameter("beta", None, "", "Slopes")
        for name, value in dict(ne0=ne0, rc=rc, beta=beta).items():
            object.__setattr__(self, name, self._value(name, value))
        self._done()

    def __setattr__(self, name, value):
        """Set a parameter: one value per component (see the class)."""
        if getattr(self, "_initialized", False) and name in self.units:
            value = self._value(name, value)
        super().__setattr__(name, value)

    def _value(self, name, value):
        """Check a value, and make its prior one per component."""
        if name in self.common:
            if _size(value) not in (None, 1):
                raise ValueError(
                    f"{name} is common to the components: give one value."
                )
            return value
        if isinstance(value, dist.Distribution) and self.n > 1:
            if name == "rc":
                if isinstance(value, Ordered):
                    if value.size != self.n:
                        raise ValueError(
                            f"rc: {value.size} values for {self.n} "
                            "component(s).")
                    return value
                size = self.n if not value.batch_shape else None
                value = ordered(value, size)
            elif not value.batch_shape:
                value = value.expand((self.n,))
        _check_size(value, self.n, name)
        return value

    def profile(self, r, ne0, rc, beta):
        """Evaluate the profile at radii r [kpc]."""
        shape = (self.n,) + (1,) * jp.ndim(r)
        ne0, rc, beta = (jp.broadcast_to(jp.asarray(v, dtype=float),
                                         (self.n,)).reshape(shape)
                         for v in (ne0, rc, beta))
        ne = ne0 * jp.power(1.00 + (r / rc) ** 2, -1.50 * beta)
        if self.mode == "quadrature":
            return jp.sqrt(jp.sum(ne**2, axis=0))
        return jp.sum(ne, axis=0)


def _size(value):
    """Return the number of entries of a value or prior (None: unset, tie)."""
    if value is None or isinstance(value, Function):
        return None  # unset, or a tie: its shape shows when evaluated
    if isinstance(value, dist.Distribution):
        return int(np.prod(value.shape()))
    return int(np.size(value))


def _check_size(value, n, name):
    """Raise unless `value` has 1 or n entries (number, array or prior)."""
    size = _size(value)
    if size not in (None, 1, n):
        raise ValueError(
            f"{name}: {size} values for {n} component(s): give one, or "
            f"one per component."
        )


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
