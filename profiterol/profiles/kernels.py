"""Correlation kernels of `GaussianProcess`, in d = abs(ln r - ln r') / length.

Each kernel is a correlation (1 at d = 0) of the scaled distance, with
its own parameters, if any: they join those of the `GaussianProcess`
(named `<slot>_<name>`) and can be fixed, free or tied like any other.
The smoothness of the profile follows from the kernel: Matern-1/2 is
continuous but rough, Matern-3/2 once and Matern-5/2 twice
differentiable, the squared exponential infinitely so (and stiff); the
rational quadratic mixes length scales (alpha -> infinity: squared
exponential).
"""

import jax.numpy as jp
import numpy as np


class Kernel:
    """A correlation function of the scaled distance d >= 0."""

    name = "kernel"
    parameters = {}  # name: (default, description)

    def __call__(self, d, **pars):
        """Return the correlation at scaled distance d."""
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}()"


class Matern(Kernel):
    """Matern kernel of smoothness nu = 0.5, 1.5 or 2.5."""

    def __init__(self, nu=1.50):
        if nu not in (0.5, 1.5, 2.5):
            raise ValueError("nu must be 0.5, 1.5 or 2.5.")
        self.nu = float(nu)
        self.name = f"matern{int(2 * nu)}2"

    def __call__(self, d):
        """Return the correlation at scaled distance d."""
        if self.nu == 0.5:
            return jp.exp(-d)
        if self.nu == 1.5:
            a = np.sqrt(3.00) * d
            return (1.00 + a) * jp.exp(-a)
        a = np.sqrt(5.00) * d
        return (1.00 + a + a**2 / 3.00) * jp.exp(-a)

    def __repr__(self):
        return f"Matern(nu={self.nu:g})"


class Exponential(Matern):
    """Exponential kernel, exp(-d): Matern-1/2."""

    def __init__(self):
        super().__init__(0.5)


class SquaredExponential(Kernel):
    """Squared exponential (Gaussian) kernel, exp(-d^2 / 2)."""

    name = "se"

    def __call__(self, d):
        """Return the correlation at scaled distance d."""
        return jp.exp(-0.50 * d**2)


class RationalQuadratic(Kernel):
    """Rational quadratic kernel, (1 + d^2 / (2 alpha))^(-alpha).

    A mixture of squared exponentials over length scales; `alpha` (a
    parameter of the profile, default 1, fixed) sets how much the short
    scales weigh.
    """

    name = "rq"
    parameters = {"alpha": (1.00, "Scale mixing (rational quadratic)")}

    def __call__(self, d, alpha):
        """Return the correlation at scaled distance d."""
        return jp.power(1.00 + d**2 / (2.00 * alpha), -alpha)


KERNELS = {
    "matern12": lambda: Matern(0.5),
    "matern32": lambda: Matern(1.5),
    "matern52": lambda: Matern(2.5),
    "exponential": Exponential,
    "se": SquaredExponential,
    "rbf": SquaredExponential,
    "rq": RationalQuadratic,
}


def get(kernel):
    """Return a kernel from an instance or a name (see `KERNELS`)."""
    if isinstance(kernel, Kernel):
        return kernel
    if isinstance(kernel, str) and kernel.lower() in KERNELS:
        return KERNELS[kernel.lower()]()
    raise ValueError(
        f"Unknown kernel {kernel!r}: give a profiles.kernels.Kernel or one "
        f"of {', '.join(KERNELS)}."
    )
