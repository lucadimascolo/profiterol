"""Generic radial shapes, usable for any thermodynamic quantity.

The amplitude `norm` takes the units of the Cluster slot the profile is
put in (cm^-3 for density, keV for temperature, keV cm^-3 for pressure,
solar for metallicity). Radii are in kpc.
"""

import jax.numpy as jp
import numpy as np
from jax.scipy.linalg import solve_triangular

from .base import Parent, Profile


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


def _nodes(radii):
    x = np.log(np.asarray(radii, dtype=float))
    if x.ndim != 1 or x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("radii must be > 0, increasing, at least two.")
    return x


# --- Cubic spline
# -----------------------------------------------------------------------------
class Spline(Profile):
    """Natural cubic spline in log-log through free values at fixed radii.

    As `Piecewise`, but smooth (continuous slope and curvature). `radii`
    [kpc] are fixed (at least two, increasing); `values` takes one value
    per node, e.g. `priors.loguniform(1e-4, 1e-1, shape=len(radii))`.
    Beyond the end nodes the profile continues as a power law with the
    end slope (`extrapolate="linear"`, in log-log: the natural spline has
    no curvature there), or stays flat (`"flat"`).
    """

    def __init__(self, radii, values=None, extrapolate="linear"):
        super().__init__()
        if extrapolate not in ("linear", "flat"):
            raise ValueError("extrapolate must be 'linear' or 'flat'.")
        x = _nodes(radii)
        h = np.diff(x)
        n = x.size
        # natural spline: M = B y, the second derivatives at the nodes
        A = np.zeros((n, n))
        D = np.zeros((n, n))
        A[0, 0] = A[-1, -1] = 1.00
        for i in range(1, n - 1):
            A[i, i - 1], A[i, i], A[i, i + 1] = (
                h[i - 1], 2.00 * (h[i - 1] + h[i]), h[i])
            D[i, i - 1] = 6.00 / h[i - 1]
            D[i, i] = -6.00 / h[i - 1] - 6.00 / h[i]
            D[i, i + 1] = 6.00 / h[i]
        object.__setattr__(self, "radii", np.exp(x))
        object.__setattr__(self, "extrapolate", extrapolate)
        object.__setattr__(self, "_x", jp.asarray(x))
        object.__setattr__(self, "_h", jp.asarray(h))
        object.__setattr__(self, "_B", jp.asarray(np.linalg.solve(A, D)))
        self._parameter("values", values, None, "Values at the nodes")
        self._done()

    def profile(self, r, values):
        """Evaluate the profile at radii r [kpc]."""
        x, h = self._x, self._h
        y = jp.log(values)
        m = self._B @ y
        t = jp.log(r)
        i = jp.clip(jp.searchsorted(x, t) - 1, 0, x.size - 2)
        a, b = x[i + 1] - t, t - x[i]
        hi = h[i]
        inner = (m[i] * a**3 + m[i + 1] * b**3) / (6.00 * hi) + (
            y[i] / hi - m[i] * hi / 6.00) * a + (
            y[i + 1] / hi - m[i + 1] * hi / 6.00) * b
        if self.extrapolate == "linear":
            s0 = (y[1] - y[0]) / h[0] - h[0] * m[1] / 6.00
            s1 = (y[-1] - y[-2]) / h[-1] + h[-1] * m[-2] / 6.00
        else:
            s0 = s1 = 0.00
        left = y[0] + s0 * (t - x[0])
        right = y[-1] + s1 * (t - x[-1])
        out = jp.where(t < x[0], left, jp.where(t > x[-1], right, inner))
        return jp.exp(out)


# --- Gaussian process around a mean profile
# -----------------------------------------------------------------------------
class GaussianProcess(Parent):
    """A smooth departure from a mean profile: a Gaussian process in ln r.

    ln f(r) = ln mean(r) + g(ln r), with g a Gaussian process of zero
    mean and covariance sigma^2 k(abs(ln r - ln r') / length): `sigma` is
    the amplitude (in ln f: 0.1 is ~10%), `length` the correlation length
    (in ln r: 1 is a factor e in radius) and `kernel` the correlation
    pattern (`profiles.kernels`; default Matern-3/2, "matern32"; also
    "matern12", "matern52", "se", "rq", or a `Kernel`). The parameters
    of the kernel, if any, are parameters of the profile.

    g is set by its values at the nodes `radii` [kpc], written in the
    non-centred form g(nodes) = sigma L `weights`, with L the Cholesky
    factor of the correlation matrix of the nodes and `weights` standard
    normal (the default prior): `sigma`, `length` (and the kernel's
    parameters) can then be free, the data deciding how far and on which
    scales the profile departs from the mean. Between and beyond the
    nodes g is the conditional mean of the process given its values at
    the nodes: as smooth as the kernel, and back to the mean profile
    beyond the nodes within a few `length`. `jitter` is added to the
    diagonal of the correlation matrix (stiff kernels, close nodes).

    `mean` is any profile for the slot (its parameters are named
    `<slot>_mean_<name>`), e.g. `Beta(...)` for a density.
    """

    def __init__(self, mean, radii, sigma=None, length=None, weights=None,
                 kernel="matern32", jitter=1e-8, **kernel_parameters):
        from . import kernels

        super().__init__({"mean": mean})
        kern = kernels.get(kernel)
        unknown = set(kernel_parameters) - set(kern.parameters)
        if unknown:
            raise ValueError(
                f"{kern!r} has no parameter {', '.join(sorted(unknown))}."
            )
        x = _nodes(radii)
        if weights is None:
            from ..priors import gaussian

            weights = gaussian(0.00, 1.00, shape=x.size)
        object.__setattr__(self, "radii", np.exp(x))
        object.__setattr__(self, "kernel", kern)
        object.__setattr__(self, "jitter", float(jitter))
        object.__setattr__(self, "_x", jp.asarray(x))
        self._parameter("sigma", sigma, "", "Amplitude, in ln f")
        self._parameter("length", length, "", "Correlation length, in ln r")
        self._parameter("weights", weights, "", "Whitened node values")
        for name, (default, text) in kern.parameters.items():
            self._parameter(name, kernel_parameters.get(name, default), "",
                            text)
        self._done()

    def evaluate(self, r, pars, prefix, **needs):
        """Evaluate the mean times exp(g)."""
        mean = self._child("mean", r, pars, prefix, needs)
        sigma, length, w = (pars[prefix + k]
                            for k in ("sigma", "length", "weights"))
        kp = {k: pars[prefix + k] for k in self.kernel.parameters}
        x = self._x
        kxx = self.kernel(jp.abs(x[:, None] - x[None, :]) / length, **kp)
        chol = jp.linalg.cholesky(kxx + self.jitter * jp.eye(x.size))
        t = jp.log(jp.asarray(r, dtype=float))
        ktx = self.kernel(jp.abs(t[..., None] - x) / length, **kp)
        # g(t) = k(t, X) K^-1 g(X), g(X) = sigma L w: k(t, X) L^-T sigma w
        alpha = solve_triangular(chol.T, w, lower=False)
        return mean * jp.exp(sigma * ktx @ alpha)
