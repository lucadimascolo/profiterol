"""Maximum a posteriori by optimisation (multi-start L-BFGS-B)."""

import time

import jax
import jax.numpy as jp
import numpy as np
import numpyro.distributions as dist
import scipy.optimize
from numpyro.distributions.transforms import biject_to


def _transforms(fitter):
    """Map an unconstrained vector to the free parameters, and back."""
    parts = [
        (sl, shape, biject_to(fitter.priors[key].support))
        for key, shape, sl in fitter._slices()
    ]

    def forward(z):
        out = [jp.ravel(t(z[sl].reshape(shape))) for sl, shape, t in parts]
        return jp.concatenate(out)

    def inverse(x):
        x = jp.asarray(x, dtype=float)
        out = [
            jp.ravel(t.inv(x[sl].reshape(shape))) for sl, shape, t in parts
        ]
        return jp.concatenate(out)

    return forward, inverse


def _starts(fitter, x0, nstarts, seed, finite):
    """Pick the starting points: x0 or the prior median, then prior draws.

    Only points where the posterior is finite are kept (`finite`): a
    prior draw can fall where the model has no probability (e.g. a sky
    residual below zero counts); up to 100 draws per start are tried.
    The prior median is replaced by a draw if it is such a point; a given
    x0 must be finite.
    """
    rng = np.random.default_rng(seed)

    def draws():
        for _ in range(100 * max(nstarts, 1)):
            u = rng.uniform(size=fitter.ndim)
            yield np.asarray(fitter.prior_transform(jp.asarray(u)))

    source = draws()
    if x0 is None:
        first = np.asarray(fitter.prior_transform(jp.full(fitter.ndim, 0.50)),
                           dtype=float)
        if not finite(first):
            first = next((x for x in source if finite(x)), None)
    else:
        first = fitter._as_vector(x0)
        if not finite(first):
            raise ValueError(f"The log posterior is not finite at x0 {first}.")
    if first is None:
        raise ValueError(
            "The log posterior is not finite at the prior median nor at "
            "any of the prior draws tried: check the priors."
        )
    starts = [np.asarray(first, dtype=float)]
    for x in source:
        if len(starts) >= nstarts:
            break
        if finite(x):
            starts.append(np.asarray(x, dtype=float))
    return starts


def run_optimize(
    fitter, x0=None, nstarts=1, seed=None, method="L-BFGS-B", **kwargs
):
    """Find the maximum of the posterior.

    The free parameters are mapped to an unconstrained space (as NUTS
    does), so that the optimiser sees no bounds; the maximum is that of
    the posterior density in the parameters themselves (no Jacobian).

    Parameters
    ----------
    fitter : Fitter
        The fitter to run.
    x0 : sequence or dict, optional
        Starting point: the free-parameter vector, or a dictionary by
        name. Default: the prior median.
    nstarts : int
        Number of starts; the others are drawn from the prior.
    seed : int, optional
        Seed for the extra starts.
    method : str
        A `scipy.optimize.minimize` method using the gradient.
    **kwargs
        Passed to `scipy.optimize.minimize` (`tol`, `options`, ...).

    """
    for key, prior in fitter.priors.items():
        if (isinstance(prior, dist.Distribution) and prior.event_shape
                and not hasattr(prior, "unit_transform")):
            raise NotImplementedError(
                f"{key}: multivariate priors are not supported by optimize."
            )
    forward, inverse = _transforms(fitter)

    def negative(z):
        return -fitter.log_posterior(forward(z))

    value_and_grad = jax.jit(jax.value_and_grad(negative))

    def objective(z):
        value, grad = value_and_grad(jp.asarray(z))
        value = float(value)
        if not np.isfinite(value):
            return np.inf, np.zeros_like(z)
        return value, np.asarray(grad, dtype=float)

    starts = _starts(fitter, x0, nstarts, seed,
                     lambda x: np.isfinite(objective(inverse(x))[0]))
    print(f"\n* Optimising ({len(starts)} start(s))")
    tic = time.time()
    results = []
    for x in starts:
        z0 = np.asarray(inverse(x), dtype=float)
        if not np.isfinite(objective(z0)[0]):
            raise ValueError(
                f"The log posterior is not finite at the start {x}."
            )
        res = scipy.optimize.minimize(
            objective, z0, jac=True, method=method, **kwargs
        )
        res.x_free = np.asarray(forward(jp.asarray(res.x)))
        results.append(res)
    print(f"Elapsed time: {time.time() - tic:.2f} s")

    best = min(results, key=lambda r: (not r.success, r.fun))
    status = "converged" if best.success else "did not converge"
    print(f"Optimisation {status}: {best.message}")
    return {
        "best_fit": best.x_free,
        "max_log_posterior": -float(best.fun),
        "opt_result": best,
        "opt_results": results,
    }
