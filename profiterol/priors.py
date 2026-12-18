"""Prior distributions and parameter ties.

A parameter is fixed when it holds a number (or an array), free when it
holds a prior (a numpyro distribution) and tied when it holds a `Function`
of other parameters.

A prior can be array-valued: `uniform(0, 1, shape=10)`, or bounds given as
arrays (`gaussian(mu_array, sigma_array)`), or any numpyro distribution
with a batch shape (`dist.Normal(0, 1).expand([10])`). The parameter then
takes that many entries of the free-parameter vector and reaches the
profile as an array of that shape.
"""

import inspect

import numpy as np
import numpyro.distributions as dist


def _shaped(prior, shape):
    """Expand a prior to `shape` (an int or a tuple), if given."""
    if shape is None:
        return prior
    shape = (shape,) if np.ndim(shape) == 0 else tuple(shape)
    return prior.expand(shape)


# --- Distributions
# -----------------------------------------------------------------------------
def _check_bounds(low, high):
    if np.any(np.asarray(low) >= np.asarray(high)):
        raise ValueError(
            "The lower limit must be smaller than the upper limit "
            f"(low={low}, high={high})."
        )


def uniform(low, high, shape=None):
    """Create a flat prior over [low, high]."""
    _check_bounds(low, high)
    return _shaped(dist.Uniform(low, high), shape)


def loguniform(low, high, shape=None):
    """Create a prior flat in log over [low, high], with 0 < low."""
    _check_bounds(low, high)
    if np.any(np.asarray(low) <= 0.00):
        raise ValueError(f"loguniform needs low > 0 (low={low}).")
    return _shaped(dist.LogUniform(low, high), shape)


def gaussian(mean, sigma, shape=None):
    """Create a normal prior."""
    if np.any(np.asarray(sigma) <= 0.00):
        raise ValueError(f"sigma must be positive (sigma={sigma}).")
    return _shaped(dist.Normal(mean, sigma), shape)


# --- Tied parameters
# -----------------------------------------------------------------------------
class Function:
    """A parameter computed from other parameters (see `function`)."""

    def __init__(self, func, sources):
        self.func = func
        self.sources = list(sources)


def function(func, *sources):
    """Tie a parameter to `func` of other parameters.

    The sources are `(profile or observation, name)` pairs, in the order
    `func` takes its arguments.
    """
    for comp, name in sources:
        if name not in getattr(comp, "units", {}):
            raise ValueError(
                f"{type(comp).__name__} has no parameter '{name}'."
            )
    try:
        inspect.signature(func).bind(*sources)
    except TypeError:
        raise TypeError(
            f"func must take {len(sources)} argument(s), one per source."
        ) from None
    return Function(func, sources)


def boundto(comp, name):
    """Tie a parameter to equal parameter `name` of `comp`."""
    return function(lambda value: value, (comp, name))
