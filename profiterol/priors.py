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

import jax.numpy as jp
import numpy as np
import numpyro.distributions as dist
from jax.scipy.special import gammaln
from numpyro.distributions import constraints
from numpyro.distributions.transforms import (
    ComposeTransform,
    OrderedTransform,
    biject_to,
)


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


def ordered(prior, size=None):
    """Make a prior on increasing values from one prior for each value.

    `prior` is the prior of every value: a scalar prior with `size`, or
    an array-valued prior whose entries are all the same (e.g.
    `uniform(10, 1000, shape=3)`). The values are drawn from it and then
    sorted: the prior of interchangeable components labelled by their
    order (e.g. the core radii of `density.MultiBeta`, which does this by
    itself). It removes the n! copies of each mode that relabelling the
    components would make, without changing the model: the density is
    n! prod p(x_i) on increasing vectors, and the k-th value is the k-th
    order statistic of the draws.
    """
    if isinstance(prior, Ordered):
        return prior
    return Ordered(prior, size)


def _identical(prior):
    """Whether every entry of an array-valued prior is the same prior."""
    while isinstance(prior, dist.ExpandedDistribution):
        prior = prior.base_dist
    if not prior.batch_shape:
        return True
    for name in prior.arg_constraints:
        value = np.asarray(getattr(prior, name, 0.00))
        if value.ndim and not np.all(value == value.flat[0]):
            return False
    if isinstance(prior, dist.TransformedDistribution):
        return _identical(prior.base_dist)
    return True


def _one(prior):
    """Return the prior of one value, from a scalar or expanded prior."""
    while isinstance(prior, dist.ExpandedDistribution):
        prior = prior.base_dist
    return prior


class _OrderedSupport(constraints.Constraint):
    """Increasing vectors with every entry in the support of one value."""

    event_dim = 1

    def __init__(self, base):
        self.base = base

    def __call__(self, x):
        x = jp.asarray(x)
        inside = jp.all(self.base(x), axis=-1)
        return inside & jp.all(jp.diff(x, axis=-1) > 0, axis=-1)

    def feasible_like(self, prototype):
        n = jp.shape(prototype)[-1]
        t = biject_to(self.base)
        return jp.broadcast_to(t(jp.linspace(-1.00, 1.00, n)),
                               jp.shape(prototype))

    def tree_flatten(self):
        return (), ((), dict(base=self.base))


@biject_to.register(_OrderedSupport)
def _ordered_bijection(constraint):
    # increasing reals, then the (increasing) map onto one value's support
    return ComposeTransform([OrderedTransform(), biject_to(constraint.base)])


class Ordered(dist.Distribution):
    """Sorted draws from one prior for each value: see `ordered`."""

    arg_constraints = {}

    def __init__(self, prior, size=None, validate_args=None):
        if not isinstance(prior, dist.Distribution):
            raise TypeError("ordered needs a prior (a distribution).")
        if prior.event_shape:
            raise ValueError("ordered needs a univariate prior.")
        if size is not None:
            if prior.batch_shape not in ((), (int(size),)):
                raise ValueError(
                    f"A prior of shape {prior.batch_shape} for {size} values."
                )
            prior = prior.expand((int(size),))
        if len(prior.batch_shape) != 1:
            raise ValueError(
                "ordered needs the number of values: a scalar prior with "
                "size, or an array-valued (1D) prior."
            )
        if not _identical(prior):
            raise ValueError(
                "ordered needs the same prior for every value (the "
                "components are interchangeable): give one prior."
            )
        self.base = prior
        self.size = prior.batch_shape[0]
        super().__init__(batch_shape=(), event_shape=(self.size,),
                         validate_args=validate_args)

    @property
    def support(self):
        """Increasing vectors in the support of the prior."""
        return _OrderedSupport(_one(self.base).support)

    def sample(self, key, sample_shape=()):
        """Draw from the prior of each value, and sort."""
        return jp.sort(self.base.sample(key, sample_shape), axis=-1)

    def log_prob(self, value):
        """Log density on increasing vectors (the support is not checked)."""
        value = jp.asarray(value)
        return gammaln(self.size + 1.00) + jp.sum(
            self.base.log_prob(value), axis=-1)

    def unit_transform(self, u):
        """Map n uniforms to n increasing values (nested sampling).

        The sorted uniforms, s_k = s_(k+1) u_k^(1/k) and s_n = u_n^(1/n)
        (the order statistics of n uniforms, exactly, one-to-one), through
        the inverse CDF of the prior.
        """
        u = jp.asarray(u)
        k = jp.arange(1, self.size + 1, dtype=float)
        logs = jp.cumsum((jp.log(u) / k)[..., ::-1], axis=-1)[..., ::-1]
        s = jp.exp(logs)
        return jp.broadcast_to(_one(self.base).icdf(s), s.shape)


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
