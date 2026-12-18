"""The fitter: one model, one data collection, and their parameters."""

import json
import math
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import numpyro.distributions as dist

from ..data.base import Data
from ..models.cluster import Cluster
from ..priors import Function
from ..profiles.base import _describe
from . import checks
from .methods import METHODS

_RESULTS = (
    "samples", "weights", "logz", "best_fit", "max_log_posterior",
    "opt_result", "opt_results", "mcmc", "divergences", "ess", "rhat",
    "sampler",
)


class Fitter:
    """Join a model and the data, and expose the posterior.

    The parameters are those of the model (`density_rc`, ...) and the
    nuisance parameters of the observations (`OBS00_calibration`, ...). A
    parameter holding a number is fixed, a prior is free and a
    `priors.Function` is tied, possibly to a parameter of the other side.
    The free ones, in that order, make up the flat vector the samplers
    see; an array-valued prior takes as many consecutive entries as it
    has elements.

    The parameters are read when the fitter is built: set every prior
    before.

    Parameters
    ----------
    model : Cluster
        The model.
    data : Data
        The observations, already reduced (added to `data`).

    """

    def __init__(self, model, data):
        if not isinstance(model, Cluster):
            raise TypeError(
                f"model must be a Cluster, not {type(model).__name__}."
            )
        if not isinstance(data, Data):
            raise TypeError(f"data must be a Data, not {type(data).__name__}.")
        if len(data) == 0:
            raise ValueError(
                "The data collection holds no observation or external "
                "result."
            )
        self.model = model
        self.data = data
        self.priors = {**model.priors, **data.priors}
        unset = [k for k, v in self.priors.items() if v is None]
        if unset:
            raise ValueError(
                f"Unset parameters: {', '.join(unset)}. Give each a value or "
                "a prior."
            )
        self._owners = model.owners + data.owners
        # the observations, then the external results
        self.observations = tuple(data.members)
        self.forward = {
            obs.id: obs.prepare(model) for obs in self.observations
        }
        self.method = None
        for key in _RESULTS:
            setattr(self, key, None)

    # --- fitting
    def run(self, method="optimize", **kwargs):
        """Fit: find the maximum of the posterior, or sample it.

        Parameters
        ----------
        method : str
            `optimize` (MAP, multi-start), `numpyro` (NUTS) or
            `nautilus` (nested sampling, with the evidence).
        **kwargs
            Options of the method: see `fitter.methods.run_<method>`.

        After an `optimize` run `best_fit` holds the free-parameter
        vector; after a sampler `samples` (one row per draw) and
        `weights` (summing to one), and `logz` for nautilus. `best_fit`
        is kept by a later sampler run, which starts from it (NUTS).

        """
        if method not in METHODS:
            raise ValueError(
                f"Unknown method {method!r}: use one of "
                f"{', '.join(METHODS)}."
            )
        if self.ndim == 0:
            raise ValueError("There is no free parameter to fit.")
        out = METHODS[method](self, **kwargs)
        # a sampler keeps the MAP of an earlier optimize run
        keep = ("best_fit", "max_log_posterior")
        keep = () if method == "optimize" else keep
        for key in _RESULTS:
            if key not in keep:
                setattr(self, key, None)
        for key, value in out.items():
            setattr(self, key, value)
        self.method = method
        return self

    # --- predictions, checks and figures
    def predict(self, nsamples=None, seed=0, q=(0.16, 0.50, 0.84)):
        """Return the expected counts per observation (`checks.predict`)."""
        return checks.predict(self, nsamples, seed, q)

    def check(self, nsamples=None, seed=0, show=True):
        """Goodness of fit per observation and band.

        For X-ray counts, the Poisson deviance of the median prediction
        against its expected value for Poisson counts; for a Compton-y
        profile, its chi^2. Both with the posterior predictive p-value
        (see `fitter.checks`). Prints the table if `show`; returns the
        rows.
        """
        rows = checks.check(self, nsamples, seed)
        if show:
            print(checks.format_check(rows))
        return rows

    def plot_brightness(self, **kwargs):
        """Plot the brightness of data and model (`plotting.brightness`)."""
        from .. import plotting

        return plotting.brightness(self, **kwargs)

    def plot_y(self, **kwargs):
        """Plot the Compton-y profiles of data and model (`plotting`)."""
        from .. import plotting

        return plotting.compton_y(self, **kwargs)

    def plot_profiles(self, r=None, **kwargs):
        """Plot the 3D profiles (`plotting.profiles`)."""
        from .. import plotting

        return plotting.profiles(self, r, **kwargs)

    def plot_corner(self, parameters=None, **kwargs):
        """Plot the posterior of the parameters (`plotting.corner`)."""
        from .. import plotting

        return plotting.corner(self, parameters, **kwargs)

    # --- results on disk
    def dump(self, path):
        """Save the results of the last run (not the sampler objects).

        An .npz file with the samples and weights, the best fit, the
        evidence and the diagnostics, plus a description of the free
        parameters and the model; read back with `load` into a fitter
        with the same free parameters.
        """
        if self.method is None:
            raise RuntimeError("Nothing fitted yet: call run() first.")
        from .. import __version__

        meta = dict(
            version=__version__,
            method=self.method,
            labels=self.labels,
            free={k: _describe(self.priors[k]) for k in self.free},
            z=self.model.z,
            model=repr(self.model),
            observations=[repr(o) for o in self.observations],
        )
        for key in ("logz", "max_log_posterior", "ess", "rhat",
                    "divergences"):
            value = getattr(self, key)
            meta[key] = None if value is None else float(value)
        arrays = {
            key: np.asarray(getattr(self, key), dtype=float)
            for key in ("samples", "weights", "best_fit")
            if getattr(self, key) is not None
        }
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(path.suffix + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
        return path

    def load(self, path):
        """Read results saved by `dump`; the free parameters must match."""
        with np.load(path) as stored:
            meta = json.loads(str(stored["meta"]))
            arrays = {k: stored[k] for k in stored.files if k != "meta"}
        if meta["labels"] != self.labels:
            raise ValueError(
                f"{path}: the saved free parameters "
                f"({', '.join(meta['labels'])}) differ from this fitter's "
                f"({', '.join(self.labels)})."
            )
        if not np.isclose(meta["z"], self.model.z):
            raise ValueError(
                f"{path}: saved for z = {meta['z']}, the model is at "
                f"z = {self.model.z}."
            )
        for key in _RESULTS:
            setattr(self, key, None)
        for key, value in arrays.items():
            setattr(self, key, value)
        for key in ("logz", "max_log_posterior", "ess", "rhat"):
            setattr(self, key, meta.get(key))
        if meta.get("divergences") is not None:
            self.divergences = int(meta["divergences"])
        self.method = meta["method"]
        return self

    def _as_vector(self, values):
        """Make the free-parameter vector from a vector or a dict by name."""
        if isinstance(values, dict):
            missing = [k for k in self.free if k not in values]
            extra = [k for k in values if k not in self.free]
            if missing or extra:
                raise ValueError(
                    f"Give exactly the free parameters (missing: "
                    f"{missing or 'none'}, unknown: {extra or 'none'})."
                )
            values = np.concatenate([
                np.broadcast_to(values[k], shape).ravel()
                for k, shape in self.shapes.items()
            ])
        values = np.asarray(values, dtype=float)
        if values.shape != (self.ndim,):
            raise ValueError(
                f"Expected {self.ndim} free values, got shape {values.shape}."
            )
        return values

    def _draws(self, nsamples=None, seed=0):
        """Free-parameter vectors: posterior draws, or the best fit."""
        if self.samples is not None:
            if nsamples is None:
                nsamples = min(len(self.samples), 1000)
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(self.samples), nsamples, p=self.weights)
            return self.samples[idx]
        if self.best_fit is not None:
            return self.best_fit[None]
        raise RuntimeError("Nothing fitted yet: call run() first.")

    def quantiles(self, q=(0.16, 0.50, 0.84)):
        """Weighted quantiles of the free parameters, one row per q."""
        if self.samples is None:
            raise RuntimeError("No samples: run a sampler first.")
        return np.quantile(
            self.samples, q, axis=0, weights=self.weights,
            method="inverted_cdf",
        )

    @property
    def results(self):
        """The fitted free parameters, by label.

        After a sampler: (median, lower, upper) with the 16-84% range;
        after `optimize`: the best-fit value.
        """
        if self.samples is not None:
            lo, med, hi = self.quantiles()
            return {
                k: (m, m - a, b - m)
                for k, a, m, b in zip(self.labels, lo, med, hi)
            }
        if self.best_fit is not None:
            return dict(zip(self.labels, self.best_fit))
        return None

    def profiles(
        self, r, quantities=("ne", "Te", "Pe", "K", "Z"),
        q=(0.16, 0.50, 0.84), nsamples=None, seed=0,
    ):
        """Thermodynamic profiles at radii r [kpc], from the fit.

        After a sampler, the profiles of `nsamples` posterior draws are
        reduced to the quantiles `q`: each quantity gets an array of
        shape (len(q), len(r)). After `optimize`, the best-fit profile,
        of shape (len(r),). Besides the defaults, `quantities` can ask
        for the clumping factor "C" and the X-ray density "ne_x".
        """
        unknown = set(quantities) - {"ne", "Te", "Pe", "K", "Z", "C",
                                     "ne_x"}
        if unknown:
            raise ValueError(f"Unknown quantities: {', '.join(unknown)}.")
        r = jp.atleast_1d(jp.asarray(r, dtype=float))
        draws = self._draws(nsamples, seed)

        def one(x):
            out = self.model.thermo(r, self.extract(x))
            return {k: out[k] for k in quantities}

        prof = jax.jit(jax.vmap(one))(jp.asarray(draws))
        if self.samples is None:
            return {k: np.asarray(v[0]) for k, v in prof.items()}
        return {
            k: np.quantile(np.asarray(v), q, axis=0) for k, v in prof.items()
        }

    def log_likelihood(self, pars):
        """Sum of the log-likelihoods of the observations."""
        total = 0.00
        for fwd in self.forward.values():
            total = total + fwd.log_likelihood(pars)
        return total

    def log_posterior(self, values):
        """Log posterior of the free-parameter vector (unnormalised)."""
        lp = self.log_prior(values)
        ll = self.log_likelihood(self.extract(values))
        return jp.where(jp.isfinite(lp), lp + ll, -jp.inf)

    # --- parameter views
    @property
    def free(self):
        """Names of the free parameters, in sampling order."""
        return [
            k
            for k, v in self.priors.items()
            if isinstance(v, dist.Distribution)
        ]

    @property
    def shapes(self):
        """Shape of each free parameter (() for a scalar)."""
        return {k: tuple(self.priors[k].shape()) for k in self.free}

    def _slices(self):
        start = 0
        for key, shape in self.shapes.items():
            size = math.prod(shape)
            yield key, shape, slice(start, start + size)
            start += size

    @property
    def ndim(self):
        """Length of the free-parameter vector."""
        return sum(math.prod(shape) for shape in self.shapes.values())

    @property
    def labels(self):
        """One label per entry of the free-parameter vector."""
        out = []
        for key, shape, _ in self._slices():
            if shape:
                out += [f"{key}[{i}]" for i in range(math.prod(shape))]
            else:
                out.append(key)
        return out

    def _unpack(self, values):
        """Split the flat vector into the free parameters, by name."""
        if len(values) != self.ndim:
            raise ValueError(
                f"Expected {self.ndim} free values, got {len(values)}."
            )
        values = jp.asarray(values)
        return {
            key: values[sl].reshape(shape) if shape else values[sl.start]
            for key, shape, sl in self._slices()
        }

    def log_prior(self, values):
        """Log prior density of the free-parameter vector."""
        total = 0.00
        for key, x in self._unpack(values).items():
            prior = self.priors[key]
            lp = jp.where(prior.support.check(x), prior.log_prob(x), -jp.inf)
            total = total + jp.sum(lp)
        return total

    def prior_transform(self, u):
        """Map the unit hypercube to the free parameters (nested sampling)."""
        out = []
        for key, x in self._unpack(u).items():
            prior = self.priors[key]
            if hasattr(prior, "unit_transform"):  # e.g. priors.ordered
                out.append(jp.ravel(prior.unit_transform(x)))
                continue
            if prior.event_shape:
                raise NotImplementedError(
                    f"{key}: a multivariate prior has no prior transform."
                )
            # an expanded prior has no icdf of its own: its base broadcasts
            while isinstance(prior, dist.ExpandedDistribution):
                prior = prior.base_dist
            out.append(jp.ravel(jp.broadcast_to(prior.icdf(x), x.shape)))
        return jp.concatenate(out) if out else jp.zeros(0)

    def _name(self, comp, name):
        for c, prefix in self._owners:
            if c is comp:
                return prefix + name
        raise ValueError(
            f"A parameter is tied to a {type(comp).__name__} that is "
            "neither in the model nor in the data."
        )

    def extract(self, values):
        """All the parameters, from the values of the free ones.

        `values` is the flat vector (sequence or JAX array) of length
        `ndim`. Returns a dictionary of every parameter, free, fixed and
        tied, array-valued ones with their shape.
        """
        return self._complete(self._unpack(values))

    def _complete(self, pars):
        """Add the fixed and tied parameters to the free ones (a dict)."""
        pars = dict(pars)
        tied = {}
        for key, value in self.priors.items():
            if isinstance(value, Function):
                tied[key] = value
            elif not isinstance(value, dist.Distribution):
                pars[key] = value

        while tied:
            done = []
            for key, tie in tied.items():
                names = [self._name(c, n) for c, n in tie.sources]
                if all(n in pars for n in names):
                    pars[key] = tie.func(*[pars[n] for n in names])
                    done.append(key)
            if not done:
                raise ValueError(
                    f"The ties of {', '.join(tied)} depend on each other."
                )
            for key in done:
                del tied[key]
        return pars

    def __repr__(self):
        """Table of all the parameters with their state."""
        width = max((len(k) for k in self.priors), default=0)
        lines = [
            f"Fitter: cluster at z = {self.model.z:g}, "
            f"{len(self.observations)} observation(s), {len(self.free)} free "
            f"parameter(s) ({self.ndim} values)"
        ]
        fitted = self._fitted()
        if fitted:
            lines.append(fitted[0])
        for key, value in self.priors.items():
            line = f"  {key:{width}s}  {_describe(value)}"
            if fitted and key in fitted[1]:
                line = f"{line:{width + 34}s}  {fitted[1][key]}"
            lines.append(line.rstrip())
        return "\n".join(lines)

    def _fitted(self):
        """(header, fitted value by parameter name) of the last run."""
        res = self.results
        if res is None:
            return None
        if self.samples is not None:
            w = np.asarray(self.weights)
            if self.ess is not None:  # MCMC: the chains' ESS, the worst
                info = f"min ESS {self.ess:.0f}"
                if self.rhat is not None:
                    info += f", max R-hat {self.rhat:.3f}"
                if self.divergences:
                    info += f", {self.divergences} divergences"
            else:  # weighted samples (nested sampling)
                info = f"{np.sum(w) ** 2 / np.sum(w**2):.0f} effective"
            if self.logz is not None:
                info += f", log Z = {self.logz:.2f}"
            head = (
                f"{self.method}: median and 16-84% range ({len(w)} samples, "
                f"{info})"
            )
            text = {
                k: f"{m:.5g} (-{a:.2g} +{b:.2g})"
                for k, (m, a, b) in res.items()
            }
        else:
            head = (
                f"optimize: MAP, log posterior = {self.max_log_posterior:.2f}"
            )
            text = {k: f"{v:.5g}" for k, v in res.items()}
        out = {}
        for key, shape, sl in self._slices():
            labels = self.labels[sl]
            out[key] = ", ".join(text[lab] for lab in labels)
            if shape:
                out[key] = f"[{out[key]}]"
        return head, out
