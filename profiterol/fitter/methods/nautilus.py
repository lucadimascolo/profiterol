"""Nested sampling with nautilus (posterior and evidence)."""

import time
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from scipy.special import logsumexp


def run_nautilus(
    fitter,
    n_live=1000,
    f_live=0.01,
    n_eff=10000,
    seed=None,
    checkpoint=None,
    resume=True,
    discard_exploration=True,
    verbose=True,
    **kwargs,
):
    """Sample the posterior and the evidence with nautilus.

    The prior transform and the likelihood are JIT-compiled and
    vectorised: nautilus passes them batches of points.

    Parameters
    ----------
    fitter : Fitter
        The fitter to run.
    n_live, f_live, n_eff, seed, discard_exploration, verbose
        As for `nautilus.Sampler` and `Sampler.run`.
    checkpoint : str or Path, optional
        HDF5 file to save to and resume from (`.hdf5` added if missing).
    resume : bool
        Resume from `checkpoint` if it exists.
    **kwargs
        Passed to `nautilus.Sampler`.

    """
    try:
        import nautilus
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            "The nautilus method needs nautilus-sampler: "
            "pip install nautilus-sampler"
        ) from err

    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        if checkpoint.suffix not in (".hdf5", ".h5"):
            checkpoint = checkpoint.with_name(checkpoint.name + ".hdf5")

    transform = jax.jit(jax.vmap(fitter.prior_transform))

    def one(x):
        ll = fitter.log_likelihood(fitter.extract(x))
        return jp.where(jp.isfinite(ll), ll, -jp.inf)

    likelihood = jax.jit(jax.vmap(one))

    sampler = nautilus.Sampler(
        lambda u: np.asarray(transform(jp.asarray(u)), dtype=float),
        lambda x: np.asarray(likelihood(jp.asarray(x)), dtype=float),
        n_dim=fitter.ndim,
        n_live=n_live,
        vectorized=True,
        seed=seed,
        filepath=checkpoint,
        resume=resume,
        **kwargs,
    )
    print("\n* Running nautilus")
    tic = time.time()
    sampler.run(
        f_live=f_live,
        n_eff=n_eff,
        discard_exploration=discard_exploration,
        verbose=verbose,
    )
    print(f"Elapsed time: {time.time() - tic:.2f} s")

    samples, logw, _ = sampler.posterior()
    weights = np.exp(logw - logsumexp(logw))
    return {
        "samples": np.asarray(samples),
        "weights": weights,
        "logz": float(sampler.log_z),
        "sampler": sampler,
    }
