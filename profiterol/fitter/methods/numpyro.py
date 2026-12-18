"""Hamiltonian Monte Carlo with numpyro's NUTS."""

import time

import jax
import numpy as np
import numpyro
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer import MCMC, NUTS, init_to_median, init_to_value


def run_numpyro(
    fitter,
    num_warmup=1000,
    num_samples=2000,
    num_chains=1,
    seed=0,
    init=None,
    progress_bar=True,
    **kwargs,
):
    """Sample the posterior with NUTS.

    The priors are already numpyro distributions: each free parameter is
    a `numpyro.sample` site and the likelihood a `numpyro.factor`.

    Parameters
    ----------
    fitter : Fitter
        The fitter to run.
    num_warmup, num_samples, num_chains : int
        As for `numpyro.infer.MCMC`; the chains run one after the other
        unless more devices are available.
    seed : int
        Seed of the chains.
    init : sequence or dict, optional
        Starting point (vector or dictionary of the free parameters).
        Default: the last best fit if there is one, else the prior
        median.
    progress_bar : bool
        Show numpyro's progress bar.
    **kwargs
        Passed to `numpyro.infer.NUTS` (`target_accept_prob`,
        `max_tree_depth`, `dense_mass`, ...).

    """
    free = fitter.free

    def model():
        values = {k: numpyro.sample(k, fitter.priors[k]) for k in free}
        pars = fitter._complete(values)
        numpyro.factor("log_likelihood", fitter.log_likelihood(pars))

    if init is None and fitter.best_fit is not None:
        init = fitter.best_fit
    if init is None:
        strategy = init_to_median()
    else:
        start = fitter._unpack(fitter._as_vector(init))
        strategy = init_to_value(values=start)

    kernel = NUTS(model, init_strategy=strategy, **kwargs)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="sequential",
        progress_bar=progress_bar,
    )
    print(f"\n* Running NUTS ({num_chains} chain(s))")
    tic = time.time()
    mcmc.run(jax.random.PRNGKey(seed))
    print(f"Elapsed time: {time.time() - tic:.2f} s")

    draws = mcmc.get_samples()
    n = len(next(iter(draws.values())))
    samples = np.concatenate(
        [np.asarray(draws[key]).reshape(n, -1) for key in free], axis=1
    )
    chains = mcmc.get_samples(group_by_chain=True)
    ess = min(
        float(np.min(effective_sample_size(np.asarray(chains[k]))))
        for k in free
    )
    rhat = None
    if num_chains > 1:
        rhat = max(
            float(np.max(split_gelman_rubin(np.asarray(chains[k]))))
            for k in free
        )
    extra = mcmc.get_extra_fields()
    divergent = int(np.sum(extra["diverging"])) if "diverging" in extra else 0
    if divergent:
        print(f"Warning: {divergent} divergent transition(s).")
    return {
        "samples": samples,
        "weights": np.ones(n) / n,
        "mcmc": mcmc,
        "divergences": divergent,
        "ess": ess,
        "rhat": rhat,
    }
