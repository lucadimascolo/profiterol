# Statistics

This page describes how the expected counts are compared with the data: the likelihood, the methods used to explore the posterior, and the diagnostics of the goodness of fit.

## Likelihood and posterior

The counts in each annulus and band are Poisson-distributed, so that the log-likelihood of the data is

$$
\ln\mathcal{L} = \sum_\mathrm{obs}\sum_b\sum_i\left[k_{bi}\ln\mu_{bi} - \mu_{bi} - \ln k_{bi}!\right],
$$

with each term replaced by a negative binomial (see [The noise of the templates](background.md#the-noise-of-the-templates)) when the noise of a template is kept. With the flat background and a background map, the counts of the map add a second Poisson term of the same form. A negative expected count (e.g. a residual sky below the template) has zero probability.

The free parameters of the model and of the data (backgrounds, calibration, sky) form a single vector, each with its own prior. The posterior is a JAX function, compiled just in time and differentiable, which takes a fraction of a millisecond per evaluation for a typical data set.

## Inference methods

Three methods are available ([`Fitter.run`](../api/fitter.md)):

- `optimize`: the maximum a posteriori (MAP), found with L-BFGS-B from several starting points. The parameters are mapped to an unconstrained space with the bijections of NumPyro, so that the optimiser sees no bounds; the maximum is that of the posterior density in the original parameters.
- `numpyro`: the No-U-Turn sampler (Hoffman & Gelman 2014) of NumPyro (Phan et al. 2019; Bingham et al. 2019), started from the MAP when one is available.
- `nautilus`: nested sampling with neural-network-guided proposals (Lange 2023), which also gives the Bayesian evidence for model comparison (Skilling 2004, 2006).

## Goodness of fit

For each observation and band, `profiterol` computes the Cash (1979) statistic of the median prediction,

$$
C = 2\sum_i\left[\mu_i - k_i + k_i\ln(k_i/\mu_i)\right],
$$

and compares it with its expectation and variance for Poisson counts of mean $\mu_i$. In the low-count regime of the outer annuli, the $\chi^2$ approximation does not hold, so these are computed exactly, as sums over all possible counts (Kaastra 2017). The deviation of $C$ from its expectation, in units of its standard deviation, flags bands that are poorly described.

It also gives the posterior predictive p-value (Gelman et al. 1996): for each posterior draw, a set of counts is simulated from its prediction, and $p$ is the fraction of draws for which the statistic of the simulated counts exceeds that of the data.

The works cited on this page are listed in the [references](references.md).
