# Run the inference

This guide shows how to join a model and the data in a [`Fitter`](../api/fitter.md), explore the posterior with each of the available methods, and compare different models. The methods themselves are described in [Statistics](../explanation/statistics.md).

## Create the fitter

```python
>>> fit = pf.Fitter(model, data)
```

When it is created, the fitter collects the parameters of the model and of the data, checks that each has a value or a prior, and prepares the forward model of each observation for this model: the shells in kpc at the redshift of the cluster, and the emission tables for the bands and responses of the observation. The tables are built with Sherpa the first time, which can take a few minutes, and are stored for later use. The same `data` can be used by several fitters, without reducing the data again.

The free parameters, in order, make up the vector that the inference methods see. Their names, one per value, are given by `fit.labels`, and their number by `fit.ndim`:

```python
>>> fit.labels[:5]
['density_norm', 'density_rc', 'density_beta', 'temperature_norm', 'OBS00_background_scale']
```

## Find the best fit

```python
>>> fit.run("optimize", nstarts=8, seed=0)
```

finds the maximum of the posterior with L-BFGS-B. The first start is the median of the priors, the others (`nstarts`) are drawn from them; the best is kept in `fit.best_fit`. A starting point can be given as `x0`, either as a vector or as a dictionary by name. A run takes a few seconds, and is a good way to check a model before sampling it.

## Sample with nested sampling

```python
>>> fit.run("nautilus", n_live=2000, seed=0, checkpoint="fit.hdf5")
```

samples the posterior with the nested sampler `nautilus`, and computes the Bayesian evidence, `fit.logz`. This is the recommended method for parametric profile models: it copes well with their typical degeneracies (e.g. between the core radius and the slope of a $\beta$ model), and the evidence allows models to be compared. With `checkpoint`, the state of the sampler is saved to an HDF5 file, and the run resumes from it if interrupted (`resume=True`, the default). The other arguments (`n_live`, `f_live`, `n_eff`, ...) are passed to `nautilus`.

:::{note}
The number of live points sets the accuracy of the evidence and the robustness to multimodality. A few hundred are enough for a first look; for the final results, 1000–2000 live points are recommended. On a laptop, a run takes about five minutes for 20 values and 500 live points, and one to two hours for 25 values and 2000 live points.
:::

## Sample with Hamiltonian Monte Carlo

```python
>>> fit.run("numpyro", num_warmup=1000, num_samples=2000, num_chains=4)
```

samples the posterior with the No-U-Turn sampler of NumPyro, using the gradient of the posterior. The chains start from the best fit of a previous `optimize` run, if there is one, and from the median of the priors otherwise. After the run, `fit.divergences`, `fit.ess` and `fit.rhat` give the number of divergent transitions, the smallest effective sample size and the largest $\hat R$ across parameters.

:::{warning}
NUTS can struggle with the strongly curved degeneracies of some profile models, which show up as divergences and a small effective sample size. In such cases, `nautilus` is the safer choice.
:::

## Chain the methods

A sampler run after `optimize` keeps its best fit, so that a typical sequence is

```python
>>> fit.run("optimize", nstarts=8)
>>> fit.run("nautilus", n_live=2000)
```

## Compare models

The evidence computed by `nautilus` allows different models of the same data to be compared, e.g. a temperature model against a pressure model, a smooth profile against a piecewise one, or two background models. The difference of the log-evidences is the log of the Bayes factor:

```python
>>> fit_t = pf.Fitter(model_with_temperature, data)
>>> fit_p = pf.Fitter(model_with_pressure, data)
>>> for f in (fit_t, fit_p):
...     f.run("nautilus", n_live=2000)
>>> fit_t.logz - fit_p.logz
```

:::{important}
Evidences can be compared only for fits of the same counts: the same observations, annuli, bands and masks. The evidence also depends on the priors, which should be chosen with some care when models are compared.
:::

## Use another sampler

The log-posterior is a JAX function of the vector of free parameters, compiled just in time and differentiable, which can be handed to any other sampler:

```python
>>> fit.log_posterior(values)
```

`fit.prior_transform(u)` maps the unit hypercube to the parameters, as nested samplers need, and `fit.extract(values)` returns all the parameters, fixed and tied ones included, as a dictionary by name.
