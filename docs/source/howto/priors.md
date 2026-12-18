# Set priors and tie parameters

Before the inference, every parameter of the model and of the data needs a value or a prior. In `profiterol`, the state of a parameter is set by what it holds:

- a **number** (or an array) fixes the parameter;
- a **prior**, i.e. a probability distribution, makes it free;
- a **function** of other parameters ties it to them.

The same rules apply to the parameters of the profiles, of the observations (calibration, background) and of the sky. This guide shows how to use each.

## Give a prior

Priors can be given when a profile is created, or assigned afterwards as attributes:

```python
>>> import profiterol as pf
>>> P = pf.priors
>>> density = pf.profiles.Beta(norm=P.loguniform(1e-4, 1e-1), rc=100.0)
>>> density.rc = P.loguniform(10.0, 1000.0)
>>> density.beta = P.uniform(0.3, 1.5)
```

[`profiterol.priors`](../api/priors.md) provides the most common distributions:

- `uniform(low, high)`: flat over $[\mathrm{low}, \mathrm{high}]$;
- `loguniform(low, high)`: flat in the logarithm, for positive scale parameters such as normalisations and radii;
- `gaussian(mean, sigma)`: a normal distribution, e.g. for calibration terms with a known uncertainty.

These are `numpyro` distributions, and any other univariate `numpyro` distribution can be used in their place, as long as it has an inverse cumulative distribution (`icdf`), which nested sampling needs:

```python
>>> import numpyro.distributions as dist
>>> density.beta = dist.TruncatedNormal(0.7, 0.1, low=0.3)
```

:::{caution}
The parameters are read when the fitter is created. Changing a prior afterwards has no effect on an existing fitter: build a new one.
:::

## Give a prior to several values at once

A prior can describe several values at once, e.g. one per node of a `Piecewise` profile or one per energy band of a background. This is done with the `shape` argument, or by giving the bounds as arrays:

```python
>>> radii = [50, 100, 200, 400, 800]
>>> temperature = pf.profiles.Piecewise(radii=radii, values=P.uniform(1.0, 30.0, shape=5))
>>> obs.background.sky = P.uniform(-1e-8, 1e-8, shape=len(obs.bands))
```

The parameter then takes as many entries of the vector of free parameters as it has elements, labelled e.g. `temperature_values[0]` to `temperature_values[4]`.

## Replace the default priors of the data

Some nuisance parameters of the observations have no obvious prior in general, but a natural one for a given data set, e.g. the scale of a blank-sky template or the level of a flat background. Their default value is `AUTO`, shown as "from the data", and they receive a prior derived from the data when the observation is added to a data collection. These can be replaced at any time before the fitter is created:

```python
>>> print(obs.background)
Template(scale=free (Normal), sky=free (Uniform, shape (6,)); noise=auto -> shrink, variance=True)
>>> obs.background.scale = P.gaussian(1.0, 0.05)
```

The default priors of each background model are described in [Choose a background model](background.md).

## Tie parameters

A parameter can be bound to be equal to another one with `boundto`, which takes the object holding the source parameter (a profile, an observation, a background or the sky) and its name. For instance, to fit two observations of the same instrument with a common template scale:

```python
>>> a, b = data.observations
>>> b.background.scale = P.boundto(a.background, "scale")
```

More generally, `function` ties a parameter to any function of other parameters, given as `(object, name)` pairs in the order the function takes them:

```python
>>> metallicity = pf.profiles.Beta(norm=P.uniform(0.1, 1.0), beta=P.uniform(0.0, 1.0))
>>> metallicity.rc = P.function(lambda rc: 2.0 * rc, (density, "rc"))
```

Ties can link parameters of the model and of the data, as well as parameters of different observations: the fitter resolves them all at each evaluation of the posterior. A tied parameter is not free, and takes no entry in the vector of free parameters.
