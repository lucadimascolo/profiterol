# Check, plot and save the results

Once a fit has run, the fitter holds its results: the best fit after `optimize`, the samples and their weights after a sampler, and the evidence after `nautilus`. This guide shows how to read them, check them against the data, and save them.

## Read the parameters

Printing the fitter lists the parameters with their results: after a sampler, the median and the 16–84% range; after `optimize`, the best-fit value.

```python
>>> print(fit)
Fitter: cluster at z = 1.132, 2 observation(s), 8 free parameter(s) (20 values)
nautilus: median and 16-84% range (40700 samples, 10013 effective, log Z = -3701.84)
  density_norm            free (LogUniform)               0.011082 (-0.00038 +0.00042)
  density_rc              free (LogUniform)               387.71 (-32 +36)
  density_beta            free (Uniform)                  1.1908 (-0.1 +0.12)
  temperature_norm        free (Uniform)                  9.1476 (-0.69 +0.77)
  ...
```

The same numbers are available as a dictionary by label, `fit.results`, with `(median, lower error, upper error)` after a sampler and the best-fit value after `optimize`. The samples themselves are in `fit.samples`, one row per draw, with their weights in `fit.weights`, which sum to one; `fit.quantiles(q)` gives weighted quantiles of each parameter.

## Plot the posterior

```python
>>> fit.plot_corner()
```

```{image} ../_static/figures/corner.png
:alt: Corner plot of the posterior of the model parameters.
:width: 70%
```

By default, `plot_corner()` shows the parameters of the model only; others can be chosen with `parameters`.

## Get the profiles

The thermodynamic profiles of the fit are given at any radius, in kpc, by `fit.profiles(r)`:

```python
>>> r = np.geomspace(10, 2000, 100)
>>> prof = fit.profiles(r, quantities=("ne", "Te", "Pe", "K"))
>>> lo, med, hi = prof["Te"]
```

After a sampler, each quantity is an array with the quantiles `q` (by default 16, 50 and 84%) over a set of posterior draws (`nsamples`, by default up to 1000); after `optimize`, it is the best-fit profile. The available quantities are the density `ne`, the temperature `Te`, the pressure `Pe`, the entropy `K` and the metallicity `Z`, whatever pair of profiles defines the model, plus the clumping factor `C` and the X-ray density `ne_x` (see [Model gas clumping](clumping.md)). `fit.plot_profiles()` plots them.

## Check the goodness of fit

A good fit of the parameters does not guarantee a good description of the data. `fit.check()` gives, for each observation and band, two diagnostics:

```python
>>> rows = fit.check()
observation   band [keV] annuli   counts        C       E[C] ± sd      σ p (PPC)
12180              0.5-1    111      634    131.8   117.1 ±  15.8   0.93    0.15
12180              1-1.3    111      477    143.6   118.6 ±  15.9   1.58    0.06
...
```

- the Cash statistic $C$ of the median prediction, compared with its exact expectation and standard deviation for Poisson data; the column σ gives the deviation from the expectation in units of the standard deviation;
- the posterior predictive p-value, i.e. the fraction of posterior draws for which counts simulated from the model have a larger statistic than the data. Values close to zero flag a band that the model does not describe.

`check()` prints the table and returns its rows, as a list of dictionaries. After `optimize`, only the first diagnostic is available. When the number of bands is large, a few deviations of $2$–$3\sigma$ are expected by chance alone.

## Plot the surface brightness

The surface-brightness profiles of the data and of the model, with their residuals, are shown by

```python
>>> fit.plot_brightness()
```

with the annuli grouped to at least `min_counts` counts. For the expected counts themselves, of the source and of the background separately, `fit.predict()` returns them for each observation, band and annulus.

## Save and reload the results

The results of a run are saved to a single `.npz` file,

```python
>>> fit.dump("results.npz")
```

which holds the samples, the weights, the best fit, the evidence and the diagnostics, together with a description of the free parameters and of the model. To read them back, build a fitter with the same model and data, and load the file:

```python
>>> fit = pf.Fitter(model, data)
>>> fit.load("results.npz")
```

The free parameters of the fitter must match those of the file, and so must the redshift; otherwise, an error is raised.

:::{note}
Fits saved before the introduction of the background classes use the old names of the background parameters (e.g. `OBS00_background` instead of `OBS00_background_scale`), and cannot be loaded directly.
:::
