# A first fit

This tutorial walks through a complete analysis with `profiterol`, from the event files to the thermodynamic profiles: two *Chandra* observations of the galaxy cluster SPT-CL J2106-5844, at $z = 1.132$, fitted with a simple model of the density and temperature profiles. It assumes that `profiterol` and the CIAO environment are installed (see [Installation](installation.md)), and that the two ObsIDs, 12180 and 12189, have been downloaded and reprocessed with `chandra_repro`. Each step is only sketched here; the [how-to guides](../howto/data.md) describe the options of each, and the [explanation pages](../explanation/model.md) what happens under the hood.

The analysis has three ingredients, kept separate from each other: the **data**, i.e. the observations of the cluster and the centre around which the profiles are extracted; the **model**, i.e. the three-dimensional profiles of the cluster; and the **fitter**, which joins the two and explores the posterior.

## Loading the data

As a first step, we build the data structure. A [`Data`](../api/data.md) collection holds the centre of the cluster and the observations to be fitted, here two *Chandra* ACIS observations, each starting from a level-2 event file reprocessed with `chandra_repro`:

```python
>>> import numpy as np
>>> import profiterol as pf
>>> edges = np.concatenate([np.arange(0, 52), np.geomspace(52.07, 267.9, 60)])
>>> data = pf.data.Data(center=(316.5224, -58.7422))
>>> for obsid in ("12180", "12189"):
...     obs = pf.data.Chandra(f"{obsid}/repro/acisf{obsid}_repro_evt2.fits",
...                           radial_edges=edges,
...                           masks=["regions/sources.reg"],
...                           background="template")
...     data.add_observation(obs)
```

Here, `edges` are the edges of the annuli in arcseconds, 1 arcsec wide up to 52 arcsec and logarithmically spaced beyond; `masks` lists the regions to exclude, in addition to the point sources that `profiterol` detects by itself; and `background="template"` selects a background model made of the scaled blank-sky map plus a residual uniform sky per band (see [Choose a background model](../howto/background.md)).

When an observation is added to the collection, `profiterol` runs the full reduction with CIAO: flare cleaning, point-source detection, blank-sky background, the choice of the energy bands, the responses, the exposure maps and the PSFs. This takes a few minutes per observation the first time; the products are stored and reused afterwards. Printing the collection summarises the result:

```python
>>> print(data)
Data at RA 316.52240, Dec -58.74220: 2 observation(s)
  OBS00: Chandra(12180: 6 band(s) [0.5-1, 1-1.3, 1.3-1.6, 1.6-1.9, 1.9-2.65, 2.65-7] keV, 111 annuli, 0-267.9 arcsec, 5272 counts, background Template(scale=free (Normal), sky=free (Uniform, shape (6,)); noise=auto -> shrink, variance=True); calibration=fixed = 1, tilt=fixed = 0)
  OBS01: Chandra(12189: 8 band(s) [0.5-0.85, 0.85-1.15, 1.15-1.45, 1.45-1.75, 1.75-2.05, 2.05-2.55, 2.55-3.2, 3.2-7] keV, 111 annuli, 0-267.9 arcsec, 8731 counts, background Template(scale=free (Normal), sky=free (Uniform, shape (8,)); noise=auto -> shrink, variance=True); calibration=fixed = 1, tilt=fixed = 0)
```

The energy bands were chosen from the counts of each observation, for a signal-to-noise ratio of at least 10 per band. The parameters of the background received a default prior from the data.

## Defining a model

Next, we define the model of the cluster. A [`Cluster`](../api/models.md) takes its redshift and exactly two of the density, temperature and pressure profiles, the third following from $P_\mathrm{e} = n_\mathrm{e}\,k_\mathrm{B}T_\mathrm{e}$. For this first fit, we use a $\beta$ model for the density and a constant temperature:

```python
>>> P = pf.priors
>>> model = pf.models.Cluster(
...     z=1.132,
...     density=pf.profiles.Beta(norm=P.loguniform(1e-4, 1e-1),
...                              rc=P.loguniform(10.0, 1000.0),
...                              beta=P.uniform(0.3, 1.5)),
...     temperature=pf.profiles.Constant(norm=P.uniform(1.0, 20.0)))
```

Every parameter is either fixed, when given a number, or free, when given a prior (see [Set priors and tie parameters](../howto/priors.md)). Printing the model shows its profiles and the state of their parameters:

```python
>>> print(model)
Cluster at z = 1.132 (flat LambdaCDM 70/0.3), pressure derived from Pe = ne kTe
Beta (density)
  norm [cm^-3] free (LogUniform): Central value
  rc   [kpc] free (LogUniform): Core radius
  beta [-] free (Uniform): Slope
Constant (temperature)
  norm [keV] free (Uniform): Value
Constant (metallicity)
  norm [Zsun] fixed = 0.3: Value
```

The metallicity was not given, and is therefore fixed to the default $0.3\,Z_\odot$.

## Your first fit with profiterol

The [`Fitter`](../api/fitter.md) joins the model and the data. When it is created, it collects the parameters of both, builds the emission tables for the redshift of the cluster and prepares the forward model of each observation:

```python
>>> fit = pf.Fitter(model, data)
>>> print(fit)
Fitter: cluster at z = 1.132, 2 observation(s), 8 free parameter(s) (20 values)
  density_norm            free (LogUniform)
  density_rc              free (LogUniform)
  density_beta            free (Uniform)
  temperature_norm        free (Uniform)
  metallicity_norm        fixed = 0.3
  OBS00_calibration       fixed = 1
  OBS00_tilt              fixed = 0
  OBS00_background_scale  free (Normal)
  OBS00_background_sky    free (Uniform, shape (6,))
  OBS01_calibration       fixed = 1
  OBS01_tilt              fixed = 0
  OBS01_background_scale  free (Normal)
  OBS01_background_sky    free (Uniform, shape (8,))
```

The parameters of the model are named after the slot of their profile, those of the observations after their identifier. The residual sky has one value per band, so that the 8 free parameters amount to 20 values.

A quick way to get a first estimate is to find the maximum of the posterior:

```python
>>> fit.run("optimize", nstarts=4, seed=0)
```

which takes a few seconds. We then sample the posterior with the nested sampler `nautilus`, which also gives the Bayesian evidence:

```python
>>> fit.run("nautilus", n_live=500, seed=0)
>>> print(fit)
Fitter: cluster at z = 1.132, 2 observation(s), 8 free parameter(s) (20 values)
nautilus: median and 16-84% range (40700 samples, 10013 effective, log Z = -3701.84)
  density_norm            free (LogUniform)               0.011082 (-0.00038 +0.00042)
  density_rc              free (LogUniform)               387.71 (-32 +36)
  density_beta            free (Uniform)                  1.1908 (-0.1 +0.12)
  temperature_norm        free (Uniform)                  9.1476 (-0.69 +0.77)
  metallicity_norm        fixed = 0.3
  OBS00_calibration       fixed = 1
  OBS00_tilt              fixed = 0
  OBS00_background_scale  free (Normal)                   1.0002 (-0.022 +0.022)
  ...
```

On a laptop, this run takes about five minutes.

## Inspecting the results

The first thing to check is whether the model describes the data. For each observation and band, `check()` compares the Cash statistic of the fit with its expected value for Poisson data, and gives the posterior predictive p-value:

```python
>>> fit.check()
observation   band [keV] annuli   counts        C       E[C] ± sd      σ p (PPC)
12180              0.5-1    111      634    131.8   117.1 ±  15.8   0.93    0.15
12180              1-1.3    111      477    143.6   118.6 ±  15.9   1.58    0.06
12180            1.3-1.6    111      499    125.4   118.7 ±  15.9   0.42    0.32
12180            1.6-1.9    111      370    139.7   121.3 ±  15.8   1.17    0.10
12180           1.9-2.65    111      802    137.7   117.6 ±  15.7   1.28    0.11
12180             2.65-7    111     2490    107.7   113.6 ±  15.2  -0.39    0.61
12189           0.5-0.85    111      659    146.3   117.6 ±  15.8   1.82    0.04
12189          0.85-1.15    111      762    145.5   115.3 ±  15.6   1.94    0.03
12189          1.15-1.45    111      829    133.6   114.9 ±  15.5   1.21    0.12
12189          1.45-1.75    111      823    203.6   115.6 ±  15.6   5.64    0.00
12189          1.75-2.05    111      553    125.0   118.1 ±  15.8   0.44    0.32
12189          2.05-2.55    111      871    131.7   117.2 ±  15.7   0.93    0.14
12189           2.55-3.2    111      812    127.0   117.0 ±  15.7   0.64    0.24
12189              3.2-7    111     3422    123.9   112.9 ±  15.1   0.72    0.20
```

Most bands are described within about $2\sigma$, which is reasonable for such a simple model. One band of ObsID 12189, however, stands out, with a statistic $5.6\sigma$ above its expectation. The surface-brightness profiles show where the problem lies:

```python
>>> fit.plot_brightness()
```

```{image} ../_static/figures/brightness.png
:alt: Surface-brightness profiles of the two observations, with the model and the residuals.
```

The 1.45–1.75 keV band of ObsID 12189 shows a coherent excess of counts between about 20 and 100 arcsec, which no spherical model of the cluster removes. A closer look (a fit of the spectrum of those radii, the energy scale of the observation and its particle background) finds no instrumental cause, and excluding the band changes the parameters by less than $0.4\sigma$; with 14 bands tested, it may well be a statistical fluctuation. In any case, it is a reminder that the checks are worth looking at before trusting the profiles.

Finally, the three-dimensional profiles, with their uncertainties, are given by

```python
>>> fit.plot_profiles()
```

```{image} ../_static/figures/profiles.png
:alt: Density, temperature, pressure and entropy profiles of the cluster, with their 16-84% range.
```

and are available as arrays at any radius through `fit.profiles(r)`.

## Where to go from here

A constant temperature is clearly an oversimplification for a cluster like this one. Natural next steps are:

- a more flexible temperature profile, such as that of Vikhlinin et al. (2006) or a piecewise one (see [Build a cluster model](../howto/model.md));
- a different background model, e.g. one that separates the particles from the astrophysical sky (see [Choose a background model](../howto/background.md));
- a comparison of the alternatives through their Bayesian evidence (see [Run the inference](../howto/inference.md#compare-models)).
