# Choose a background model

At large radii, the surface brightness of a cluster falls well below that of the background, so that the outer parts of the profiles depend directly on how the background is modelled. This guide shows how to set each of the three background models of `profiterol`, how to deal with the noise of the background templates, and how to decide between the models. The models themselves are described in [Background](../explanation/background.md).

## Set the model of an observation

Each X-ray observation takes its background model through the `background` argument, either by name, with the default settings, or as an object:

```python
>>> obs = pf.data.Chandra(event_file, radial_edges=edges, background="template")
>>> obs = pf.data.Chandra(event_file, radial_edges=edges,
...                       background=pf.data.xray.Template(radius=120.0))
```

The background object holds its own settings and nuisance parameters. These are named `<observation>_background_<name>` in the fit (e.g. `OBS00_background_scale`), and can be fixed, given a prior or tied like any other parameter:

```python
>>> obs.background.scale = pf.priors.gaussian(1.0, 0.02)
```

Parameters left to their default (`AUTO`, shown as "from the data") receive a prior derived from the data when the observation is added to a data collection.

:::{important}
A background object belongs to a single observation. When fitting several observations, build one for each, as in `background=Template()` inside a loop (see [Fit several observations](combine.md)).
:::

## Use a flat background

```python
>>> print(pf.data.xray.Flat())
Flat(level=from the data, factor=fixed = 1)
```

The flat model is a uniform surface brightness per band. Its parameter `level` is the base-10 logarithm of the surface brightness, in $\mathrm{counts\,s^{-1}\,arcsec^{-2}}$, one value per band, with a default prior uniform within ten standard deviations of the median of the annuli beyond `radius` (in arcsec; by default, half of the outermost edge). The `factor` parameter multiplies the background in the source annuli only, and is fixed to 1. When background maps are available, their counts enter the likelihood as a second Poisson term.

## Use a blank-sky template

```python
>>> print(pf.data.xray.Template(radius=120.0))
Template(scale=from the data, sky=from the data; noise=auto, variance=True)
```

The template model scales a background map, for *Chandra* the blank-sky background made by [`Chandra`](data.md#reduce-a-chandra-observation), and adds a residual uniform sky per band:

- `scale`, the scale of the map, shared by all bands. For *Chandra*, the blank sky is already scaled to the observation on its 9–12 keV counts, and the default prior is a Gaussian around 1 with the uncertainty of that scaling;
- `sky`, the residual sky surface brightness per band, of either sign, with a default prior uniform within $\pm$ half of the surface brightness of the annuli beyond `radius`. Fix it to 0 to use the map alone.

## Model the particles and the sky separately

```python
>>> print(pf.data.xray.Physical())
Physical(scale=from the data; noise=auto, variance=True)
```

The physical model takes a template of the particle background alone (for ACIS, the stowed background, made on demand from the stored events), with its `scale`, and models the astrophysical sky explicitly. The sky belongs to the data collection, not to a single observation, and is given when the collection is created:

```python
>>> sky = pf.data.Sky()
>>> print(sky)
Sky(lhb=free (LogUniform), lhb_kT=fixed = 0.099, halo=free (LogUniform), halo_kT=fixed = 0.225, hot=fixed = 0, hot_kT=fixed = 0.7, cxb=free (LogUniform), cxb_index=fixed = 1.46, abundance=fixed = 1)
>>> data = pf.data.Data((316.5224, -58.7422), sky=sky)
```

Its parameters are named `SKY_<name>`, e.g. `SKY_cxb`. By default, the normalisations of the Local Hot Bubble, the halo and the cosmic X-ray background have wide log-uniform priors; the hot foreground is switched off (`hot=0`), and the temperatures and the photon index are fixed. All of these can be changed like any other parameter:

```python
>>> sky = pf.data.Sky(hot=pf.priors.loguniform(1e-8, 1e-4),
...                   halo_kT=pf.priors.uniform(0.15, 0.35))
```

:::{tip}
Observations with little coverage below 1 keV cannot separate the foreground components from each other. In such cases, priors on the foreground normalisations from ROSAT or eROSITA spectra of the surroundings of the cluster, and on the cosmic X-ray background from source counts at the depth of the observation, are worth giving.
:::

## Deal with the noise of the templates

Background templates are built from a finite number of events, and close to the centre, where the annuli are small, they may hold only a few raw events per annulus. The `Template` and `Physical` models have two settings for this:

- `noise`: `"raw"` uses the template as it is; `"model"` replaces it with a smooth model fitted to the raw template counts; `"shrink"` shrinks the raw counts of each annulus towards the smooth model, the more so the fewer counts the annulus has. The default, `"auto"`, is `"shrink"` when the raw template counts are available (always the case with `Chandra`) and `"raw"` otherwise;
- `variance`: with `True`, the default, the remaining uncertainty of the template enters the likelihood, which becomes a negative binomial instead of a Poisson distribution; with `False`, the estimate is taken as exact.

```python
>>> obs = pf.data.Chandra(event_file, radial_edges=edges,
...                       background=pf.data.xray.Template(noise="shrink", variance=True))
```

The defaults are the recommended settings: the amount of shrinkage is fitted to the template itself, so that a template with real structure keeps it where its counts are sufficient to show it. For `Xray` observations, the raw template counts are given as images through `background_counts`, next to the background maps (`backgrounds`).

## Decide between the models

A few rules of thumb:

- the **template** model is the simplest option for a single observation, or for several observations with the same instrument: its residual sky per band absorbs most differences between the field and the blank sky;
- the **physical** model is the natural choice when combining observations from different instruments, or when the sky of the field is of interest in itself, since it is constrained by all the observations together. It has fewer free parameters than the template model, but it is less flexible, as the sky has to be described by its spectral components;
- the **flat** model is mostly useful for comparison with earlier analyses.

For a given data set, the evidence decides. Since the three models describe the same counts, the log-evidences of fits that differ only in the background model can be compared directly (see [Compare models](inference.md#compare-models)). For the two *Chandra* observations of SPT-CL J2106-5844, for instance, the physical model is preferred over the template one by $\Delta\ln Z \simeq 18$ once the noise of the templates is accounted for. The [goodness-of-fit checks](results.md#check-the-goodness-of-fit) per band then show whether the preferred model describes every band.
