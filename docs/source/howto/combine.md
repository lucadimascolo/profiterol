# Fit several observations together

Several observations of the same cluster, from the same instrument or from different ones, are fitted together simply by adding them to the same data collection: they share the centre and the model of the cluster, while each keeps its own annuli, bands, response and background. This guide shows how to set them up, and how to handle the parameters they may share.

## Add the observations

Each observation is built with its own settings, and added to the collection:

```python
>>> data = pf.data.Data(center=(316.5224, -58.7422))
>>> for obsid in ("12180", "12189"):
...     obs = pf.data.Chandra(f"{obsid}/repro/acisf{obsid}_repro_evt2.fits",
...                           radial_edges=edges,
...                           masks=["regions/sources.reg"],
...                           background=pf.data.xray.Template())
...     data.add_observation(obs)
```

The background object is built inside the loop, since each belongs to a single observation. Likewise, the masks given to an observation are its own (e.g. its point sources), while those to be applied to every observation are given to the data collection (see [Mask a region in every observation](data.md#mask-a-region-in-every-observation)). The observations receive the identifiers `OBS00`, `OBS01`, and so on, in the order they are added, and their parameters are named accordingly (see [Parameter names](../reference/parameters.md)).

## Share background parameters

By default, the nuisance parameters of each observation are independent. Those that should be common, e.g. the scale of the templates of observations taken close in time, can be tied:

```python
>>> a, b = data.observations
>>> b.background.scale = pf.priors.boundto(a.background, "scale")
```

With the [physical background](background.md#model-the-particles-and-the-sky-separately), the astrophysical sky is shared by construction: it belongs to the data collection, and is constrained by all the observations at once.

## Calibrate the effective areas against each other

Each X-ray observation has two nuisance parameters for the cross-calibration of its effective area, a normalisation, `calibration`, and a tilt, `tilt` (see [Effective-area cross-calibration](../explanation/forward.md#effective-area-cross-calibration)). Both are fixed by default, at 1 and 0. When combining instruments, one should be kept as the reference and the others given priors:

```python
>>> obs.calibration = pf.priors.gaussian(1.0, 0.08)
>>> obs.tilt = pf.priors.gaussian(0.07, 0.05)
```

In the fit, these parameters are named e.g. `OBS01_calibration` and `OBS01_tilt`. A few useful priors from the literature, relative to XMM-Newton pn, are

| instrument | `calibration` | `tilt` |
|---|---|---|
| XMM-Newton MOS | $1.06 \pm 0.05$ | $0 \pm 0.05$ |
| *Chandra* ACIS | $1 \pm 0.08$ | $0.07 \pm 0.05$ |
| eROSITA | $1 \pm 0.06$ | $-0.10 \pm 0.05$ |

based on Nevalainen et al. (2010), Schellenberger et al. (2015) and Migkas et al. (2024). For several *Chandra* observations from different epochs, a prior of $1 \pm 0.03$ on `calibration` accounts for the uncertainty of the contamination model.

:::{note}
An absolute tilt is fully degenerate with the temperature. Leave at least one observation with `tilt` fixed to 0.
:::
