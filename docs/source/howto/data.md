# Prepare the X-ray data

This guide shows how to collect the observations of a cluster into a [`Data`](../api/data.md) object, from *Chandra* event files or from ready-made images, and how to control the annuli, the bands, the masks and the absorbing column. What the *Chandra* reduction does, step by step, and which files it leaves behind is described in [Stored products](../reference/products.md).

## Set up the data collection

A data collection is defined by the centre of the cluster, given either as an `astropy` `SkyCoord` or as a pair of right ascension and declination in degrees. The observations can be passed after the centre, or added one at a time:

```python
>>> import profiterol as pf
>>> data = pf.data.Data(center=(316.5224, -58.7422))
>>> data.add_observation(obs)
```

The centre is shared by all the observations, since the profiles of each are extracted around it. When an observation is added, its data are reduced and binned around the centre, and the observation receives an identifier (`OBS00`, `OBS01`, and so on) that prefixes the names of its parameters.

:::{important}
Once added to a collection, the settings of an observation are fixed. To change, e.g., the annuli or the masks, build a new observation.
:::

## Reduce a *Chandra* observation

[`Chandra`](../api/xray.md) starts from a level-2 event file reprocessed with `chandra_repro`, and makes all the products it needs with CIAO:

```python
>>> import numpy as np
>>> edges = np.concatenate([np.arange(0, 52), np.geomspace(52.07, 267.9, 60)])
>>> obs = pf.data.Chandra("12180/repro/acisf12180_repro_evt2.fits",
...                       radial_edges=edges,
...                       masks=["regions/sources.reg"],
...                       background="template")
>>> data = pf.data.Data((316.5224, -58.7422), obs)
```

Here, `radial_edges` are the edges of the annuli in arcseconds, `masks` a list of regions to exclude, and `background` the background model (see [Choose a background model](background.md)). The auxiliary files named in the header of the event file (aspect solution, bad pixels, mask) are expected next to it, where `chandra_repro` leaves them.

Nothing happens until the observation is added to a data collection, since the products depend on the centre. The reduction then takes a few minutes per observation. The main switches are `ccds` (the chips to use; by default ACIS-I if the centre falls on it), `clean` (flare removal), `detect` (point-source detection, with `detect_exclude` the radius around the centre within which detections are ignored) and `psf` (the positions at which the PSF is simulated). Printing the observation summarises the result:

```python
>>> print(obs)
Chandra(12180: 6 band(s) [0.5-1, 1-1.3, 1.3-1.6, 1.6-1.9, 1.9-2.65, 2.65-7] keV, 111 annuli, 0-267.9 arcsec, 5272 counts, background Template(scale=free (Normal), sky=free (Uniform, shape (6,)); noise=auto -> shrink, variance=True); calibration=fixed = 1, tilt=fixed = 0)
```

The point sources detected by `wavdetect` are written to a ds9 region file in the store, which can be inspected, edited and given back through `masks`.

## Choose the energy bands

The energy bands can be given explicitly, as `(low, high)` pairs in keV:

```python
>>> obs = pf.data.Chandra(event_file, radial_edges=edges,
...                       bands=[(0.5, 1.2), (1.2, 2.0), (2.0, 7.0)])
```

If they are not, `profiterol` chooses them from the data. Within the radius of best signal-to-noise ratio, the background-subtracted counts in 0.05 keV bins are merged from 0.5 keV upwards into contiguous bands, each with a signal-to-noise ratio of at least 10 and at least 0.3 keV wide, up to 7 keV. The effective energy of each band, at which the exposure map and the PSF are computed, is the mean energy of its background-subtracted counts.

## Reuse the stored products

By default (`store=True`), the products are kept in a folder (`store_path`, by default `profiterol_products` in the working directory) and reused on the next run if nothing that made them has changed. They can also be read back without the event file and without CIAO:

```python
>>> obs = pf.data.Chandra.reload("profiterol_products", "12180",
...                              radial_edges=edges, masks=["regions/sources.reg"])
```

The bands are then those of the stored products, while the annuli, the masks and the background model can be chosen anew. This is the way to fit, e.g. on a computing cluster, the data reduced on a laptop: the store can be moved, since its files are listed relative to its folder.

## Use images from other instruments

[`Xray`](../api/xray.md) is the instrument-independent core on which `Chandra` is built. It takes ready-made images, one per band, with their exposure maps, and optionally the background maps, the PSFs and the response files:

```python
>>> obs = pf.data.xray.Xray(images=["band1.img", "band2.img"],
...                         exposures=["band1.expmap", "band2.expmap"],
...                         bands=[(0.5, 2.0), (2.0, 7.0)],
...                         rmf="obs.rmf", arf="obs.arf",
...                         radial_edges=edges)
```

The exposure maps are expected in seconds, with the vignetting relative to the ARF given. If the image headers carry a CIAO energy filter, the bands can be omitted.

## Change the annuli and the masks

The annuli, the masks and the bands can also be set, or changed, after the observation is created and before it is added to the data:

```python
>>> obs.define_annuli(np.geomspace(2.0, 300.0, 40))
>>> obs.define_masks("regions/sources.reg")
>>> obs.add_mask("regions/sector.reg")
```

Masks can be any ds9 region, including `panda` sectors, or `regions` shapes. To fit a sector of the cluster, mask its complement. Pixels with an exposure below 5% of the maximum of their band (`minexp`) are excluded as well.

## Mask a region in every observation

Some regions are to be excluded whatever the instrument, e.g. a foreground galaxy group or a substructure of the cluster, while others belong to a single observation, e.g. its point sources or a detector artefact. The former are given to the data collection, and apply to every observation added to it, on top of the masks of each:

```python
>>> data = pf.data.Data(center=(316.5224, -58.7422), masks=["regions/substructure.reg"])
>>> data.add_mask(pf.data.Sector(data.center, (90, 270), (0, 1000)))
>>> data.add_observation(obs)
```

Shared masks must be set before the first observation is added, so that all the observations see the same sky.

## Set the Galactic absorption

The absorbing column density is found when the observation is added to the data: by default, the HI4PI value towards the centre. The molecular contribution can be included with `nh="total"`, or a value in units of $10^{22}\ \mathrm{cm^{-2}}$ can be given:

```python
>>> obs = pf.data.Chandra(event_file, radial_edges=edges, nh=0.043)
```

The value used is then available as `obs.nh`.
