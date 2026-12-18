# Parameter names

Every parameter of a fit, whether of the model or of the data, has a unique name, which is used in `fit.labels`, `fit.results`, `fit.extract()` and the saved results. This page lists how the names are formed.

## Rules

| owner | name | example |
|---|---|---|
| profile in a slot of the `Cluster` | `<slot>_<parameter>` | `density_rc`, `pressure_m500` |
| X-ray observation | `OBS<nn>_<parameter>` | `OBS00_calibration` |
| background of an observation | `OBS<nn>_background_<parameter>` | `OBS01_background_scale` |
| sky of the data collection | `SKY_<parameter>` | `SKY_cxb` |

The slots are `density`, `temperature`, `pressure`, `metallicity` and `clumping`. The observations are numbered from `OBS00` in the order they are added to the data collection. A parameter with several values, e.g. one per band or per node, takes one label per value in `fit.labels`, with the index in brackets: `OBS00_background_sky[0]`, `OBS00_background_sky[1]`, and so on.

## Parameters of the data

| name | meaning | default |
|---|---|---|
| `OBS<nn>_calibration` | effective-area normalisation, $\mathcal{N}$ | fixed = 1 |
| `OBS<nn>_tilt` | effective-area tilt, $\Gamma$, at 2 keV | fixed = 0 |
| `OBS<nn>_background_level` | `Flat`: $\log_{10}$ of the background surface brightness per band, in $\mathrm{counts\,s^{-1}\,arcsec^{-2}}$ | from the data |
| `OBS<nn>_background_factor` | `Flat`: factor on the background of the source annuli | fixed = 1 |
| `OBS<nn>_background_scale` | `Template`, `Physical`: scale of the background template | from the data |
| `OBS<nn>_background_sky` | `Template`: residual sky surface brightness per band, in $\mathrm{counts\,s^{-1}\,arcsec^{-2}}$ | from the data |
| `SKY_lhb`, `SKY_lhb_kT` | Local Hot Bubble: normalisation per $\mathrm{arcmin^2}$ and temperature (keV) | free; fixed = 0.099 |
| `SKY_halo`, `SKY_halo_kT` | Galactic halo: normalisation per $\mathrm{arcmin^2}$ and temperature (keV) | free; fixed = 0.225 |
| `SKY_hot`, `SKY_hot_kT` | hotter foreground: normalisation per $\mathrm{arcmin^2}$ and temperature (keV) | fixed = 0; fixed = 0.7 |
| `SKY_cxb`, `SKY_cxb_index` | unresolved CXB: normalisation per $\mathrm{arcmin^2}$ at 1 keV and photon index | free; fixed = 1.46 |
| `SKY_abundance` | metallicity of the APEC components of the sky (solar) | fixed = 1 |

"From the data" means that the default prior is derived from the data when the observation is added to a data collection (see [Choose a background model](../howto/background.md)).

## Parameters of the model

The parameters of each profile are listed in [Profiles](profiles.md). For example, a cluster with a `Beta` density and a `Constant` temperature has

```python
>>> fit.labels[:4]
['density_norm', 'density_rc', 'density_beta', 'temperature_norm']
```

and `metallicity_norm`, fixed to 0.3 unless a metallicity is given.
