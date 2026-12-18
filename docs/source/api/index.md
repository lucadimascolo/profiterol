# API reference

The full reference of the public classes and functions of `profiterol`, generated from their docstrings.

**Model**

- [Models](models.md): `Cluster`, the three-dimensional model of the cluster.
- [Profiles](profiles.md): `Constant`, `Beta`, `gNFW`, `Piecewise`; `density.Vikhlinin06`, `density.MultiBeta`; `temperature.Vikhlinin06`; `pressure.SelfSimilar`.
- [Priors](priors.md): `uniform()`, `loguniform()`, `gaussian()`, `boundto()`, `function()`.

**Data**

- [Data](data.md): `Data`, the collection of observations of a cluster; `Sky`, the astrophysical background of the field; region and auxiliary-data helpers.
- [X-ray observations](xray.md): `Xray`, for ready-made images; `Chandra`, from the event files.
- [Background models](background.md): `Flat`, `Template`, `Physical`, and the treatment of the template noise.
- [Emission tables](emission.md): `EmissionTable` and its builder.
- [External](external.md): `ComptonY`, Compton-y profiles from posterior samples of y maps (e.g. from `eszee`).

**Inference**

- [Fitting](fitter.md): `Fitter`, the inference methods and the goodness-of-fit checks.
- [Utilities](utils.md): the projection geometry, the cosmology and the plotting functions.

```{toctree}
:hidden:
:maxdepth: 1

models
profiles
priors
data
xray
background
emission
external
fitter
utils
```
