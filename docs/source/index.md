# profiterol

`profiterol` (**PRO**file **F**itting of **I**CM **T**hermal and **E**xtended **R**adio **O**bservations using joint **L**ikelihoods) is a JAX library for measuring the radial profiles of density, temperature and pressure of the intracluster medium by forward-modelling the observations of a galaxy cluster. A single three-dimensional, spherically symmetric model of the cluster is projected into the observable of each data set, with its own response and its own noise, and compared with the data through their exact likelihood. The X-ray part, built around multiband surface-brightness profiles with a Poisson likelihood, is the first to be complete; the Sunyaev–Zeldovich and radio likelihoods will be added to the same framework, so that the three can be fitted jointly.

:::{warning}
`profiterol` is still in its infancy: the interface may change between releases, and some of the features described here are still under active testing.
:::

## How this documentation is organised

The pages are of four kinds, each answering a different question.

**Getting started** — *how do I begin?* The [installation](start/installation.md) of `profiterol` and of the CIAO environment it relies on, and [a first fit](start/tutorial.md) of two *Chandra* observations, from the event files to the thermodynamic profiles.

**How-to guides** — *how do I do this?* Short guides to the individual tasks of an analysis: [preparing the X-ray data](howto/data.md), [building a cluster model](howto/model.md), [setting priors](howto/priors.md), [choosing a background model](howto/background.md), [fitting several observations together](howto/combine.md), [modelling gas clumping](howto/clumping.md), [running the inference](howto/inference.md) and [checking the results](howto/results.md).

**Explanation** — *what happens, and why?* The [model of the cluster](explanation/model.md), the [forward model of the X-ray counts](explanation/forward.md), the [background](explanation/background.md), the [statistics](explanation/statistics.md), and the [design choices](explanation/design.md) behind them.

**Reference** — *what exactly is there?* The [API](api/index.md), the catalogue of [profiles](reference/profiles.md), the [names of the parameters](reference/parameters.md), the [stored products](reference/products.md), and [how to cite](reference/citation.md) `profiterol` and the tools it builds on.

## Author and license

Copyright (c) 2026 Luca Di Mascolo. `profiterol` is released under the MIT license.

```{toctree}
:hidden:
:maxdepth: 1
:caption: Getting started

start/installation
start/tutorial
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: How-to guides

howto/data
howto/model
howto/priors
howto/background
howto/combine
howto/clumping
howto/inference
howto/results
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Explanation

explanation/model
explanation/forward
explanation/background
explanation/statistics
explanation/design
explanation/references
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Reference

api/index
reference/profiles
reference/parameters
reference/products
reference/citation
```
