# PROfile Fitting of ICM Thermal and Extended Radio Observations using joint Likelihoods
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docs](https://github.com/lucadimascolo/profiterol/actions/workflows/docs.yml/badge.svg)](https://lucadimascolo.github.io/profiterol)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![JAX](https://img.shields.io/badge/accelerated%20by-JAX-923CAA)](https://docs.jax.dev/en/latest/index.html)
[![astropy](http://img.shields.io/badge/powered%20by-AstroPy-orange.svg?style=flat)](http://www.astropy.org/)

`profiterol` is a JAX library for measuring the radial profiles of density, temperature and pressure of the intracluster medium by forward-modelling the observations of a galaxy cluster. A single three-dimensional, spherically symmetric model of the cluster is projected into the observable of each data set, with its own response and its own noise, and compared with the data through their exact likelihood. The X-ray part, built around multiband surface-brightness profiles with a Poisson likelihood, is the first to be complete; the Sunyaev–Zeldovich and radio likelihoods will be added to the same framework, so that the three can be fitted jointly.

For installation instructions, a first fit, and guides to each step of an analysis, check out the documentation at **[lucadimascolo.github.io/profiterol](https://lucadimascolo.github.io/profiterol)**.

> [!WARNING]
> `profiterol` is still in its infancy: the interface may change between releases, and some of the features described in the documentation are still under active testing.

Installation
---------------------------------------------------
`profiterol` requires Python 3.12 or later. To install it, run

```
python -m pip install git+https://github.com/lucadimascolo/profiterol.git
```

The emission tables and the reduction of *Chandra* data rely on CIAO and Sherpa, installed in a separate conda environment: see the [installation guide](https://lucadimascolo.github.io/profiterol/start/installation.html).

License
---------------------------------------------------
Copyright (c) 2026 Luca Di Mascolo. `profiterol` is released under the MIT license (see `LICENSE`).
