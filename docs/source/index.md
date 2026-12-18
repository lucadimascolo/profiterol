# profiterol

`profiterol` (**PRO**file **F**itting of **I**CM **T**hermal and **E**xtended **R**adio **O**bservations using joint **L**ikelihoods) is a JAX library for measuring the radial profiles of density, temperature and pressure of the intracluster medium by forward-modelling the observations of a galaxy cluster. A single three-dimensional, spherically symmetric model of the cluster is projected into the observable of each data set, with its own response and its own noise, and compared with the data through their exact likelihood. The X-ray part, built around multiband surface-brightness profiles with a Poisson likelihood, is the first to be complete. Compton-y profiles from Sunyaev–Zeldovich maps can already be fitted jointly with it; the radio likelihood will be added to the same framework.

:::{warning}
`profiterol` is still in its infancy: the interface may change between releases, and some of the features described here are still under active testing.
:::

## Author and license

Copyright (c) 2026 Luca Di Mascolo. `profiterol` is released under the MIT license.

```{toctree}
:hidden:
:maxdepth: 1

start/installation
```
