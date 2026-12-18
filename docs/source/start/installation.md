# Installation

`profiterol` requires Python 3.12 or later. It is not yet on PyPI: install it from the folder of the source code, ideally in a dedicated conda environment,

```bash
conda create -n profiterol python=3.12
conda activate profiterol
pip install -e .
```

The core dependencies (`numpy`, `scipy`, `astropy`, `jax`, `numpyro` and `regions`) are installed automatically. Nested sampling and the figures need two optional packages, which can be installed together with `profiterol` as

```bash
pip install -e ".[nautilus,plots]"
```

:::{note}
`profiterol` switches JAX to double precision (`jax_enable_x64`) when it is imported. Projected emission measures and Poisson likelihoods with many counts are not accurate enough in single precision.
:::

## CIAO and Sherpa

Two parts of `profiterol` rely on the *Chandra* Interactive Analysis of Observations ([CIAO](https://cxc.cfa.harvard.edu/ciao/)): the emission tables, built with Sherpa and the XSPEC models it ships with, and the reduction of *Chandra* data. To avoid any conflict between the CIAO stack and the JAX one, CIAO lives in a separate conda environment and is never imported by `profiterol`: the tools are run as subprocesses, within that environment. By default, `profiterol` looks for an environment called `ciao`, which you can create following the [CIAO installation guide](https://cxc.cfa.harvard.edu/ciao/download/conda.html), e.g.

```bash
conda create -n ciao -c https://cxc.cfa.harvard.edu/conda/ciao -c conda-forge \
    ciao sherpa ciao-contrib caldb_main marx
```

MARX is needed only to simulate the PSFs of *Chandra*. A different name for the environment can be given to each observation through the `env` argument.

:::{important}
The emission tables and the *Chandra* products are cached on disk (see [Stored products](../reference/products.md)). Once made, they can be reused without CIAO, e.g. on a computing cluster where it is not installed.
:::

## Galactic absorption

Unless a value is given, the absorbing column towards each cluster is taken from the HI4PI survey. By default, only the few rows of the all-sky map around the target are downloaded when needed (about 2 seconds) and the result is cached. If you prefer to work offline, the column density map (about 50 MB) can be downloaded once as follows:

```python
>>> import profiterol as pf
>>> pf.data.download_auxiliary("hi4pi")
```

It is kept in `~/.profiterol/auxiliary`, or in the folder given by the `PROFITEROL_AUXILIARY` environment variable.

## Building the documentation

The documentation is built with Sphinx and the Furo theme:

```bash
pip install -e ".[docs]"
cd docs
make html
```

The pages are written to `docs/build/html`.
