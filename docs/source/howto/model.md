# Build a cluster model

This guide shows how to define the model of the cluster: its redshift, the pair of thermodynamic profiles that describe the gas, the metallicity and the cosmology. The physics behind it is described in [The cluster model](../explanation/model.md), and every available profile, with its parameters, is listed in [Profiles](../reference/profiles.md).

## Define the cluster

A [`Cluster`](../api/models.md) takes its redshift and exactly two of the `density`, `temperature` and `pressure` profiles. The third is derived from the ideal gas law, $P_\mathrm{e} = n_\mathrm{e}\,k_\mathrm{B}T_\mathrm{e}$:

```python
>>> import profiterol as pf
>>> P = pf.priors
>>> model = pf.models.Cluster(
...     z=1.132,
...     density=pf.profiles.density.Vikhlinin06(ne0=P.loguniform(1e-3, 1.0),
...                                             rc=P.loguniform(5.0, 1000.0),
...                                             rs=P.loguniform(200.0, 5000.0)),
...     pressure=pf.profiles.pressure.SelfSimilar(m500=P.loguniform(1e14, 1e15)),
...     metallicity=P.uniform(0.1, 0.6))
```

Giving all three profiles over-determines the gas, while giving only one leaves it under-determined. Both raise an error:

```python
>>> pf.models.Cluster(z=1.0, density=..., temperature=..., pressure=...)
ValueError: density, temperature and pressure are all given: the gas is over-determined (Pe = ne kTe). Give exactly two.
```

Printing a cluster lists its profiles and the state of each parameter:

```python
>>> print(model)
Cluster at z = 1.132 (flat LambdaCDM 70/0.3), temperature derived from Pe = ne kTe
Vikhlinin06 (density)
  ne0     [cm^-3] free (LogUniform): Density normalisation
  rc      [kpc] free (LogUniform): Core radius
  alpha   [-] fixed = 0: Inner cusp slope
  beta    [-] fixed = 0.666667: Beta slope
  rs      [kpc] free (LogUniform): Steepening radius
  gamma   [-] fixed = 3: Width of the steepening
  epsilon [-] fixed = 0: Outer steepening
  ne02    [cm^-3] fixed = 0: Second-core normalisation
  rc2     [kpc] fixed = 1: Second-core radius
  beta2   [-] fixed = 0.666667: Second-core slope
SelfSimilar (pressure), A10 upp (Arnaud et al. 2010, A&A 517, A92)
  m500  [Msun] free (LogUniform): Mass within R500
  p0    [-] fixed = 8.403: Normalisation, in units of P500
  c500  [-] fixed = 1.177: Concentration, R500 / rs
  alpha [-] fixed = 1.051: Intermediate slope
  beta  [-] fixed = 5.4905: Outer slope
  gamma [-] fixed = 0.3081: Inner slope
Constant (metallicity)
  norm [Zsun] free (Uniform): Value
```

In the fit, the parameters of the model are named after the slot of their profile, e.g. `density_rc`, `pressure_m500` or `metallicity_norm` (see [Parameter names](../reference/parameters.md)).

:::{note}
The centre of the cluster is not part of the model: in a one-dimensional analysis it is fixed by the extraction of the profiles, and therefore belongs to the data (see [Prepare the X-ray data](data.md)).
:::

## Choose the pair of profiles

The choice depends mostly on the data at hand:

- **density and temperature** is the natural pair for X-ray data alone, since the emission measure constrains the density and the spectral shape the temperature;
- **density and pressure** suits joint fits with Sunyaev–Zeldovich data, which measure the pressure directly. It also allows the self-similar pressure profiles, `pressure.SelfSimilar`, scaled by the mass of the cluster;
- **temperature and pressure** is available for completeness.

Which of two alternatives the data prefer can be decided through the evidence of the two fits (see [Compare models](inference.md#compare-models)).

## Pick the profiles

Each slot takes a profile object. The generic shapes (`Constant`, `Beta`, `gNFW` and `Piecewise`) fit any slot, with their amplitude taking the units of the slot; the profiles in `profiles.density`, `profiles.temperature` and `profiles.pressure` fit only their own. A specific profile in the wrong slot raises an error.

Most profiles have more parameters than a typical data set can constrain, with defaults that switch the extra features off. For instance, `density.Vikhlinin06` needs only `ne0`, `rc` and `rs`: its cusp, its steepening and its second core are off until their parameters are given a value or a prior. To follow structure that no smooth shape can, such as a dip in the temperature, `Piecewise` takes free values at fixed radii:

```python
>>> radii = [50.0, 100.0, 200.0, 400.0, 800.0]
>>> temperature = pf.profiles.Piecewise(radii=radii, values=P.uniform(1.0, 30.0, shape=5))
```

For the self-similar pressure, the available calibrations are listed by `pf.profiles.pressure.SelfSimilar.zoo()`. One is chosen with `family` and `flavor`, and each of its shape parameters can be freed, e.g. to fit the shape of the profile while keeping the scaling with mass:

```python
>>> pressure = pf.profiles.pressure.SelfSimilar(m500=P.loguniform(1e14, 1e15),
...                                             family="G19", flavor="cc",
...                                             c500=P.uniform(0.5, 3.0))
```

## Set the metallicity

The metallicity is an optional profile. By default, it is a uniform $0.3\,Z_\odot$. A number, a prior or a tie in its place makes it a uniform metallicity with that value, as in the example above; a profile makes it vary with radius:

```python
>>> metallicity = pf.profiles.Beta(norm=P.uniform(0.1, 1.5), rc=P.loguniform(10.0, 1000.0))
```

## Change the cosmology

The cosmology defaults to a flat $\Lambda$CDM model with $H_0 = 70\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$ and $\Omega_\mathrm{m} = 0.3$. Any `astropy` cosmology, or the name of a built-in one, can be given instead:

```python
>>> model = pf.models.Cluster(z=1.132, cosmology="Planck18", density=..., temperature=...)
```

The redshift and the cosmology are fixed: the observations precompute their geometry from them.

## Share a parameter between profiles

A profile object fills a single slot of a single cluster: using the same object twice raises an error. To share a parameter between two profiles, e.g. the core radius of the density and of the metallicity, tie one to the other instead (see [Set priors and tie parameters](priors.md#tie-parameters)):

```python
>>> metallicity.rc = P.boundto(density, "rc")
```
