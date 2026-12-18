# Profiles

The profiles available for the slots of a [`Cluster`](../api/models.md), with their parameters, units and defaults. Radii are in kpc. A parameter without a default must be given a value, a prior or a tie. The amplitude of a generic shape takes the units of the slot it is put in ($\mathrm{cm^{-3}}$ for density, keV for temperature, $\mathrm{keV\,cm^{-3}}$ for pressure, $Z_\odot$ for metallicity, none for clumping). The formulae are given in [The cluster model](../explanation/model.md).

## Generic shapes

These fit any slot.

**`Constant(norm)`**: a uniform value.

| parameter | units | default | description |
|---|---|---|---|
| `norm` | slot | – | value |

**`Beta(norm, rc, beta)`**: the $\beta$ model, $f_0[1 + (r/r_\mathrm{c})^2]^{-3\beta/2}$.

| parameter | units | default | description |
|---|---|---|---|
| `norm` | slot | – | central value |
| `rc` | kpc | – | core radius |
| `beta` | – | 2/3 | slope |

**`gNFW(norm, rs, alpha, beta, gamma)`**: the generalised NFW profile; the slopes default to the universal pressure profile of Arnaud et al. (2010).

| parameter | units | default | description |
|---|---|---|---|
| `norm` | slot | – | normalisation |
| `rs` | kpc | – | scale radius |
| `alpha` | – | 1.051 | intermediate slope |
| `beta` | – | 5.4905 | outer slope |
| `gamma` | – | 0.3081 | inner slope |

**`Piecewise(radii, values)`**: free values at fixed radii, interpolated linearly in log–log and constant beyond the first and the last node.

| parameter | units | default | description |
|---|---|---|---|
| `radii` | kpc | – | node radii, increasing (fixed) |
| `values` | slot | – | values at the nodes, e.g. `priors.uniform(1, 30, shape=len(radii))` |

## Density

**`density.Vikhlinin06(ne0, rc, alpha, beta, rs, gamma, epsilon, ne02, rc2, beta2)`**: the density model of Vikhlinin et al. (2006). With the defaults, the cusp, the steepening and the second core are switched off.

| parameter | units | default | description |
|---|---|---|---|
| `ne0` | $\mathrm{cm^{-3}}$ | – | density normalisation |
| `rc` | kpc | – | core radius |
| `alpha` | – | 0 | inner cusp slope |
| `beta` | – | 2/3 | $\beta$ slope |
| `rs` | kpc | – | steepening radius |
| `gamma` | – | 3 | width of the steepening |
| `epsilon` | – | 0 | outer steepening |
| `ne02` | $\mathrm{cm^{-3}}$ | 0 | second-core normalisation |
| `rc2` | kpc | 1 | second-core radius |
| `beta2` | – | 2/3 | second-core slope |

**`density.MultiBeta(n, ne0, rc, beta, common=(), mode="linear")`**: $n$ $\beta$ models, added in density (`mode="linear"`) or in $n_\mathrm{e}^2$ (`mode="quadrature"`, the published double $\beta$ model for $n = 2$); the core radii are kept in increasing order.

| parameter | units | default | description |
|---|---|---|---|
| `ne01`, `ne02` | $\mathrm{cm^{-3}}$ | – | central densities |
| `rc1`, `rc2` | kpc | – | core radii |
| `beta1`, `beta2` | – | 2/3 | slopes |

## Temperature

**`temperature.Vikhlinin06(T0, rcool, acool, tmin, rt, a, b, c)`**: the temperature model of Vikhlinin et al. (2006). With the defaults, the profile is flat.

| parameter | units | default | description |
|---|---|---|---|
| `T0` | keV | – | temperature normalisation |
| `rcool` | kpc | – | cool-core radius |
| `acool` | – | 2 | cool-core slope |
| `tmin` | – | 1 | ratio of the central temperature to `T0` |
| `rt` | kpc | – | transition radius |
| `a` | – | 0 | inner slope |
| `b` | – | 2 | width of the transition |
| `c` | – | 0 | outer slope |

## Pressure

**`pressure.SelfSimilar(m500, family, flavor, ...)`**: the self-similar pressure profile of a cluster of mass $M_{500}$, with the shape and scaling of a published calibration. The defaults of the shape parameters are those of the chosen family and flavour, here for the default, the universal pressure profile of Arnaud et al. (2010) (`family="A10"`, `flavor="upp"`).

| parameter | units | default | description |
|---|---|---|---|
| `m500` | $M_\odot$ | – | mass within $R_{500}$ |
| `p0` | – | 8.403 | normalisation, in units of $P_{500}$ |
| `c500` | – | 1.177 | concentration, $R_{500}/r_\mathrm{s}$ |
| `alpha` | – | 1.051 | intermediate slope |
| `beta` | – | 5.4905 | outer slope |
| `gamma` | – | 0.3081 | inner slope |

The available families and flavours, with their values, are printed by `pf.profiles.pressure.SelfSimilar.zoo()`:

```python
>>> pf.profiles.pressure.SelfSimilar.zoo()
A10  Arnaud et al. 2010, A&A 517, A92
       flavor        P0    c500   gamma   alpha    beta      ap
       upp        8.403   1.177  0.3081   1.051  5.4905    0.12
       cc         3.249   1.128  0.7736  1.2223  5.4905    0.12
       md         3.202   1.083  0.3798  1.4063  5.4905    0.12
P13  Planck Collaboration Int. V 2013, A&A 550, A131
       flavor        P0    c500   gamma   alpha    beta      ap
       upp         6.41    1.81    0.31    1.33    4.13    0.12
       cc         11.82     0.6    0.31    0.76    6.58    0.12
       ncc         4.72    2.19    0.31    1.82    3.62    0.12
...
```

## Clumping

**`clumping.PowerLaw(delta, r0, slope)`**: a clumping factor rising as a power law, $C = 1 + \delta\,(r/r_0)^{s}$.

| parameter | units | default | description |
|---|---|---|---|
| `delta` | – | – | excess over one at `r0` |
| `r0` | kpc | – | pivot radius |
| `slope` | – | 2 | slope of the excess |
