# Model gas clumping

This guide shows how to add a clumping factor, $C = \langle n_\mathrm{e}^2\rangle/\langle n_\mathrm{e}\rangle^2$, to the model of the cluster. What the clumping does to the emission, and why X-ray data alone cannot measure it, is described in [Gas clumping](../explanation/model.md#gas-clumping).

## Add a clumping profile

The clumping factor is an optional slot of the [`Cluster`](../api/models.md). By default there is none ($C = 1$). A number, a prior or a tie makes it uniform; a profile, either `clumping.PowerLaw` or one of the generic shapes (e.g. `Piecewise`), makes it vary with radius:

```python
>>> model = pf.models.Cluster(z=1.132, density=..., temperature=...,
...                           clumping=pf.profiles.clumping.PowerLaw(
...                               delta=P.uniform(0.0, 1.0), r0=1000.0))
>>> print(model.clumping)
PowerLaw (clumping)
  delta [-] free (Uniform): Excess over one at r0
  r0    [kpc] fixed = 1000: Pivot radius
  slope [-] fixed = 2: Slope of the excess
```

`PowerLaw` describes a clumping factor rising as $C = 1 + \delta\,(r/r_0)^{s}$, with $\delta$ the excess over a smooth gas at the pivot radius `r0`, best kept fixed, and `slope` defaulting to 2. Its parameters are named `clumping_delta`, `clumping_r0` and `clumping_slope` in the fit.

With a clumping factor, the density profile is the mean density, which sets the pressure and the entropy, while the X-ray emission goes as $C\,n_\mathrm{e}^2$.

## Constrain it

:::{warning}
X-ray data alone cannot separate the clumping from the density. With only X-ray data in the fit, the posterior of the clumping factor is its prior, and the mean density follows from it. Use an informative prior, e.g. from simulations, or wait for data linear in the density (the Sunyaev–Zeldovich effect) to constrain it.
:::

## Get the clumping and the X-ray density

`Fitter.profiles` returns, on request, the clumping factor as `"C"` and the density seen in X-rays, $\sqrt{C}\,n_\mathrm{e}$, as `"ne_x"`:

```python
>>> prof = fit.profiles(r, quantities=("ne", "ne_x", "C"))
```

Without a clumping profile, `C` is one and `ne_x` equals `ne`.
