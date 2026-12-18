# The cluster model

This page describes the model of the cluster: the thermodynamic profiles that `profiterol` fits, how they are tied together, and the clumping of the gas. Radii are physical distances from the centre in kpc, temperatures are in keV, densities in $\mathrm{cm^{-3}}$, pressures in $\mathrm{keV\,cm^{-3}}$ and metallicities in solar units; the names of the corresponding classes and parameters are given in brackets.

## Thermodynamic closure

The intracluster medium (ICM) is described as a spherically symmetric gas at a fixed redshift $z$, with radial profiles of electron density $n_\mathrm{e}(r)$, temperature $T_\mathrm{e}(r)$, pressure $P_\mathrm{e}(r)$ and metallicity $Z(r)$.

The three thermodynamic quantities are not independent. For an ideal gas of electrons

$$
P_\mathrm{e}(r) = n_\mathrm{e}(r)\,k_\mathrm{B}T_\mathrm{e}(r),
$$

so that a model ([`Cluster`](../api/models.md)) takes exactly two of them and derives the third. Giving all three would over-determine the gas, while giving only one would leave it under-determined: both cases raise an error. Which pair to use depends on the data at hand. The $(n_\mathrm{e}, T_\mathrm{e})$ pair is the natural choice for X-ray data alone, since the emission measure constrains the density and the spectral shape the temperature. For joint fits with Sunyaev–Zeldovich (SZ) data, the $(n_\mathrm{e}, P_\mathrm{e})$ pair is more convenient, as the pressure is the quantity the SZ effect measures directly. The third combination, $(T_\mathrm{e}, P_\mathrm{e})$, is available as well.

The metallicity is a fourth profile, by default a uniform $Z = 0.3\,Z_\odot$. The entropy

$$
K(r) = k_\mathrm{B}T_\mathrm{e}(r)\,n_\mathrm{e}(r)^{-2/3}
$$

is derived from the other profiles when the results are analysed. A fifth, optional profile describes the clumping of the gas (see [Gas clumping](#gas-clumping)).

The centre of the cluster is not a parameter of the model. In a one-dimensional analysis, the centre is fixed by the extraction of the radial profiles and therefore belongs to the data ([`Data`](../api/data.md)).

## Radial profiles

Each profile is a component with named parameters. The **generic shapes** can describe any of the four quantities, with their amplitude taking the units of the quantity they are used for:

- a constant ([`Constant`](../api/profiles.md));
- the $\beta$ model ([`Beta`](../api/profiles.md); Cavaliere & Fusco-Femiano 1976),

  $$
  f(r) = f_0\left[1 + (r/r_\mathrm{c})^2\right]^{-3\beta/2};
  $$

- the generalised Navarro–Frenk–White profile ([`gNFW`](../api/profiles.md); Nagai et al. 2007),

  $$
  f(r) = \frac{f_0}{(r/r_\mathrm{s})^{\gamma}\left[1 + (r/r_\mathrm{s})^{\alpha}\right]^{(\beta-\gamma)/\alpha}},
  $$

  where $\gamma$, $\alpha$ and $\beta$ are the slopes at small, intermediate and large radii, respectively;
- a piecewise power law ([`Piecewise`](../api/profiles.md)), with free values $f_k$ at fixed radii $r_k$, interpolated linearly in $\ln f$–$\ln r$ and constant beyond the first and the last node. With the nodes spread over the radial range of the data, it can follow structure that a smooth parametric shape cannot, such as a dip in the temperature profile.

The **quantity-specific profiles** have their own parameterisation. For the density, the model of Vikhlinin et al. (2006) ([`density.Vikhlinin06`](../api/profiles.md)),

$$
n_\mathrm{e}^2(r) = n_0^2\,\frac{(r/r_\mathrm{c})^{-\alpha}}{\left[1 + (r/r_\mathrm{c})^2\right]^{3\beta - \alpha/2}}\,\frac{1}{\left[1 + (r/r_\mathrm{s})^{\gamma}\right]^{\varepsilon/\gamma}} + \frac{n_{02}^2}{\left[1 + (r/r_\mathrm{c2})^2\right]^{3\beta_2}},
$$

which adds a central cusp of slope $\alpha$ and a steepening by $\varepsilon$ around $r_\mathrm{s}$ to the $\beta$ model, plus an optional second core. Any number of $\beta$ models, added in density or in $n_\mathrm{e}^2$, is available as [`density.MultiBeta`](../api/profiles.md). For the temperature, the model of Vikhlinin et al. (2006) ([`temperature.Vikhlinin06`](../api/profiles.md)),

$$
T_\mathrm{e}(r) = T_0\,\frac{x + T_\mathrm{min}/T_0}{x + 1}\,\frac{(r/r_\mathrm{t})^{-a}}{\left[1 + (r/r_\mathrm{t})^{b}\right]^{c/b}},
\qquad x = (r/r_\mathrm{cool})^{a_\mathrm{cool}},
$$

where the first factor describes the drop of the temperature in a cool core and the second the decline at large radii.

## Self-similar pressure profiles

For the pressure, `profiterol` implements the self-similar profiles scaled by the mass $M_{500}$ ([`pressure.SelfSimilar`](../api/profiles.md)). Following Arnaud et al. (2010), the pressure is a gNFW shape in the scaled radius $x = c_{500}\,r/R_{500}$,

$$
P_\mathrm{e}(r) = \frac{P_0\,P_{500}}{x^{\gamma}\left[1 + x^{\alpha}\right]^{(\beta-\gamma)/\alpha}},
$$

with

$$
R_{500} = \left[\frac{3 M_{500}}{4\pi\,500\,\rho_\mathrm{c}(z)}\right]^{1/3},
\qquad
P_{500} = 250\,f_\mathrm{b}\,\frac{\mu}{\mu_\mathrm{e}}\,\frac{G\,\rho_\mathrm{c}(z)\,M_{500}}{R_{500}},
$$

where $\rho_\mathrm{c}(z)$ is the critical density of the Universe at the redshift of the cluster, $f_\mathrm{b}$ the baryon fraction and $\mu$ and $\mu_\mathrm{e}$ the mean molecular weights of the gas and of the electrons. These, together with $P_0$, $c_{500}$, the three slopes and the pivot mass, are taken from a published calibration (a *family*, possibly with several *flavours*, e.g. for different subsamples). Some calibrations also add a dependence of $P_{500}$ on mass and redshift beyond the self-similar one, a factor

$$
\left(\frac{M_{500}}{M_\mathrm{piv}}\right)^{a_\mathrm{P}} E(z)^{e_\mathrm{P}}\,(1+z)^{z_\mathrm{P}},
$$

and a similar dependence of the slopes. The available families are those of Arnaud et al. (2010), Planck Collaboration (2013), McDonald et al. (2014), Gupta et al. (2017), Ghirardini et al. (2019), Muñoz-Echeverría et al. (2025), Melin & Pratt (2023), Pointecouteau et al. (2021), Bourdin et al. (2017), He et al. (2021), Sayers et al. (2023) and Battaglia et al. (2012, as refitted by Sayers et al. 2023), with 30 flavours in all. The values of each family are the defaults of $P_0$, $c_{500}$, $\alpha$, $\beta$ and $\gamma$, each of which can be freed.

## Gas clumping

A spherical model describes the gas through its mean density $\langle n_\mathrm{e}\rangle$ in each shell. The real ICM, however, is not smooth: overdense clumps, e.g. infalling groups or gas stripped from them, that are too faint to be detected and masked remain within the shells. Since the X-ray emission goes as the square of the density, these raise the brightness of a shell by the clumping factor

$$
C(r) = \frac{\langle n_\mathrm{e}^2\rangle}{\langle n_\mathrm{e}\rangle^2} \geq 1,
$$

so that the density inferred from X-ray data alone is $\sqrt{C}\,\langle n_\mathrm{e}\rangle$ rather than $\langle n_\mathrm{e}\rangle$. Hydrodynamical simulations indicate that the clumping is small in the inner regions of clusters and grows towards their outskirts, where it can bias the density, and therefore the gas mass and the entropy, appreciably.

In `profiterol`, the clumping factor is an optional profile of the cluster model (the `clumping` slot of [`Cluster`](../api/models.md)). When it is given, the density profile describes the mean density, which sets the pressure and the entropy, while the X-ray emission of each shell is computed for $C\,n_\mathrm{e}^2$ (see [Projection](forward.md#projection)). Besides the generic shapes, which can describe $C(r)$ as well, a power-law excess over a smooth gas ([`clumping.PowerLaw`](../api/profiles.md)),

$$
C(r) = 1 + \delta\,(r/r_0)^{s},
$$

is available, where $\delta$ is the excess at a pivot radius $r_0$ and $s$ its slope. By default, there is no clumping ($C = 1$).

:::{important}
X-ray data alone cannot tell the clumping from the density: any $C(r)$ is absorbed by a different $n_\mathrm{e}(r)$ with the same $C\,n_\mathrm{e}^2$, and so fits the counts equally well. A free clumping factor is therefore constrained only by its prior, unless data with a different dependence on the density enter the fit. The SZ effect, which is linear in $n_\mathrm{e}$, is the natural choice.
:::

The clumps are also expected to be cooler than the surrounding gas, which biases the spectroscopic temperature as well. This is not modelled: the temperature profile is that of the emission-weighted gas.

The works cited on this page are listed in the [references](references.md).
