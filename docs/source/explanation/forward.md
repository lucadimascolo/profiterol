# From the model to the X-ray counts

An X-ray observation is reduced to the counts $k_{bi}$ in a set of annuli $i$ around the centre, in one or more energy bands $b$. All bands of an observation share the annuli and the masks, but each has its own exposure, response and background. The expected counts are

$$
\mu_{bi} = \sum_j C^{(b)}_{ij}\,S_{bj} + B_{bi},
$$

where $S_{bj}$ is the surface brightness of the cluster in annulus $j$ (in $\mathrm{counts\,s^{-1}\,arcsec^{-2}}$), $C^{(b)}$ is a matrix that carries the exposure, the masks and the point spread function (PSF), and $B_{bi}$ is the background. Each of these terms is described below.

## Emission tables

The X-ray emission of the ICM is that of an optically thin plasma in collisional ionisation equilibrium, which we model with the APEC code (Smith et al. 2001; Foster et al. 2012), absorbed by the Galactic interstellar medium. In XSPEC units, the normalisation of an APEC component is

$$
\eta = \frac{10^{-14}}{4\pi\left[D_\mathrm{A}(1+z)\right]^2}\int n_\mathrm{e}\,n_\mathrm{H}\,\mathrm{d}V,
$$

with $D_\mathrm{A}$ the angular-diameter distance. For each band, `profiterol` computes the count rate $R_b(T, Z)$ of a unit-normalisation spectrum observed with the instrument response, i.e. the absorbed APEC spectrum at the redshift of the cluster folded through the ancillary (ARF) and redistribution (RMF) responses and summed over the channels within the band. This is done once and for all, before the fit, with Sherpa (Freeman et al. 2001) and its XSPEC models (Arnaud 1996). The default absorption model is `tbabs` (Wilms et al. 2000), with the abundances of Lodders (2003) and the cross-sections of Verner et al. (1996).

Since the APEC spectrum is linear in the metal abundance, the rate is tabulated at $Z = 0$ and $Z = 1$ only,

$$
R_b(T, Z) = R_b^{0}(T) + Z\left[R_b^{1}(T) - R_b^{0}(T)\right],
$$

which is exact in $Z$, on a grid of temperatures between 0.01 and 60 keV, and interpolated linearly in $\ln T$ during the fit. As in MBProj2 (Sanders et al. 2018), the trace elements scale with the metallicity as well. The tables are stored on disk, under a hash of the response files, the settings and the code that builds them, and are rebuilt only when one of these changes.

## Projection

To project the model, the volume around the cluster is divided into spherical shells, each assumed to be uniform at its volume-weighted radius

$$
\bar r = \frac{3}{4}\,\frac{r_\mathrm{o}^4 - r_\mathrm{i}^4}{r_\mathrm{o}^3 - r_\mathrm{i}^3},
$$

with $r_\mathrm{i}$ and $r_\mathrm{o}$ the inner and outer radii of the shell. The volume of shell $k$ that falls within the cylinder of annulus $j$ (radii $R_\mathrm{i} < R_\mathrm{o}$), along the whole line of sight, is

$$
V_{jk} = \frac{4\pi}{3}\left[f(r_\mathrm{o}, R_\mathrm{i}) - f(r_\mathrm{o}, R_\mathrm{o}) - f(r_\mathrm{i}, R_\mathrm{i}) + f(r_\mathrm{i}, R_\mathrm{o})\right],
\qquad f(r, R) = \max(r^2 - R^2, 0)^{3/2},
$$

since $\frac{4\pi}{3}f(r, R)$ is the volume of a sphere of radius $r$ outside a cylinder of radius $R$ (see, e.g., Kriss et al. 1983). The surface brightness of the cluster in annulus $j$ is then

$$
S_{bj} = \frac{10^{-14}}{4\pi\left[D_\mathrm{A}(1+z)\right]^2}\,\frac{1}{(n_\mathrm{e}/n_\mathrm{H})\,A_j}\sum_k V_{jk}\,C_k\,n_{\mathrm{e},k}^2\,R_b(T_k, Z_k),
$$

with $A_j$ the area of the annulus, $C_k$ the clumping factor of the shell (one without clumping) and $n_\mathrm{e}/n_\mathrm{H} = 1.2$.

The shells follow the annuli: each annulus is split into $n_\mathrm{sub} = 4$ shells (`nsub`), so that the edges of the annuli are also edges of the shells. Beyond the outermost annulus, the shells continue geometrically, with the ratio of the last inner shell, up to ten times its radius (`extend`). These outer shells carry the emission from the gas beyond the data along the line of sight. Neglecting it, i.e. stopping the shells at the outermost annulus, would underestimate the brightness of the outer annuli by several tens of per cent for typical cluster profiles. With the default settings, the projection of a $\beta$ model is accurate to better than 0.5% in every annulus.

## Exposure, masks and PSF

The images of each band are binned on a common sky grid. For a pixel $p$ with exposure $t_p$ (in seconds, including the vignetting and the chip gaps) and area $\Delta^2$, the matrix $C^{(b)}$ that maps the surface brightness in each annulus to the expected counts is

$$
C_{ij} = \sum_{p\,\in\,i,\ \mathrm{unmasked}} t_p\,\Delta^2\,\left(\mathcal{P}_p * \mathbb{1}_j\right)(p),
$$

where $\mathbb{1}_j$ is the indicator image of annulus $j$ and $\mathcal{P}_p$ is the PSF at pixel $p$. In words, $C_{ij}$ is the number of counts that a uniform unit surface brightness in annulus $j$ would produce in the unmasked pixels of annulus $i$, once blurred by the PSF. Without a PSF, the matrix is diagonal, and $C_{ii}$ is the exposure times the unmasked area of the annulus.

The only approximation in this expression is that the surface brightness is uniform within each annulus, which is the same assumption behind the profile itself. Masked pixels and pixels with low exposure (by default, below 5% of the maximum, `minexp`) are dropped from both the counts and the model, so that partly masked annuli are treated exactly.

:::{note}
Several earlier implementations multiply the emission of the full annulus by the mean exposure of its unmasked pixels. For an annulus of which only a fraction $f$ is unmasked, this predicts $1/f$ times too many counts, and biases the density low by $\sqrt{f}$ there.
:::

The PSF of *Chandra* degrades with the distance from the optical axis. `profiterol` therefore accepts several PSFs for each band, simulated at different positions in the field: each pixel takes the PSF of the nearest position (i.e. the field is split into Voronoi zones), and the matrix is computed zone by zone with FFT convolutions on cut-outs. It is computed once per band and stored.

## Effective-area cross-calibration

When observations from different instruments, or from different epochs of the same instrument, are combined, their effective areas need not agree. Each observation has two parameters that modify its ARF as

$$
A'(E) = \mathcal{N}\,A(E)\,\left(\frac{E}{E_0}\right)^{\Gamma},\qquad E_0 = 2\ \mathrm{keV},
$$

where $\mathcal{N}$ (`calibration`) scales all count rates and the tilt $\Gamma$ (`tilt`) changes the shape of the response, and therefore the inferred temperature. Since the tilt enters the energy integral of every rate, rebuilding the tables at each step of the fit would be prohibitive. Instead, we build the tables for $\Gamma = \pm\delta$ ($\delta = 0.1$) besides $\Gamma = 0$, and interpolate the logarithm of each rate quadratically,

$$
\ln R(\Gamma) = \ln R_0 + \frac{g}{2}\left(\ln R_+ - \ln R_-\right) + \frac{g^2}{2}\left(\ln R_+ - 2\ln R_0 + \ln R_-\right),\qquad g = \Gamma/\delta.
$$

Both parameters are fixed to their reference values ($\mathcal{N} = 1$, $\Gamma = 0$) by default. Indeed, an absolute tilt is fully degenerate with the temperature: one instrument has to be taken as the reference, and the others calibrated against it. The published comparisons give reasonable priors: for instance, ACIS temperatures are higher than XMM-Newton pn ones by about 7, 16 and 23% at 2, 5 and 10 keV (Schellenberger et al. 2015), and eROSITA ones lower than those of ACIS and EPIC (Migkas et al. 2024).

## Galactic absorption

The absorbing column density towards the cluster is by default the HI4PI value (HI4PI Collaboration 2016), taken as the mean of the HEALPix pixels within $0.1^\circ$ of the centre. Optionally, the contribution of molecular hydrogen can be added following Willingale et al. (2013),

$$
N_\mathrm{H} = N_\mathrm{HI} + 2N_\mathrm{H_2},\qquad
N_\mathrm{H_2} = 7.2\times10^{20}\left[1 - \exp\left(-\frac{N_\mathrm{HI}\,E(B-V)}{3\times10^{20}}\right)\right]^{1.1}\ \mathrm{cm^{-2}},
$$

with the reddening $E(B-V)$ of Schlegel et al. (1998).

The works cited on this page are listed in the [references](references.md).
