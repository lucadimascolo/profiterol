# Design choices

This page collects the choices behind `profiterol` that shape what it can and cannot do, and the reasons for them.

## Profiles, not images

`profiterol` models the cluster in annuli: it assumes spherical symmetry, and fits one-dimensional data. This is the regime in which most thermodynamic profiles are measured, and the one in which the forward model can be made exact (projection, masks, exposure and PSF, see [From the model to the X-ray counts](forward.md)) while remaining fast enough for nested sampling. Clusters that are far from spherical, or their substructures, call instead for a two-dimensional model, which is beyond the scope of `profiterol`.

## Bands, not annular spectra

Rather than extracting a spectrum per annulus and deprojecting the results, `profiterol` fits the counts in a handful of energy bands and many annuli at once, with a parametric (or piecewise) model of the three-dimensional profiles. This uses the counts more efficiently, and therefore reaches fainter and more distant clusters, where annular spectra would need very wide bins (see, e.g., Sanders et al. 2018). The price is a coarser spectral resolution: the information on the temperature comes from the relative counts in the bands, which are chosen for their signal-to-noise ratio rather than to resolve individual lines.

## Data and model kept apart

The observations are reduced once, around a centre that belongs to the data rather than to the model, and can then be fitted with as many models as needed. The model, on the other hand, knows nothing of the instruments: it only gives the thermodynamic profiles at any radius, and each observation turns them into its own expected counts. This is what will allow the Sunyaev–Zeldovich and radio likelihoods to join the X-ray one without changes to the model, and it is also why the same `Data` collection can be shared by several fitters, e.g. to compare models through their evidence.

## Exact likelihoods

The counts are compared with the model through their Poisson likelihood, without binning to a minimum number of counts and without Gaussian approximations, since the outer annuli, where the background dominates, hold only a few counts each. For the same reason, the goodness of fit is assessed with the exact expectation and variance of the Cash statistic rather than with its asymptotic $\chi^2$ distribution (see [Statistics](statistics.md)). Where a model term is itself an estimate, as for a background template made of a finite number of events, its uncertainty is propagated into the likelihood rather than ignored (see [The noise of the templates](background.md#the-noise-of-the-templates)).

## CIAO outside the Python environment

To avoid any conflict between the CIAO stack and the JAX one, `profiterol` never imports CIAO: its tools are run as subprocesses within a separate conda environment, and their products are stored. Fitting stored products, e.g. on a computing cluster, therefore needs neither CIAO nor the event files (see [Installation](../start/installation.md)).

## Why results may differ from earlier analyses

Several choices of `profiterol` differ from those of earlier profile-fitting codes, and are the most common reasons for a different result on the same data. Some implementations predict too many counts in partly masked annuli, which biases the density low there (see [Exposure, masks and PSF](forward.md#exposure-masks-and-psf)); some normalise the exposure maps to the on-axis effective area, which biases both the density and the temperature; and many stop the projection at the outermost annulus, neglecting the emission of the gas beyond it along the line of sight. The cosmology, the absorbing column and the abundance table also matter: by default, `profiterol` uses a flat $\Lambda$CDM model with $H_0 = 70\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$ and $\Omega_\mathrm{m} = 0.3$, the HI4PI column and the abundances of Lodders (2003).

## The name

`profiterol` stands for **PRO**file **F**itting of **I**CM **T**hermal and **E**xtended **R**adio **O**bservations using joint **L**ikelihoods.

The works cited on this page are listed in the [references](references.md).
