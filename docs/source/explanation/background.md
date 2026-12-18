# Background

The background of an X-ray observation has two parts: the particle background, from cosmic rays and charged particles interacting with the detector, and the astrophysical background, i.e. the emission of the Galaxy and the unresolved cosmic X-ray background (CXB). The two behave differently: the particle background is not focused by the mirrors, and is therefore not vignetted, while the astrophysical one is. `profiterol` offers three models of $B_{bi}$, which treat them with increasing detail.

## Flat

The simplest model ([`Flat`](../api/background.md)) is a uniform surface brightness per band, times the exposure and unmasked area $E_{bi}$ of each annulus,

$$
B_{bi} = 10^{\ell_b}\,E_{bi}.
$$

This is the model used by most earlier profile fits. If a background map is available, its counts in each annulus enter the likelihood as a second Poisson term with the same model. Its main limitation is that the vignetting is applied to the whole background, particles included.

## Template

The second model ([`Template`](../api/background.md)) uses a background template, i.e. a map of the expected background counts built from blank-sky fields, which includes the particles and the average sky of the blank fields, with their correct spatial distribution. To this, it adds a residual uniform sky per band, of either sign, which absorbs the difference between the sky of the field and that of the blank fields:

$$
B_{bi} = s\,M_{bi} + \sigma_b\,E_{bi},
$$

with $M_{bi}$ the counts of the template in annulus $i$, $s$ its scale (`scale`) and $\sigma_b$ the residual sky (`sky`). For *Chandra*, the blank-sky template is scaled to the observation on the 9–12 keV counts, where the particles dominate (Markevitch et al. 2003; Hickox & Markevitch 2006). The scale then has a Gaussian prior around 1, with a width that includes the counting noise of both the observation ($N_\mathrm{obs}$ counts) and the blank sky ($N_\mathrm{blank}$ counts) at 9–12 keV, and an assumed 2% systematic uncertainty,

$$
\sigma_s^2 = \frac{1}{N_\mathrm{obs}} + \frac{1}{N_\mathrm{blank}} + 0.02^2.
$$

## Physical

The third model ([`Physical`](../api/background.md)) restricts the template to the particle background alone (for ACIS, the stowed background; Hickox & Markevitch 2006), and models the astrophysical sky explicitly, as a set of spectral components ([`Sky`](../api/data.md)) that are uniform on the scale of a cluster:

$$
B_{bi} = s\,M^\mathrm{part}_{bi} + \mathcal{N}\,E_{bi}\sum_c \frac{\eta_c}{3600}\,R^{c}_b(\theta_c).
$$

Here, $\eta_c$ is the normalisation of component $c$ per $\mathrm{arcmin^2}$ (hence the factor 3600 to convert to $\mathrm{arcsec^2}$), $\theta_c$ its temperature or photon index, and $R^c_b$ its count rate in the band, computed with the response of the observation as for the cluster emission, but at $z = 0$. The components are:

- the Local Hot Bubble, an unabsorbed APEC spectrum with $kT \simeq 0.1$ keV (McCammon et al. 2002; Liu et al. 2017);
- the Galactic halo, an absorbed APEC spectrum with $kT \simeq 0.2$–$0.3$ keV (Kuntz & Snowden 2000; Henley & Shelton 2013);
- an optional hotter foreground, an absorbed APEC spectrum with $kT \simeq 0.7$ keV, switched off by default;
- the unresolved CXB, an absorbed power law with photon index 1.46 (De Luca & Molendi 2004; Moretti et al. 2009).

The parameters of the sky are physical, and therefore the same for every observation of the field, whatever the instrument: the sky is fitted once per cluster, and constrained by all the observations together. For reference, the total CXB is $\simeq 9.6\times10^{-7}\ \mathrm{photons\,keV^{-1}\,cm^{-2}\,s^{-1}\,arcmin^{-2}}$ at 1 keV (De Luca & Molendi 2004). The fraction left once the detected point sources are masked depends on the depth of the observation (see, e.g., Lehmer et al. 2012).

:::{tip}
Observations with little coverage below 1 keV cannot separate the foreground components. In such cases, priors from ROSAT (Snowden et al. 1997) or eROSITA spectra of the surroundings of the cluster are worth giving.
:::

## The noise of the templates

Background templates are made of events from long exposures (blank fields, or the detector in the stowed position), rescaled to the observation. In annulus $i$, a template therefore holds $M_i = f_i\,N_i$ counts, where $N_i$ is the number of raw template events in the annulus and $f_i$ the scale to the observation (for instance, about 0.16 for the ACIS stowed background of a 25 ks observation). Close to the cluster centre, where the annuli are small, $N_i$ is a few events or none at all. Using $M_i$ as an exact expectation, as profile-fitting codes usually do (see, e.g., Sanders et al. 2018), puts its Poisson noise directly into the model. On the other hand, replacing it with a smooth model of the template discards any real structure the template has.

`profiterol` takes a middle route between the two, which can be summarised in three steps.

**1. A smooth model of the raw template.** For each band, the raw template counts are described by a smooth model,

$$
\rho_i = a\,U_i + c\,E_i,
$$

where $U_i$ is the unmasked area of the annulus (particles, not vignetted) and $E_i$ its vignetted exposure area (sky). The true expectation $\lambda_i$ of the template in each annulus is allowed to scatter around this model, as a gamma-distributed variable with mean $\rho_i$ and fractional width $\sigma$. The parameter $\sigma$ measures how much real structure the template has beyond the smooth model. Since $N_i$ is Poisson-distributed around $\lambda_i$, its distribution, marginalised over $\lambda_i$, is a negative binomial with mean $\rho_i$ and variance $\rho_i + \sigma^2\rho_i^2$; $a$, $c$ and $\sigma$ are fitted to the raw counts by maximum likelihood.

**2. Shrinkage.** With the gamma distribution as a prior, the posterior of $\lambda_i$ given the observed $N_i$ is again a gamma distribution, with mean

$$
\hat\lambda_i = \frac{\sigma^{-2} + N_i}{\sigma^{-2} + \rho_i}\,\rho_i = w_i\,N_i + (1 - w_i)\,\rho_i,
\qquad w_i = \frac{\rho_i\,\sigma^2}{1 + \rho_i\,\sigma^2},
$$

and variance

$$
\mathrm{Var}(\lambda_i \mid N_i) = \frac{\left(\sigma^{-2} + N_i\right)\rho_i^2}{\left(\sigma^{-2} + \rho_i\right)^2}.
$$

The estimate $\hat\lambda_i$ is a weighted mean of the raw counts and of the smooth model, i.e. the raw counts *shrunk* towards the model (the empirical-Bayes estimator of Clayton & Kaldor 1987). The weight $w_i$ depends on how many template counts the annulus is expected to have compared with the scatter of the template around the model. An annulus with many template counts ($\rho_i\sigma^2 \gg 1$) keeps its own value, since its counting noise is smaller than any real structure; an annulus with few counts ($\rho_i\sigma^2 \ll 1$) takes the value of the model, since its counting noise would dominate. The two limits $\sigma \to 0$ and $\sigma \to \infty$ recover the smooth model and the raw template, respectively. The template used in the fit is then $f_i\,\hat\lambda_i$.

**3. The uncertainty of the estimate.** The shrunk template is still an estimate, with the posterior variance above. Rather than ignoring it, we keep it in the likelihood: the expected counts $\mu_{bi}$ of the annulus are treated as a gamma-distributed variable with the same mean and with the variance of the background term, $v_{bi} = s^2 f_i^2\,\mathrm{Var}(\lambda_i \mid N_i)$. Marginalising the Poisson distribution of the data over it gives a negative binomial distribution,

$$
P(k \mid \mu, v) = \frac{\Gamma(k + \kappa)}{\Gamma(\kappa)\,k!}\left(\frac{\kappa}{\kappa + \mu}\right)^{\kappa}\left(\frac{\mu}{\kappa + \mu}\right)^{k},
\qquad \kappa = \frac{\mu^2}{v},
$$

which tends to the Poisson distribution when $v \to 0$ (see Argüelles et al. 2019 for the same construction applied to Monte Carlo templates).

These choices correspond to the `noise` and `variance` options of the [`Template`](../api/background.md) and [`Physical`](../api/background.md) models: `noise="raw"` uses $M_i$ as it is, `noise="model"` uses the smooth model, and `noise="shrink"` the shrunk estimate (the default when the raw template counts are available); `variance=True` keeps the uncertainty of the estimate in the likelihood. In simulations with 0.3 to 300 template counts per annulus, the shrunk template is as accurate as the better of the smooth model and the raw counts in every regime, and $\sigma$ is recovered without bias.

The works cited on this page are listed in the [references](references.md).
