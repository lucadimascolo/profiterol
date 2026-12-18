"""Background templates with their own counting noise.

A background template (blank sky, ACIS stowed background, ...) is a map of
events from long observations, rescaled to the observation: in annulus i,
the map holds M_i = w_i R_i, with R_i raw template events and w_i the
scale (per chip for Chandra, ~0.16 for the ACIS stowed background). R_i is
Poisson: in small annuli (a few raw events or none) M_i is a noisy
estimate of the background, and using it as exact puts that noise in the
model.

Here the template is replaced by an estimate with less noise, in two
steps for each band:

1. a smooth model of the raw counts, rho_i = a U_i + c E_i: U_i the
   unmasked area of annulus i (the particles, not vignetted) and E_i its
   exposure times area (the sky, vignetted);
2. empirical-Bayes shrinkage (gamma-Poisson): the true expectation of
   annulus i scatters around the model, lambda_i ~ Gamma with mean rho_i
   and fractional scatter sigma (the structure the model misses: chips,
   columns, detector lines), so R_i is negative binomial with mean rho_i
   and variance rho_i + sigma^2 rho_i^2. a, c and sigma are fitted to the
   R_i by maximum likelihood, and lambda_i is estimated by its posterior
   mean,

       lambda_i = (1 / sigma^2 + R_i) / (1 / sigma^2 + rho_i) rho_i,

   with posterior variance (1 / sigma^2 + R_i) rho_i^2 / (1 / sigma^2 +
   rho_i)^2. The weight on the raw counts is rho_i sigma^2 / (1 + rho_i
   sigma^2): annuli with many template counts keep their own value, those
   with few take the model's (Clayton & Kaldor 1987 for the estimator).
   sigma -> 0 gives the smooth model, sigma -> infinity the raw template.

The estimate in the units of the map is w_i lambda_i, with w_i = M_i / R_i
(the mean scale of the annulus, from its pixels) or, where R_i = 0, the
scale of the whole band.
"""

import numpy as np
from scipy import optimize
from scipy.special import gammaln

SIGMA_RANGE = (1e-4, 10.0)


def _nb_loglike(alpha, k, rho):
    """Negative-binomial log-probability, mean rho and shape alpha."""
    return (gammaln(alpha + k) - gammaln(alpha) - gammaln(k + 1.0)
            + alpha * np.log(alpha / (alpha + rho))
            + k * np.log(np.where(rho > 0, rho, 1.0) / (alpha + rho)))


def fit_template(raw, area, exposure_area):
    """Fit the smooth model and the scatter to the raw counts of one band.

    Returns (a, c, sigma): rho_i = a area_i + c exposure_area_i. Annuli
    with no area are ignored.
    """
    raw = np.asarray(raw, float)
    area = np.asarray(area, float)
    expo = np.asarray(exposure_area, float)
    use = area > 0
    raw, area, expo = raw[use], area[use], expo[use]
    total = raw.sum()
    if total <= 0:
        return 0.0, 0.0, SIGMA_RANGE[0]
    # starting point: all particles, or all sky, whichever fits better
    a0 = total / area.sum()
    c0 = total / expo.sum()

    def unpack(x):
        return np.exp(x[0]), np.exp(x[1]), np.exp(x[2])

    def nll(x):
        a, c, sigma = unpack(x)
        rho = a * area + c * expo
        alpha = 1.0 / sigma**2
        return -np.sum(_nb_loglike(alpha, raw, rho))

    best = None
    for start in ((0.9 * a0, 0.1 * c0), (0.1 * a0, 0.9 * c0),
                  (0.5 * a0, 0.5 * c0)):
        x0 = [np.log(start[0]), np.log(start[1]), np.log(0.1)]
        bounds = [(np.log(a0) - 25.0, np.log(a0) + 5.0),
                  (np.log(c0) - 25.0, np.log(c0) + 5.0),
                  tuple(np.log(SIGMA_RANGE))]
        res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    return unpack(best.x)


def shrink(raw, scaled, area, exposure_area, fit=None):
    """Shrunk template of one band, in the units of the map.

    Returns (estimate, variance, (a, c, sigma)); `raw` and `scaled` are
    the raw and rescaled template counts per annulus.
    """
    raw = np.asarray(raw, float)
    scaled = np.asarray(scaled, float)
    area = np.asarray(area, float)
    expo = np.asarray(exposure_area, float)
    a, c, sigma = fit_template(raw, area, expo) if fit is None else fit
    rho = a * area + c * expo
    alpha = 1.0 / sigma**2
    lam = (alpha + raw) / (alpha + rho) * rho
    var = (alpha + raw) * rho**2 / (alpha + rho) ** 2
    band = scaled.sum() / raw.sum() if raw.sum() > 0 else 1.0
    w = np.where(raw > 0, scaled / np.where(raw > 0, raw, 1.0), band)
    return w * lam, w**2 * var, (a, c, sigma)
