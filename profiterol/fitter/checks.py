"""Model predictions and goodness-of-fit checks of a fit.

`predict` gives the expected counts of every X-ray observation (source,
background, total) and the model y of every Compton-y observation, for
posterior draws or the best fit. `check` compares the counts with them,
per observation and band:

- the Poisson deviance (Cash statistic, C = 2 sum [mu - k + k ln(k/mu)])
  of the median prediction, with its expected value and standard
  deviation for Poisson counts of that mean (computed exactly, as in
  Kaastra 2017, A&A 605, A51): a deviance far above the expected one is a
  poor fit;
- the posterior predictive p-value: for each draw, counts are simulated
  from its prediction, and p is the fraction of draws whose simulated
  deviance exceeds that of the data (Gelman, Meng & Stern 1996); values
  near 0 flag a misfit, near 1 an over-fit.

For a Compton-y profile, one row: chi^2 = r^T C^-1 r of the median
prediction, against its mean n and standard deviation sqrt(2 n) for n
annuli, and the posterior predictive p-value with profiles simulated
from the Gaussian likelihood of each draw.
"""

import jax
import jax.numpy as jp
import numpy as np
from scipy.special import gammaln, xlogy


def _deviance(k, mu):
    """Cash statistic per bin, 2 [mu - k + k ln(k / mu)]."""
    mu = np.maximum(mu, 1e-300)
    return 2.0 * (mu - k + xlogy(k, k) - xlogy(k, mu))


def expected_deviance(mu):
    """Mean and variance of the Cash statistic of Poisson(mu) counts, per bin.

    Summed exactly over the counts, k = 0 ... mu + 12 sqrt(mu) + 20.
    """
    mu = np.atleast_1d(np.asarray(mu, float))
    kmax = int(np.ceil(mu.max() + 12.0 * np.sqrt(mu.max()) + 20.0))
    k = np.arange(kmax + 1, dtype=float)[:, None]
    m = np.maximum(mu[None], 1e-300)
    logp = xlogy(k, m) - m - gammaln(k + 1.0)
    p = np.exp(logp)
    c = _deviance(k, m)
    mean = np.sum(p * c, axis=0)
    var = np.sum(p * c**2, axis=0) - mean**2
    return mean, np.maximum(var, 0.0)


def predict(fit, nsamples=None, seed=0, q=(0.16, 0.50, 0.84)):
    """Return the expected counts per observation, band and annulus.

    Returns {observation id: dict(source, background, total, draws)}: the
    quantiles `q` over posterior draws (axis 0; after `optimize`, one row,
    the best fit) and the total of each draw (draws, band, annulus). For
    a Compton-y observation, dict(y, draws): the model y in its valid
    annuli.
    """
    draws = jp.asarray(fit._draws(nsamples, seed))
    out = {}
    for obs in fit.observations:
        fwd = fit.forward[obs.id]
        if hasattr(fwd, "compton_y"):
            y = np.asarray(jax.jit(jax.vmap(
                lambda x, fwd=fwd: fwd.compton_y(fit.extract(x))
            ))(draws))
            summary = (y[0] if fit.samples is None
                       else np.quantile(y, q, axis=0))
            out[obs.id] = dict(y=summary, draws=y)
            continue

        def one(x, fwd=fwd, obs=obs):
            pars = fit.extract(x)
            src = fwd.source_counts(pars)
            # as it enters the source annuli (e.g. times a flat `factor`)
            bkg = obs.background.in_source(fwd, pars, fwd._prefix)
            return src, bkg

        src, bkg = (np.asarray(v) for v in jax.jit(jax.vmap(one))(draws))
        total = src + bkg
        if fit.samples is None:
            summary = {k: v[0] for k, v in
                       dict(source=src, background=bkg, total=total).items()}
        else:
            summary = {k: np.quantile(v, q, axis=0) for k, v in
                       dict(source=src, background=bkg, total=total).items()}
        out[obs.id] = dict(summary, draws=total)
    return out


def check(fit, nsamples=None, seed=0):
    """Goodness of fit per observation and band (see the module notes).

    Returns a list of dicts: observation, band, number of annuli, counts,
    deviance of the median prediction, its expected value and standard
    deviation, the deviation in sigma, and the posterior predictive
    p-value (None after `optimize`: no draws).
    """
    pred = predict(fit, nsamples, seed, q=(0.50,))
    rng = np.random.default_rng(seed)
    rows = []
    for obs in fit.observations:
        if "y" in pred[obs.id]:
            rows.append(_check_y(obs, pred[obs.id]["draws"], rng))
            continue
        draws = pred[obs.id]["draws"]  # (draw, band, annulus)
        median = np.median(draws, axis=0)
        for b, band in enumerate(obs.bands):
            k = obs.counts[b]
            use = obs.exposure_area[b] > 0
            k, mu, d = k[use], median[b][use], draws[:, b][:, use]
            dev = float(np.sum(_deviance(k, mu)))
            mean, var = expected_deviance(mu)
            mean, sd = float(mean.sum()), float(np.sqrt(var.sum()))
            ppp = None
            if d.shape[0] > 1:
                rep = rng.poisson(np.maximum(d, 0.0))
                ppp = float(np.mean(
                    np.sum(_deviance(rep, d), axis=1)
                    >= np.sum(_deviance(k[None], d), axis=1)
                ))
            rows.append(dict(
                observation=obs.name, id=obs.id,
                band=tuple(float(x) for x in band), annuli=int(use.sum()),
                counts=float(k.sum()), deviance=dev, expected=mean, sd=sd,
                sigma=(dev - mean) / sd if sd > 0 else np.nan, ppp=ppp,
            ))
    return rows


def _check_y(obs, draws, rng):
    """Return the row of `check` for a Compton-y profile."""
    chol = np.linalg.cholesky(obs.covariance)

    def chi2(y, model):
        z = np.linalg.solve(chol, (y - model).T)
        return np.sum(z**2, axis=0)

    n = obs.y.size
    median = np.median(draws, axis=0)
    dev = float(chi2(obs.y, median))
    ppp = None
    if draws.shape[0] > 1:
        rep = draws + rng.standard_normal(draws.shape) @ chol.T
        ppp = float(np.mean(chi2(rep, draws) >= chi2(obs.y, draws)))
    sd = float(np.sqrt(2.0 * n))
    return dict(
        observation=obs.name, id=obs.id, band=None, annuli=n,
        counts=None, deviance=dev, expected=float(n), sd=sd,
        sigma=(dev - n) / sd, ppp=ppp,
    )


def format_check(rows):
    """Return the rows of `check` as a text table."""
    lines = [f"{'observation':12s} {'band [keV]':>11s} {'annuli':>6s} "
             f"{'counts':>8s} {'C':>8s} {'E[C] ± sd':>15s} {'σ':>6s} "
             f"{'p (PPC)':>7s}"]
    for r in rows:
        band = ("y (χ²)" if r["band"] is None
                else f"{r['band'][0]:g}-{r['band'][1]:g}")
        ppp = "-" if r["ppp"] is None else f"{r['ppp']:.2f}"
        counts = "-" if r["counts"] is None else f"{r['counts']:.0f}"
        lines.append(
            f"{r['observation']:12s} {band:>11s} {r['annuli']:6d} "
            f"{counts:>8s} {r['deviance']:8.1f} "
            f"{r['expected']:7.1f} ± {r['sd']:5.1f} {r['sigma']:6.2f} "
            f"{ppp:>7s}"
        )
    return "\n".join(lines)
