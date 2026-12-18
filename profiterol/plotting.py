"""Figures of a fit (matplotlib, imported only when they are drawn).

- `brightness(fit)`: per observation and band, the surface brightness of
  the counts and of the model (16-84% band), the background, and the
  residuals; annuli grouped for display to at least `min_counts` counts;
- `profiles(fit, r)`: the 3D profiles (ne, Te, Pe, K) with their range;
- `corner(fit)`: the posterior of the chosen parameters (default: those
  of the model), weighted, with 68% and 95% contours;
- `compton_y(fit)`: per Compton-y observation, the y profile of the data
  (mean and the square root of the diagonal of the covariance) and of
  the model (16-84% band), with the residuals.

Each returns the matplotlib Figure; `Fitter.plot_*` call them.
"""

import numpy as np

from .fitter.checks import predict

INK, MODEL, BACKGROUND = "#1f1f1f", "#2a6fb0", "#8a8a8a"
LABELS = {
    "ne": r"$n_e$ [cm$^{-3}$]",
    "Te": r"$k_BT$ [keV]",
    "Pe": r"$P_e$ [keV cm$^{-3}$]",
    "K": r"$K$ [keV cm$^2$]",
    "Z": r"$Z$ [Z$_\odot$]",
    "C": r"$C$",
    "ne_x": r"$\sqrt{C}\,n_e$ [cm$^{-3}$]",
}


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        raise ImportError("The figures need matplotlib.") from None
    return plt


def _groups(counts, min_counts):
    """Consecutive annuli grouped to at least `min_counts` counts."""
    groups, cur = [], []
    for i in range(counts.size):
        cur.append(i)
        if counts[cur].sum() >= min_counts:
            groups.append(cur)
            cur = []
    if cur:
        if groups:
            groups[-1] += cur
        else:
            groups.append(cur)
    return groups


def brightness(fit, min_counts=25, nsamples=500, seed=0):
    """Plot the brightness of the counts and the model, with residuals."""
    plt = _pyplot()
    obsl = [o for o in fit.observations if hasattr(o, "counts")]
    if not obsl:
        raise ValueError("No X-ray observation to plot.")
    pred = predict(fit, nsamples, seed)
    ncol = max(len(o.bands) for o in obsl)
    fig = plt.figure(figsize=(3.1 * ncol, 5.6 * len(obsl)))
    subs = np.atleast_1d(fig.subfigures(len(obsl), 1, hspace=0.06))
    for sf, obs in zip(subs, obsl):
        axes = sf.subplots(2, ncol, sharex=True, squeeze=False,
                           gridspec_kw=dict(height_ratios=[3, 1],
                                            hspace=0.08, wspace=0.3))
        draws = pred[obs.id]["draws"]
        bkg = pred[obs.id]["background"]
        bkg = bkg if bkg.ndim == 2 else bkg[len(bkg) // 2]
        edges = obs.edges
        for b, (lo, hi) in enumerate(obs.bands):
            ax, rx = axes[0, b], axes[1, b]
            c, ea = obs.counts[b], obs.exposure_area[b]
            g = _groups(np.where(ea > 0, c, 0.0), min_counts)
            r0 = np.array([edges[i[0]] for i in g])
            r1 = np.array([edges[i[-1] + 1] for i in g])
            rc = np.sqrt(np.maximum(r0, 0.5 * r1[0]) * r1)
            n = np.array([c[i].sum() for i in g])
            e = np.array([ea[i].sum() for i in g])
            m = np.array([draws[:, b][:, i].sum(axis=1) for i in g]).T
            mb = np.array([bkg[b][i].sum() for i in g])
            qm = np.quantile(m, [0.16, 0.50, 0.84], axis=0)
            ok = e > 0
            ax.fill_between(rc[ok], qm[0][ok] / e[ok], qm[2][ok] / e[ok],
                            color=MODEL, alpha=0.3, lw=0)
            ax.plot(rc[ok], qm[1][ok] / e[ok], color=MODEL, lw=1.5,
                    label="model")
            ax.plot(rc[ok], mb[ok] / e[ok], color=BACKGROUND, lw=1.2,
                    ls="--", label="background")
            ax.errorbar(rc[ok], n[ok] / e[ok],
                        yerr=np.sqrt(np.maximum(n[ok], 1)) / e[ok],
                        xerr=[rc[ok] - r0[ok], r1[ok] - rc[ok]], fmt="o",
                        ms=2.5, color=INK, lw=0.8, label="data")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{obs.name}  {lo:g}-{hi:g} keV", fontsize=9)
            res = (n - qm[1]) / np.sqrt(np.maximum(qm[1], 1.0))
            rx.axhline(0.0, color=BACKGROUND, lw=0.8)
            rx.plot(rc[ok], res[ok], "o", ms=2.5, color=INK)
            rx.set_ylim(-4, 4)
            rx.set_xlabel("radius [arcsec]")
            if b == 0:
                ax.set_ylabel(r"counts s$^{-1}$ arcsec$^{-2}$")
                rx.set_ylabel(r"(data $-$ model) / $\sigma$")
            if obs is obsl[0] and b == 0:
                ax.legend(frameon=False, fontsize=8)
        for b in range(len(obs.bands), ncol):
            axes[0, b].axis("off")
            axes[1, b].axis("off")
    return fig


def compton_y(fit, nsamples=500, seed=0):
    """Plot the Compton-y profiles of data and model, with residuals."""
    plt = _pyplot()
    obsl = [o for o in fit.observations if hasattr(o, "covariance")]
    if not obsl:
        raise ValueError("No Compton-y observation to plot.")
    pred = predict(fit, nsamples, seed)
    fig, axes = plt.subplots(
        2, len(obsl), sharex="col", squeeze=False,
        figsize=(3.6 * len(obsl), 4.6),
        gridspec_kw=dict(height_ratios=[3, 1], hspace=0.08, wspace=0.35),
    )
    for k, obs in enumerate(obsl):
        ax, rx = axes[0, k], axes[1, k]
        lo, hi = obs.edges[:-1][obs.valid], obs.edges[1:][obs.valid]
        rc = np.sqrt(np.maximum(lo, 0.5 * hi[0]) * hi)
        qm = np.quantile(pred[obs.id]["draws"], [0.16, 0.50, 0.84], axis=0)
        ax.fill_between(rc, qm[0], qm[2], color=MODEL, alpha=0.3, lw=0)
        ax.plot(rc, qm[1], color=MODEL, lw=1.5, label="model")
        ax.errorbar(rc, obs.y, yerr=obs.errors, xerr=[rc - lo, hi - rc],
                    fmt="o", ms=2.5, color=INK, lw=0.8, label="data")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(obs.name, fontsize=9)
        rx.axhline(0.0, color=BACKGROUND, lw=0.8)
        rx.plot(rc, (obs.y - qm[1]) / obs.errors, "o", ms=2.5, color=INK)
        rx.set_ylim(-4, 4)
        rx.set_xlabel("radius [arcsec]")
        if k == 0:
            ax.set_ylabel("Compton $y$")
            rx.set_ylabel(r"(data $-$ model) / $\sigma$")
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("errors: diagonal of the covariance (annuli correlated)",
                 fontsize=9)
    return fig


def profiles(fit, r=None, quantities=("ne", "Te", "Pe", "K"),
             nsamples=1000, seed=0):
    """Plot the 3D profiles, median and 16-84% range, against r [kpc]."""
    plt = _pyplot()
    obs = fit.observations[0]
    kpc = fit.forward[obs.id].kpc_per_arcsec
    outer = max(o.edges[-1] for o in fit.observations) * kpc
    inner = max(min(o.edges[1] for o in fit.observations) * kpc, 1.0)
    r = np.geomspace(inner, 1.5 * outer, 200) if r is None else np.asarray(r)
    prof = fit.profiles(r, quantities=quantities, nsamples=nsamples,
                        seed=seed)
    fig, axes = plt.subplots(1, len(quantities),
                             figsize=(3.3 * len(quantities), 3.2),
                             gridspec_kw=dict(wspace=0.4), squeeze=False)
    for ax, key in zip(axes[0], quantities):
        v = prof[key]
        if v.ndim == 2:
            ax.fill_between(r, v[0], v[2], color=MODEL, alpha=0.3, lw=0)
            v = v[1]
        ax.plot(r, v, color=MODEL, lw=1.5)
        ax.axvline(outer, color=BACKGROUND, ls=":", lw=1)
        ax.set_xscale("log")
        if key not in ("Te", "C"):
            ax.set_yscale("log")
        ax.set_xlabel("r [kpc]")
        ax.set_ylabel(LABELS[key])
    fig.suptitle("median and 16-84% range; dotted: outer annulus edge",
                 fontsize=9)
    return fig


def corner(fit, parameters=None, bins=35):
    """Plot the posterior of `parameters` (default: the model's)."""
    plt = _pyplot()
    if fit.samples is None:
        raise RuntimeError("No samples: run a sampler first.")
    if parameters is None:
        model = set(fit.model.priors)
        parameters = [lab for lab in fit.labels
                      if lab.split("[")[0] in model]
    idx = [fit.labels.index(p) for p in parameters]
    s, w = np.asarray(fit.samples)[:, idx], np.asarray(fit.weights)
    lims = []
    for k in range(len(idx)):
        a, b = np.quantile(s[:, k], [0.001, 0.999], weights=w,
                           method="inverted_cdf")
        pad = 0.1 * (b - a) if b > a else 0.5 * abs(a) + 1e-12
        lims.append((a - pad, b + pad))
    n = len(idx)
    fig, axes = plt.subplots(n, n, figsize=(1.9 * n + 1, 1.9 * n + 1),
                             squeeze=False,
                             gridspec_kw=dict(hspace=0.08, wspace=0.08))
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                ax.hist(s[:, i], bins=40, range=lims[i], weights=w,
                        color=MODEL, histtype="stepfilled", alpha=0.5)
                qs = np.quantile(s[:, i], [0.16, 0.5, 0.84], weights=w,
                                 method="inverted_cdf")
                for k, x in enumerate(qs):
                    ax.axvline(x, color=INK, lw=0.8,
                               ls="-" if k == 1 else "--")
                ax.set_yticks([])
                ax.set_title(
                    f"{parameters[i]} = {qs[1]:.4g}"
                    f"$_{{-{qs[1] - qs[0]:.2g}}}^{{+{qs[2] - qs[1]:.2g}}}$",
                    fontsize=8,
                )
            else:
                h, xe, ye = np.histogram2d(s[:, j], s[:, i], bins=bins,
                                           range=[lims[j], lims[i]],
                                           weights=w)
                flat = np.sort(h.ravel())[::-1]
                cum = np.cumsum(flat) / flat.sum()
                lev = sorted({flat[min(np.searchsorted(cum, p),
                                       flat.size - 1)] for p in (0.95, 0.68)})
                xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
                if len(lev) == 2 and lev[0] > 0:
                    ax.contourf(xc, yc, h.T, levels=[*lev, h.max() + 1],
                                colors=[MODEL, MODEL], alpha=0.35)
                    ax.contour(xc, yc, h.T, levels=lev, colors=[MODEL],
                               linewidths=0.8)
                ax.set_ylim(lims[i])
            ax.set_xlim(lims[j])
            ax.tick_params(labelsize=7)
            if i == n - 1:
                ax.set_xlabel(parameters[j], fontsize=8)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(parameters[i], fontsize=8)
            elif j > 0:
                ax.set_yticklabels([])
    return fig
