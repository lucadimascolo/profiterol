"""Background models of an X-ray observation.

An `Xray` observation takes one of them as `background=`: an object, or
its name for the defaults (``"flat"``, ``"template"``, ``"physical"``).
Each holds its settings and its nuisance parameters; the fitter names
these `<obs id>_background_<name>` (e.g. `OBS00_background_scale`), and
they take a number (fixed), a prior (free) or a tie, as any parameter.
`AUTO` parameters get a default prior from the data when the observation
is added to a `Data` collection.

- `Flat`: a uniform surface brightness per band, times the exposure
  (vignetted, as legacy profile fits).
- `Template`: a scaled background map (blank sky: particles and the
  average sky) plus a residual uniform sky per band.
- `Physical`: a scaled map of the particle background only (ACIS stowed)
  plus the astrophysical sky of the field (`Data(sky=Sky(...))`), shared
  by the observations and folded through each one's response.

The maps of the last two are inputs of the observation (`Xray(
backgrounds=..., background_counts=...)`, made by `Chandra`); the
background object says how to model them, and what to do with their own
counting noise (`noise`, see `xray.template`).
"""

import jax.numpy as jp
import numpy as np
from jax.scipy.special import gammaln, xlogy

from ... import priors
from ...profiles.base import _describe
from ..base import AUTO
from . import template as _template

NOISES = ("auto", "raw", "model", "shrink")


def _poisson(k, mu):
    """Poisson log-probability, finite for k = mu = 0, k non-integer ok.

    A negative expectation (a sky residual below the template) has no
    probability: -inf.
    """
    out = xlogy(k, jp.maximum(mu, 0.00)) - mu - gammaln(k + 1.00)
    return jp.where(mu < 0.00, -jp.inf, out)


def _gamma_poisson(k, mu, var):
    """Poisson log-probability with mu spread as a gamma of variance var.

    The marginal is negative binomial with shape kappa = mu^2 / var; it is
    the Poisson one where var is negligible (kappa > 1e8). A negative
    expectation has no probability.
    """
    safe = jp.maximum(mu, 1e-300)
    kappa = safe**2 / jp.maximum(var, 1e-300)
    small = kappa > 1e8
    kap = jp.where(small, 1.0, kappa)
    nb = (gammaln(k + kap) - gammaln(kap) - gammaln(k + 1.00)
          + kap * jp.log(kap / (kap + safe))
          + xlogy(k, safe) - xlogy(k, kap + safe))
    out = jp.where(small, _poisson(k, mu), nb)
    return jp.where(mu < 0.00, -jp.inf, out)


class Background:
    """Base class of the background models (see the module notes).

    A background object belongs to one observation: build one for each.
    """

    kind = None
    needs_maps = False
    uses_sky = False

    def __init__(self):
        self.units = {}
        self.description = {}
        self.obs = None

    def _parameter(self, name, value, units, description):
        self.units[name] = units
        self.description[name] = description
        setattr(self, name, value)

    @property
    def parameters(self):
        """The nuisance parameters and their current values or priors."""
        return {name: getattr(self, name) for name in self.units}

    def _bind(self, obs):
        if self.obs is not None and self.obs is not obs:
            raise ValueError(
                f"This {type(self).__name__} background already belongs to "
                f"{self.obs.name}: build one for each observation."
            )
        self.obs = obs

    def setup(self, obs):
        """Resolve the defaults from the reduced data of `obs`."""

    # --- forward model: `fwd` is the XrayForward, `p` the name prefix
    def counts(self, fwd, pars, p):
        """Background counts (band, annulus) in the source annuli."""
        raise NotImplementedError

    def in_source(self, fwd, pars, p):
        """Return the background as it enters the source counts."""
        return self.counts(fwd, pars, p)

    def log_likelihood(self, fwd, source, pars, p):
        """Log-likelihood of the counts given the source counts."""
        mu = source + self.in_source(fwd, pars, p)
        return jp.sum(_poisson(fwd._counts, mu))

    def __repr__(self):
        body = ", ".join(
            f"{n}={'from the data' if v is AUTO else _describe(v)}"
            for n, v in self.parameters.items())
        return f"{type(self).__name__}({body}{self._settings()})"

    def _settings(self):
        return ""


def _outer(obs, radius):
    """Annuli starting beyond `radius` (default half of the outer edge)."""
    radius = 0.50 * obs.edges[-1] if radius is None else float(radius)
    return obs.edges[:-1] >= radius


class Flat(Background):
    """A uniform surface brightness per band, times the exposure.

    Parameters
    ----------
    level : log10 of the surface brightness per band [counts/s/arcsec^2].
        Default prior (AUTO): uniform within +/- 10 standard deviations
        around the median of the annuli beyond `radius` (legacy
        heuristic), left unset if a band has fewer than two of them with
        counts.
    factor : factor on the background in the source counts only (legacy
        `shyper`); fixed at 1.
    radius : float, optional
        For the default prior, arcsec; default half of the outer edge.

    With background maps, their counts enter the likelihood as a second
    Poisson term of the same model (legacy).

    """

    kind = "flat"

    def __init__(self, level=AUTO, factor=1.00, radius=None):
        super().__init__()
        self.radius = radius
        self._parameter("level", level, None,
                        "log10 surface brightness per band "
                        "[counts/s/arcsec^2]")
        self._parameter("factor", factor, None,
                        "factor in the source annuli (legacy shyper)")

    def setup(self, obs):
        """Default prior of `level` from the outer annuli."""
        if self.level is not AUTO:
            return
        outer = _outer(obs, self.radius)
        low, high = [], []
        for counts, ea in zip(obs.counts, obs.exposure_area):
            sel = outer & (counts > 0) & (ea > 0)
            if sel.sum() < 2:
                self.level = None  # unset: the fitter asks for a prior
                return
            sb = np.log10(counts[sel] / ea[sel])
            mid, width = np.median(sb), max(np.std(sb), 0.05)
            low.append(mid - 10.00 * width)
            high.append(mid + 10.00 * width)
        self.level = priors.uniform(np.array(low), np.array(high))

    def counts(self, fwd, pars, p):
        """10^level times the exposure area of each annulus."""
        level = jp.reshape(jp.asarray(pars[p + "level"]), (-1, 1))
        return jp.power(10.00, level) * fwd._exposure_area

    def in_source(self, fwd, pars, p):
        """Return the background times `factor`."""
        return pars[p + "factor"] * self.counts(fwd, pars, p)

    def log_likelihood(self, fwd, source, pars, p):
        """Poisson counts, plus the background maps if there are any."""
        bkg = self.counts(fwd, pars, p)
        ll = jp.sum(_poisson(fwd._counts, source + pars[p + "factor"] * bkg))
        if fwd._bkgcounts is not None:
            ll = ll + jp.sum(_poisson(fwd._bkgcounts, bkg))
        return ll


class _Mapped(Background):
    """A scaled background map, with the handling of its counting noise."""

    needs_maps = True

    def __init__(self, scale, noise, variance):
        super().__init__()
        if noise not in NOISES:
            raise ValueError(f"noise must be one of {NOISES}.")
        self.noise = noise
        self.variance = bool(variance)
        self.noise_used = None
        self.map = None
        self.map_var = None
        self.map_fit = None
        self._parameter("scale", scale, "",
                        "scale of the background map")

    def _settings(self):
        used = f" -> {self.noise_used}" if self.noise_used else ""
        return f"; noise={self.noise}{used}, variance={self.variance}"

    def setup(self, obs):
        """Set the map per annulus (raw or shrunk) and the default scale."""
        self._prepare_map(obs)
        if self.scale is AUTO:
            self.scale = obs._scale_prior()

    def _prepare_map(self, obs):
        """Set `map` (band, annulus), `map_var` (or None), `map_fit`."""
        raw = obs.bkgraw
        kind = self.noise
        if kind == "auto":
            kind = "raw" if raw is None else "shrink"
        if raw is None and kind != "raw":
            raise ValueError(
                f"{obs.name}: noise={kind!r} needs the raw template counts "
                "(background_counts)."
            )
        self.noise_used = kind
        self.map, self.map_var, self.map_fit = obs.bkgcounts, None, None
        if raw is None:
            return
        area = obs.pixels * obs.pixel**2
        maps, var, fits_ = [], [], []
        for b in range(len(obs.bkgcounts)):
            scaled = obs.bkgcounts[b]
            if kind == "raw":
                w = np.where(raw[b] > 0,
                             scaled / np.where(raw[b] > 0, raw[b], 1.0), 0.0)
                maps.append(scaled)
                var.append(w * scaled)  # w^2 R
                fits_.append(None)
                continue
            fit = None
            if kind == "model":
                a, c, _ = _template.fit_template(raw[b], area[b],
                                                 obs.exposure_area[b])
                fit = (a, c, _template.SIGMA_RANGE[0])
            est, v, fit = _template.shrink(raw[b], scaled, area[b],
                                           obs.exposure_area[b], fit)
            maps.append(est)
            var.append(v)
            fits_.append(fit)
        self.map = np.array(maps)
        self.map_var = np.array(var) if self.variance else None
        self.map_fit = fits_

    def _scaled_map(self, fwd, pars, p):
        scale = jp.reshape(jp.asarray(pars[p + "scale"]), (-1, 1))
        return scale, scale * fwd._map

    def log_likelihood(self, fwd, source, pars, p):
        """Poisson, or negative binomial with the map's uncertainty."""
        mu = source + self.counts(fwd, pars, p)
        if fwd._map_var is None:
            return jp.sum(_poisson(fwd._counts, mu))
        scale, _ = self._scaled_map(fwd, pars, p)
        return jp.sum(_gamma_poisson(fwd._counts, mu,
                                     scale**2 * fwd._map_var))


class Template(_Mapped):
    """A scaled background map plus a residual uniform sky per band.

    Parameters
    ----------
    scale : scale of the map, one value for all bands or one per band.
        Default prior (AUTO): `Chandra`, Gaussian around 1 with the
        uncertainty of the 9-12 keV scaling of the blank sky; otherwise
        uniform in [0.5, 2] per band.
    sky : residual sky surface brightness per band [counts/s/arcsec^2],
        vignetted, of either sign. Default prior (AUTO): uniform within
        +/- half the surface brightness of the annuli beyond `radius`.
        Fix it at 0 to use the map alone.
    noise : {"auto", "raw", "model", "shrink"}
        What to do with the map's own counting noise: "raw", use it as it
        is; "model", a smooth model fitted to the raw template counts;
        "shrink", each annulus's raw counts shrunk towards the model, more
        where the template has fewer counts (see `xray.template`).
        "auto": "shrink" with the raw counts, else "raw".
    variance : bool
        With the raw counts: keep the uncertainty of the map estimate in
        the likelihood (negative binomial); False: Poisson, the estimate
        taken as exact.
    radius : float, optional
        For the default prior of `sky`, arcsec.

    """

    kind = "template"

    def __init__(self, scale=AUTO, sky=AUTO, noise="auto", variance=True,
                 radius=None):
        super().__init__(scale, noise, variance)
        self.radius = radius
        self._parameter("sky", sky, None,
                        "residual sky surface brightness per band "
                        "[counts/s/arcsec^2]")

    def setup(self, obs):
        """Set the map, the default scale and the default residual sky."""
        super().setup(obs)
        if self.sky is not AUTO:
            return
        outer = _outer(obs, self.radius)
        width = []
        for counts, ea in zip(obs.counts, obs.exposure_area):
            sel = outer & (ea > 0)
            if sel.sum() < 2 or counts[sel].sum() <= 0:
                self.sky = None  # unset: the fitter asks for a prior
                return
            width.append(0.50 * counts[sel].sum() / ea[sel].sum())
        width = np.array(width)
        self.sky = priors.uniform(-width, width)

    def counts(self, fwd, pars, p):
        """Scale times the map, plus the residual sky times the exposure."""
        sky = jp.reshape(jp.asarray(pars[p + "sky"]), (-1, 1))
        return self._scaled_map(fwd, pars, p)[1] + sky * fwd._exposure_area


class Physical(_Mapped):
    """A scaled particle-background map plus the sky of the field.

    The sky is the `Sky` of the `Data` collection, shared by the
    observations, folded through this observation's response (it needs
    the rmf and arf) and vignetting.

    Parameters
    ----------
    scale : scale of the particle map; default prior as for `Template`
        (`Chandra`: of the ACIS stowed background).
    noise, variance : as for `Template`.

    """

    kind = "physical"
    uses_sky = True

    def __init__(self, scale=AUTO, noise="auto", variance=True):
        super().__init__(scale, noise, variance)

    def counts(self, fwd, pars, p):
        """Scale times the map, plus the sky times the exposure."""
        sky = jp.reshape(fwd.sky_brightness(pars), (-1, 1))
        return self._scaled_map(fwd, pars, p)[1] + sky * fwd._exposure_area


KINDS = {cls.kind: cls for cls in (Flat, Template, Physical)}


def make(background):
    """Return a background object from an object or a name."""
    if isinstance(background, Background):
        return background
    if isinstance(background, str) and background in KINDS:
        return KINDS[background]()
    raise ValueError(
        f"background must be a Background or one of {tuple(KINDS)}, not "
        f"{background!r}."
    )
