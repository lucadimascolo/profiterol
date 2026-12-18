"""Compton-y profiles from maps of the thermal SZ effect.

The data are maps of the Compton parameter y, taken as correct
measurements of y (non-relativistic: the relativistic corrections are
left to the code that made the maps): e.g. posterior samples of the
models of interferometric or single-dish data fitted with `eszee`. The
maps are averaged in annuli around the centre of the `Data` collection
when the observation is added to it, over the unmasked pixels where every
map is finite; the samples give the mean and covariance of the
annulus averages, and the likelihood is Gaussian in them::

    y_j   = (sigma_T / m_e c^2) sum_k V_jk Pe_k / A_j
    m_i   = calibration × sum_j R_ij y_j / a_i
    R_ij  = sum over unmasked pixels p of annulus i of
            pixel area × (beam * ring_j)(p)

with V the shell-to-annulus volumes (as for the X-ray profiles), A_j the
full area of annulus j, a_i the unmasked area of annulus i and ring_j its
indicator image. Without a beam (the default: the maps are models of the
intrinsic sky), R is diagonal and m_i = calibration × y_i. With a beam,
the rings j are those of a model grid that covers what the beam brings
into the annuli: the annuli, plus a disc inside the inner edge (when it
is above 0) and rings out to the outer edge plus the kernel half-width,
all split into rings no wider than FWHM/6 (nor than a pixel), since the
model is uniform within each ring. Pe is the mean
electron pressure: the y signal is linear in it, so gas clumping does not
enter.

The posterior of the maps stands in for the likelihood of the y profile:
exact for a flat prior on the maps and a Gaussian posterior, an
approximation otherwise. The annulus averages of neighbouring pixels are
strongly correlated, and scales the data do not constrain scatter widely
across the samples: the full covariance weighs both correctly, which a
per-pixel error would not. It needs more samples than annuli (many more,
for a stable inverse).
"""

import warnings

import jax.numpy as jp
import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS
from jax.scipy.linalg import solve_triangular

from ..data.base import External
from ..data.images import _image, _pixel_scale, _psf_matrix, _wcs
from ..data.regions import pixel_mask, read_regions
from ..geometry import Shells

KPC_CM = (1.00 * u.kpc).to_value(u.cm)
SIGMA_T = 6.6524587321e-25  # Thomson cross-section [cm^2]
ME_C2 = 510.99895000  # electron rest energy [keV]
Y_PER_PE = SIGMA_T / ME_C2  # y per keV cm^-3 per cm of path [cm^2 / keV]


def _read_maps(maps, wcs):
    """Return the maps as an array (map, y, x) and their header."""
    if isinstance(maps, np.ndarray):
        if wcs is None:
            raise ValueError("Maps given as an array need their wcs.")
        header = wcs.to_header() if isinstance(wcs, WCS) else wcs
        if not isinstance(header, fits.Header):
            raise TypeError("wcs must be an astropy WCS or a FITS header.")
        cube = np.asarray(maps, dtype=float)
    elif isinstance(maps, (list, tuple)):
        if not maps:
            raise ValueError("No maps given.")
        if wcs is not None:
            raise ValueError("Maps from FITS files take their own WCS.")
        planes = [_image(m, "maps") for m in maps]
        header = planes[0][1]
        cube = np.array([p[0] for p in planes])
        if cube.ndim != 3:
            raise ValueError("Each map in a list must be a 2D image.")
    else:
        if wcs is not None:
            raise ValueError("Maps from FITS files take their own WCS.")
        cube, header = _image(maps, "maps")
    if cube.ndim == 2:
        cube = cube[None]
    if cube.ndim != 3:
        raise ValueError("The maps must be 2D images or a 3D cube.")
    return cube, header


def _gaussian_beam(fwhm, pixel):
    """Normalised image of a circular Gaussian beam (FWHM in arcsec)."""
    sigma = fwhm / np.sqrt(8.00 * np.log(2.00)) / pixel
    half = max(int(np.ceil(5.00 * sigma)), 1)
    y, x = np.indices((2 * half + 1, 2 * half + 1)) - half
    kernel = np.exp(-0.50 * (x**2 + y**2) / sigma**2)
    return kernel / kernel.sum()


def _fwhm(kernel):
    """FWHM of a Gaussian with the second moment of `kernel`, in pixels."""
    y, x = np.indices(kernel.shape)
    w = kernel / kernel.sum()
    yc, xc = np.sum(w * y), np.sum(w * x)
    var = 0.50 * np.sum(w * ((y - yc) ** 2 + (x - xc) ** 2))
    return np.sqrt(8.00 * np.log(2.00) * max(var, 0.00))


def _beam_image(beam, pixel):
    """Normalised beam image, checked against the pixels of the maps."""
    if isinstance(beam, np.ndarray):
        kernel = np.asarray(beam, dtype=float)
    else:
        kernel, head = _image(beam, "beam")
        if "CDELT2" in head or "CD2_2" in head:
            scale = _pixel_scale(head, "beam")
            if not np.isclose(scale, pixel, rtol=1e-6):
                raise ValueError(
                    f"Beam pixels ({scale:.4g} arcsec) differ from the "
                    f"map pixels ({pixel:.4g} arcsec)."
                )
    if kernel.ndim != 2:
        raise ValueError("The beam image must be 2D.")
    kernel = np.where(np.isfinite(kernel), kernel, 0.00)
    if kernel.sum() <= 0:
        raise ValueError("The beam image has no positive values.")
    return kernel / kernel.sum()


class ComptonY(External):
    """A Compton-y profile, from maps of y.

    Parameters
    ----------
    samples : str, HDU, sequence or array
        Posterior samples of the y map: a FITS file or HDU holding a cube
        (samples along the first axis), a list of 2D FITS maps, or a 3D
        array with `wcs`. The annulus averages of every sample give the
        mean profile and its full covariance.
    quantiles : str, HDU, sequence or array
        In place of `samples`, when only percentile maps exist: the 16th,
        50th and 84th percentile maps, in this order (in the same forms).
        The median map gives the profile and the 16-84 maps a diagonal
        error, half their difference averaged in each annulus (which
        takes the pixels of an annulus as fully correlated). An
        approximation: use few, wide annuli.
    radial_edges : array
        Edges of the annuli, in arcsec, increasing from 0 or above.
    wcs : WCS or Header, optional
        The WCS of maps given as an array.
    beam : float, str, HDU or array, optional
        None (default): the maps are models of the intrinsic sky. A FWHM
        in arcsec (circular Gaussian) or a beam image with the pixels of
        the maps: the maps are smoothed by it, and so is the model.
    masks : sequence, optional
        Regions to exclude (ds9 region files and/or shapes), on top of
        the shared masks of the data.
    calibration : float or prior
        Factor on the model (e.g. the flux scale of the data): default 1
        (fixed); free it with a prior to marginalise over it.
    nsub, extend : int, float
        Shells per annulus and outer extent of the shells, in units of
        the outer radius of the model annuli
        (`geometry.Shells.from_annuli`).
    name : str, optional
        Name of the observation.

    """

    def __init__(self, samples=None, quantiles=None, radial_edges=None,
                 wcs=None, beam=None, masks=(), calibration=1.00, nsub=4,
                 extend=10.00, name=None):
        super().__init__(name)
        if (samples is None) == (quantiles is None):
            raise ValueError("Give either samples or quantiles maps.")
        if radial_edges is None:
            raise ValueError("Give the annulus edges (radial_edges).")
        self.kind = "samples" if quantiles is None else "quantiles"
        self.beam = beam
        self.nsub = nsub
        self.extend = extend
        maps = samples if quantiles is None else quantiles
        self._maps, self._header = _read_maps(maps, wcs)
        if self.kind == "quantiles" and self._maps.shape[0] != 3:
            raise ValueError(
                "quantiles needs three maps: the 16th, 50th and 84th "
                "percentiles."
            )
        if self.kind == "samples" and self._maps.shape[0] < 2:
            raise ValueError("samples needs several sample maps.")
        edges = np.asarray(radial_edges, dtype=float)
        if edges.ndim != 1 or edges.size < 2 or edges[0] < 0:
            raise ValueError("radial_edges must be a 1D array of radii >= 0.")
        if np.any(np.diff(edges) <= 0):
            raise ValueError("radial_edges must be increasing.")
        self.edges = edges
        self._shapes = []
        for m in masks:
            if isinstance(m, (str, bytes)) or hasattr(m, "__fspath__"):
                self._shapes += read_regions(m)
            else:
                self._shapes.append(m)
        self._parameter("calibration", calibration, "",
                        "factor on the model y")

    # --- reduction (Data.add_observation)
    def setup(self, data):
        """Average the maps in annuli around the centre of `data`.

        The shared masks of `data` are added to those of the observation.
        """
        own = list(self._shapes)
        self._shapes = list(data.masks) + own
        try:
            self._setup(data)
        except Exception:
            self._shapes = own
            raise

    def _setup(self, data):
        self.center = data.center
        cube, header = self._maps, self._header
        shape = cube.shape[1:]
        wcs = _wcs(header)
        pixel = _pixel_scale(header, "maps")
        masked = pixel_mask(self._shapes, wcs, shape)
        cx, cy = wcs.world_to_pixel(self.center)
        yy, xx = np.indices(shape)
        rad = np.hypot(xx - cx, yy - cy) * pixel
        ring = np.digitize(rad, self.edges) - 1
        ring[(rad < self.edges[0]) | (rad >= self.edges[-1])] = -1

        nann = self.edges.size - 1
        good = np.all(np.isfinite(cube), axis=0) & ~masked
        use = good & (ring >= 0)
        weight = np.where(use, pixel**2, 0.00)
        unmasked = np.bincount(ring[use], weights=weight[use],
                               minlength=nann)
        valid = unmasked > 0
        if not valid.any():
            raise ValueError(f"{self.name}: no unmasked pixel in the annuli.")
        averages = np.array([
            np.bincount(ring[use], weights=m[use], minlength=nann)
            * pixel**2 for m in cube
        ])[:, valid] / unmasked[valid]

        if self.beam is None:
            response = np.diag(unmasked)
            model_edges = self.edges
        else:
            kernel = (_gaussian_beam(float(self.beam), pixel)
                      if np.isscalar(self.beam)
                      else _beam_image(self.beam, pixel))
            model_edges = self._model_edges(
                0.50 * max(kernel.shape) * pixel,
                max(_fwhm(kernel) * pixel / 6.00, pixel),
            )
            source = np.digitize(rad, model_edges) - 1
            source[rad >= model_edges[-1]] = -1
            response = _psf_matrix(ring, weight, kernel, nann,
                                   source=source,
                                   nsource=model_edges.size - 1)

        if self.kind == "samples":
            nvalid = int(valid.sum())
            if averages.shape[0] <= nvalid + 1:
                raise ValueError(
                    f"{self.name}: {averages.shape[0]} samples for "
                    f"{nvalid} annuli: the covariance needs more samples "
                    "than annuli (many more, for a stable inverse)."
                )
            if averages.shape[0] < 10 * nvalid:
                warnings.warn(
                    f"{self.name}: {averages.shape[0]} samples for "
                    f"{nvalid} annuli; the inverse covariance is noisy "
                    "with fewer than ~10 samples per annulus.",
                    stacklevel=3,
                )
            self.y = averages.mean(axis=0)
            self.covariance = np.atleast_2d(np.cov(averages, rowvar=False))
        else:
            self.y = averages[1]
            sigma = 0.50 * (averages[2] - averages[0])
            if np.any(sigma <= 0):
                raise ValueError(
                    f"{self.name}: the 84th percentile map is not above "
                    "the 16th in every annulus: check the order of the "
                    "maps (16th, 50th, 84th)."
                )
            self.covariance = np.diag(sigma**2)
        try:
            np.linalg.cholesky(self.covariance)
        except np.linalg.LinAlgError:
            raise ValueError(
                f"{self.name}: the covariance of the annulus averages is "
                "singular: use fewer or wider annuli, or more samples."
            ) from None
        self.sample_profiles = averages if self.kind == "samples" else None
        self.valid = valid
        self.unmasked = unmasked
        self.response = response[valid] / unmasked[valid, None]
        self.model_edges = model_edges
        self.area = np.pi * (self.edges[1:] ** 2 - self.edges[:-1] ** 2)
        self.pixel = pixel
        # the maps are reduced: drop them
        self._maps = None

    def _model_edges(self, reach, step):
        """Model rings under the beam: from 0 to the outer edge + `reach`.

        The annuli, a central disc and outer rings as wide as the outer
        annulus, each split into rings no wider than `step`: the model is
        uniform within a ring, which the beam must not resolve.
        """
        width = self.edges[-1] - self.edges[-2]
        nout = int(np.ceil(reach / width))
        coarse = np.concatenate([
            [0.00] if self.edges[0] > 0 else [],
            self.edges,
            self.edges[-1] + width * np.arange(1, nout + 1),
        ])
        fine = [coarse[:1]]
        for lo, hi in zip(coarse[:-1], coarse[1:]):
            n = max(int(np.ceil((hi - lo) / step)), 1)
            fine.append(np.linspace(lo, hi, n + 1)[1:])
        return np.concatenate(fine)

    def prepare(self, model):
        """Return the forward model of this observation for `model`."""
        if getattr(self, "y", None) is None:
            raise RuntimeError(f"{self.name}: add it to a Data first.")
        da = model.cosmology.angular_diameter_distance(model.z)
        kpc = da.to_value(u.kpc) * u.arcsec.to(u.rad)  # kpc per arcsec
        annuli = self.model_edges * kpc
        shells = Shells.from_annuli(annuli, nsub=self.nsub,
                                    extend=self.extend)
        volumes = shells.projection(annuli) * KPC_CM**3  # cm^3
        area = np.pi * np.diff(annuli**2) * KPC_CM**2  # cm^2
        intrinsic = Y_PER_PE * volumes / area[:, None]  # (annulus, shell)
        return ComptonYForward(
            self, model, radii=shells.radii,
            matrix=self.response @ intrinsic, kpc_per_arcsec=kpc,
        )

    @property
    def errors(self):
        """Standard deviation of the annulus averages (valid annuli)."""
        return np.sqrt(np.diag(self.covariance))

    @property
    def radii(self):
        """Mid radius of the valid annuli, in arcsec."""
        mid = 0.50 * (self.edges[1:] + self.edges[:-1])
        return mid[self.valid]

    def __repr__(self):
        annuli = (f"{self.edges.size - 1} annuli, "
                  f"{self.edges[0]:g}-{self.edges[-1]:g} arcsec")
        beam = ("intrinsic" if self.beam is None else
                f"beam {self.beam:g} arcsec" if np.isscalar(self.beam)
                else "beam image")
        if getattr(self, "y", None) is not None:
            nmaps = (f"{self.sample_profiles.shape[0]} samples"
                     if self.sample_profiles is not None else "quantile maps")
        else:
            nmaps = (f"{self._maps.shape[0]} samples"
                     if self.kind == "samples" else "quantile maps")
        return (f"{type(self).__name__}({self.name}: {nmaps}, {annuli}, "
                f"{beam}; {self._describe()})")


class ComptonYForward:
    """The forward model of a `ComptonY` observation for one model.

    Made by `ComptonY.prepare` (the fitter calls it).
    """

    def __init__(self, obs, model, radii, matrix, kpc_per_arcsec):
        self.obs = obs
        self.model = model
        self.kpc_per_arcsec = kpc_per_arcsec
        self._radii = jp.asarray(radii)
        self._matrix = jp.asarray(matrix)
        self._y = jp.asarray(obs.y)
        chol = np.linalg.cholesky(obs.covariance)
        self._chol = jp.asarray(chol)
        self._norm = float(-np.sum(np.log(np.diag(chol)))
                           - 0.50 * obs.y.size * np.log(2.00 * np.pi))

    def compton_y(self, pars):
        """Model y averaged in the valid annuli (beam and masks in)."""
        th = self.model.thermo(self._radii, pars)
        return pars[f"{self.obs.id}_calibration"] * (self._matrix @ th["Pe"])

    def chi2(self, pars):
        """r^T C^-1 r of the model against the mean profile."""
        r = self.compton_y(pars) - self._y
        z = solve_triangular(self._chol, r, lower=True)
        return z @ z

    def log_likelihood(self, pars):
        """Gaussian log-likelihood of the mean y profile."""
        return self._norm - 0.50 * self.chi2(pars)
