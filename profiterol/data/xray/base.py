"""X-ray surface-brightness profiles: the bands of one observation.

The generic, instrument-independent core, working on images that exist:
instrument classes (`Chandra`) make them from the event files.

The data are binned in annuli around the centre of the `Data` collection
when the observation is added to it: counts, counts of the
background map, and the exposure times area of the unmasked pixels. The
forward model is exact for partly masked annuli and a varying exposure,
under the one approximation that the surface brightness is uniform within
each annulus (the same as the profile itself)::

    S_j     = [norm × sum_k V_jk ne_k nH_k Λ(Te_k, Z_k)] / A_j
    src_i   = sum_j C_ij S_j
    C_ij    = sum over unmasked pixels p of annulus i of
              exposure_p × pixel area × (PSF * ring_j)(p)

with V the shell-to-annulus volumes, A_j the full area of annulus j and
ring_j its indicator image. Without a PSF, C is diagonal: the exposure
times the unmasked area of each annulus.
"""

import hashlib
import json
import re
import tempfile
import warnings
from pathlib import Path

import jax.numpy as jp
import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy.signal import fftconvolve

from ... import priors
from ...emission import EmissionTable
from ...geometry import Shells
from ..auxiliary import KINDS as NH_KINDS
from ..auxiliary import hydrogen_column
from ..base import Observation
from ..regions import pixel_mask, read_regions
from ..sky import COMPONENTS as SKY_COMPONENTS
from ..sky import INDICES as SKY_INDICES
from .background import Background, _gamma_poisson, _poisson  # noqa: F401
from .background import make as _make_background

KPC_CM = (1.00 * u.kpc).to_value(u.cm)
TILT_STEP = 0.10  # the effective-area tilts of the extra tables, +/-

ARCMIN2 = 3600.00  # arcsec^2 per arcmin^2


def _image(source, what):
    """Return (data, header) from a path, an HDU or an HDUList."""
    if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        with fits.open(source) as hdul:
            hdu = next(h for h in hdul if h.data is not None)
            return np.asarray(hdu.data, dtype=float), hdu.header.copy()
    if isinstance(source, fits.HDUList):
        source = next(h for h in source if h.data is not None)
    if isinstance(source, (fits.PrimaryHDU, fits.ImageHDU)):
        return np.asarray(source.data, dtype=float), source.header.copy()
    raise TypeError(f"{what}: give a FITS path or an image HDU.")


def _is_single(item):
    """Tell one file or image from a per-band sequence."""
    return (
        item is None
        or isinstance(item, (str, bytes, np.ndarray, fits.HDUList,
                             fits.PrimaryHDU, fits.ImageHDU))
        or hasattr(item, "__fspath__")
    )


def _per_band(item, nband, what):
    """One entry per band: a single item is used for every band."""
    if _is_single(item):
        return [item] * nband
    item = list(item)
    if len(item) != nband:
        raise ValueError(f"{what}: {len(item)} given for {nband} band(s).")
    return item


def _energy_filter(header):
    """Energy band (keV) of a CIAO data-subspace filter, or None.

    CIAO records the energy filter of an image as DSTYPn = 'energy' with
    DSVALn = 'low:high' in eV.
    """
    for key, value in header.items():
        if not key.startswith("DSTYP") or str(value).lower() != "energy":
            continue
        val = str(header.get("DSVAL" + key[5:], ""))
        match = re.fullmatch(r"\s*([0-9.eE+-]+):([0-9.eE+-]+)\s*", val)
        if match:
            return float(match[1]) / 1e3, float(match[2]) / 1e3
    return None


def _fingerprint(item):
    """SHA-256 of an input (file contents, HDU or array), or None."""
    if item is None:
        return None
    if isinstance(item, (list, tuple)):
        return [_fingerprint(x) for x in item]
    h = hashlib.sha256()
    if isinstance(item, (str, bytes)) or hasattr(item, "__fspath__"):
        with open(item, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()
    if isinstance(item, fits.HDUList):
        item = next(x for x in item if x.data is not None)
    if isinstance(item, (fits.PrimaryHDU, fits.ImageHDU)):
        h.update(item.header.tostring().encode())
        item = item.data
    h.update(np.ascontiguousarray(item, dtype=float).tobytes())
    return h.hexdigest()


REDUCED = ("counts", "bkgcounts", "bkgraw", "exposure_area", "pixels",
           "unmasked", "response")


def _check_bands(bands):
    """(n, 2) array of increasing (low, high) pairs in keV."""
    bands = np.atleast_2d(np.asarray(bands, dtype=float))
    if bands.ndim != 2 or bands.shape[1] != 2 or len(bands) == 0:
        raise ValueError("bands must be a sequence of (low, high) in keV.")
    if np.any(bands[:, 1] <= bands[:, 0]) or np.any(bands < 0):
        raise ValueError("Each band must have 0 <= low < high (keV).")
    return bands


def _wcs(header):
    """Celestial WCS, without astropy's notes on fixed date keywords."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header).celestial


def _pixel_scale(header, what):
    """Pixel size in arcsec, from CDELT or CD; square pixels only."""
    wcs = _wcs(header)
    scales = np.array(
        [abs(s.to_value(u.arcsec)) for s in wcs.proj_plane_pixel_scales()]
    )
    if not np.isclose(scales[0], scales[1], rtol=1e-6):
        raise ValueError(f"{what}: pixels are not square ({scales}).")
    return float(scales[0])


def _psf_matrix(index, weight, kernels, nann, zone=None):
    """C_ij = sum_{p in i} weight_p (kernel_p * ring_j)(p), ring by ring.

    `kernels` is one PSF image or a list; with a list, `zone` gives the
    kernel of each pixel (the PSF where the counts land). Each ring is
    convolved in a cut-out just larger than the ring plus the kernel, per
    zone just larger than the part of the zone it reaches, which keeps
    the inner rings and the zones cheap.
    """
    if isinstance(kernels, np.ndarray):
        kernels = [kernels]
    ny, nx = index.shape
    if zone is None:
        zone = np.zeros(index.shape, dtype=int)
    live = (index >= 0) & (weight > 0)
    boxes = []
    for k in range(len(kernels)):
        zy, zx = np.nonzero(live & (zone == k))
        boxes.append(None if zy.size == 0 else
                     (zy.min(), zy.max() + 1, zx.min(), zx.max() + 1))
    matrix = np.zeros((nann, nann))
    for j in range(nann):
        ring = index == j
        if not ring.any():
            continue
        ry, rx = np.nonzero(ring)
        for k, kernel in enumerate(kernels):
            if boxes[k] is None:
                continue
            half = max(kernel.shape) // 2 + 2
            # pixels the ring reaches in this zone
            y0 = max(ry.min() - half, boxes[k][0])
            y1 = min(ry.max() + half + 1, boxes[k][1])
            x0 = max(rx.min() - half, boxes[k][2])
            x1 = min(rx.max() + half + 1, boxes[k][3])
            if y0 >= y1 or x0 >= x1:
                continue
            # and the part of the ring that reaches them
            sy0, sy1 = max(y0 - half, 0), min(y1 + half, ny)
            sx0, sx1 = max(x0 - half, 0), min(x1 + half, nx)
            src = ring[sy0:sy1, sx0:sx1]
            if not src.any():
                continue
            blurred = fftconvolve(src.astype(float), kernel, mode="same")
            blurred = blurred[y0 - sy0:y1 - sy0, x0 - sx0:x1 - sx0]
            sub = index[y0:y1, x0:x1]
            sel = live[y0:y1, x0:x1] & (zone[y0:y1, x0:x1] == k)
            matrix[:, j] += np.bincount(
                sub[sel],
                weights=(weight[y0:y1, x0:x1] * blurred)[sel],
                minlength=nann,
            )
    return matrix


class Xray(Observation):
    """Counts in annuli, in one or more energy bands of one observation.

    All bands share the annuli and the masks; each has its own counts
    image and exposure map (and optionally background map and PSF) on a
    common sky grid. The settings can be given here or changed afterwards
    with the `define_*` methods; nothing is read until the observation is
    added to a `Data` collection, which sets the centre of the annuli.

    Parameters
    ----------
    images : str, HDU or sequence of them
        Counts images, one per band.
    exposures : str, HDU or sequence
        Exposure maps (seconds), one per band or one for all.
    bands : sequence of (float, float), optional
        Energy bands in keV, one per image. Default: the CIAO energy
        filter in the image headers, if there is one.
    radial_edges : array_like, optional
        Annulus edges in arcsec (see `define_annuli`); needed before the
        observation is added to the data.
    backgrounds : str, HDU or sequence, optional
        Background maps (e.g. scaled blank-sky images), one per band.
    background_counts : str, HDU or sequence, optional
        The raw template events behind each background map, as images on
        the same grid (the map is these times a scale per pixel): with
        them the template's own counting noise is handled (`template`).
    psfs : str, HDU, array or sequence, optional
        PSF images with the pixel size of the counts images (checked when
        they have a WCS), one per band or one for all. None: no PSF.
        A list in place of a band's PSF: PSFs simulated at several places
        (PSF_RA, PSF_DEC in degrees in each header); each pixel takes the
        nearest, for a PSF that changes across the field.
    rmf, arf : str or Path
        Response files. The emission table is built from them (or read
        from the store) by the fitter, which sets the redshift.
    nh : float, {"hi4pi", "total"} or None
        Absorbing column density in 1e22 cm^-2, for the emission table.
        None or "hi4pi": HI4PI towards the centre of the data; "total":
        HI4PI plus molecular hydrogen (Willingale et al. 2013). Found when
        the observation is added to the data (see
        `profiterol.data.hydrogen_column`) and kept in `nh`; the request is
        in `nh_request`.
    emission : EmissionTable, optional
        A ready table holding every band, instead of rmf, arf and nh.
    emission_options : dict, optional
        Options of `EmissionTable.build` (absorption, abund, ...).
    env : str or None
        Conda environment with Sherpa, for building the table.
    masks : sequence, optional
        Region files (ds9) and/or shapes to exclude (see `define_masks`),
        on top of the shared masks of the data (`Data(masks=...)`).
    minexp : float
        Pixels with exposure below `minexp` times the maximum of their
        band are dropped (pyproffit's default 0.05).
    background : Background or str
        The background model (`xray.background`): `Flat`, `Template` or
        `Physical`, or its name for the defaults. Its settings (e.g. how
        the template's counting noise is handled) and nuisance parameters
        (`<id>_background_<name>`) are its own.
    ne_nh : float
        Ratio of electron to hydrogen density.
    tilt_energy : float
        Pivot E0 of the effective-area tilt, keV (see `tilt`).
    nsub, extend : int, float
        Shell grid: see `geometry.Shells.from_annuli`.
    store : bool
        Keep what profiterol makes for this observation in `store_path`,
        and reuse it on the next run: the emission tables, and the data
        reduced in annuli (counts, exposure, PSF matrices), under a key
        made of the input files' contents, the centre, the annuli, the
        masks and `minexp`.
    store_path : str or Path
        Where to keep it; relative paths are taken from the working
        folder at creation.
    name : str, optional
        Name used in messages and tables.

    Nuisance parameters
    -------------------
    background : see the background model.
    calibration, tilt : cross-calibration of the effective area,
        ARF(E) -> calibration ARF(E) (E / E0)^tilt, with E0 =
        `tilt_energy`. Fixed at 1 and 0 (the reference): free them, with
        priors, for the observations of the other instruments (or, with
        tight priors, for each ObsID). The tilt enters the energy
        integral (tables with the ARF tilted by +/-0.1, interpolated
        quadratically in log), so it changes with the temperature; it
        needs rmf and arf. Published offsets: ACIS vs XMM tilt ~ +0.07,
        eROSITA vs XMM ~ -0.1 (Schellenberger et al. 2015; Migkas et al.
        2024).

    """

    def __init__(
        self,
        images=None,
        exposures=None,
        *,
        bands=None,
        radial_edges=None,
        backgrounds=None,
        background_counts=None,
        psfs=None,
        rmf=None,
        arf=None,
        nh=None,
        emission=None,
        emission_options=None,
        env="ciao",
        masks=(),
        minexp=0.05,
        background="flat",
        ne_nh=1.20,
        tilt_energy=2.00,
        nsub=4,
        extend=10.00,
        store=True,
        store_path="profiterol_products",
        name=None,
    ):
        super().__init__(name)
        self.background = _make_background(background)
        self.background._bind(self)
        self._files = None
        if images is not None:
            self._set_files(images, exposures, backgrounds, psfs,
                            background_counts)
        self.bands = None
        if bands is not None:
            self.define_bands(bands)
        self.edges = None
        if radial_edges is not None:
            self.define_annuli(radial_edges)
        self._shapes = []
        self.define_masks(*masks)
        self.minexp = float(minexp)
        self.ne_nh = float(ne_nh)
        self.tilt_energy = float(tilt_energy)
        self.nsub = nsub
        self.extend = extend
        self.env = env
        if not (nh is None or nh in NH_KINDS):
            try:
                nh = float(nh)
            except (TypeError, ValueError):
                raise ValueError(
                    f"nh must be a number, None or one of {NH_KINDS}."
                ) from None
        self.nh_request = "hi4pi" if nh is None else nh
        self.nh = nh if isinstance(nh, float) else None
        self.store = bool(store)
        self.store_path = Path(store_path).resolve()
        self._setup_emission(emission, rmf, arf, emission_options)

        self._parameter(
            "calibration", 1.00, "",
            "effective-area normalisation (cross-calibration)",
        )
        self._parameter(
            "tilt", 0.00, "",
            "effective-area tilt, (E / tilt_energy)^tilt",
        )

    # --- settings
    def _set_files(self, images, exposures, backgrounds, psfs,
                   background_counts=None):
        images = [images] if _is_single(images) else list(images)
        nband = len(images)
        if exposures is None:
            raise ValueError("Give the exposure maps with the images.")
        if self.background.needs_maps and backgrounds is None:
            raise ValueError(
                f"A {self.background.kind} background needs background "
                "maps."
            )
        self._files = dict(
            images=images,
            exposures=_per_band(exposures, nband, "exposures"),
            backgrounds=_per_band(backgrounds, nband, "backgrounds"),
            psfs=_per_band(psfs, nband, "psfs"),
        )
        if background_counts is not None:
            if backgrounds is None:
                raise ValueError("background_counts need the background "
                                 "maps.")
            self._files["background_counts"] = _per_band(
                background_counts, nband, "background_counts")

    def define_bands(self, bands):
        """Set the energy bands, (low, high) pairs in keV, one per image."""
        self._open()
        bands = _check_bands(bands)
        if self._files is not None and len(bands) != len(
            self._files["images"]
        ):
            raise ValueError(
                f"{len(bands)} band(s) for {len(self._files['images'])} "
                "image(s)."
            )
        self.bands = bands

    def define_annuli(self, radial_edges):
        """Set the annulus edges, in arcsec, increasing from 0 or above."""
        self._open()
        edges = np.asarray(radial_edges, dtype=float)
        if edges.ndim != 1 or edges.size < 2 or edges[0] < 0:
            raise ValueError("radial_edges must be a 1D array of radii >= 0.")
        if np.any(np.diff(edges) <= 0):
            raise ValueError("radial_edges must be increasing.")
        self.edges = edges

    def define_masks(self, *masks):
        """Set the regions to exclude, replacing any set before.

        Each is a ds9 region file (read now) or a shape: a `regions` sky
        region or a `Sector`.
        """
        self._open()
        self._shapes = []
        self.add_mask(*masks)

    def add_mask(self, *masks):
        """Add regions to exclude (files or shapes, as `define_masks`)."""
        self._open()
        for m in masks:
            if isinstance(m, (str, bytes)) or hasattr(m, "__fspath__"):
                self._shapes += read_regions(m)
            else:
                self._shapes.append(m)

    def _setup_emission(self, emission, rmf, arf, options):
        if emission is not None:
            if not isinstance(emission, EmissionTable):
                raise TypeError("emission must be an EmissionTable.")
            if self.background.uses_sky:
                raise ValueError(
                    "A physical background needs the responses (rmf, arf) "
                    "for the sky, not a ready emission table."
                )
            if rmf is not None or arf is not None:
                raise ValueError("Give either emission or rmf and arf.")
        else:
            for path in (rmf, arf):
                if path is not None and not Path(path).is_file():
                    raise FileNotFoundError(path)
        self._emission = emission
        self._response = dict(rmf=rmf, arf=arf, options=dict(options or {}))

    # --- reduction (Data.add_observation)
    def _inputs(self, data):
        """Return the files to reduce; instrument classes make them here."""
        if self._files is None:
            raise ValueError(f"{self.name}: no images given.")
        return self._files

    def setup(self, data):
        """Read the images and bin them around the centre of `data`.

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
        if self.edges is None:
            raise ValueError(
                f"{self.name}: define the annuli first (radial_edges or "
                "define_annuli)."
            )
        files = self._inputs(data)
        if self._emission is None and (
            self._response["rmf"] is None or self._response["arf"] is None
        ):
            raise ValueError(
                f"{self.name}: give the response (rmf, arf) or an emission "
                "table."
            )
        self.center = data.center
        self._resolve_nh()
        target = None
        if self.store:
            target = (self.store_path / "reduced"
                      / f"{self._reduction_key(files)}.npz")
        if target is not None and target.is_file():
            self._load_reduced(target)
        else:
            self._reduce(files)
            if target is not None:
                self._save_reduced(target)
        self.bands = self._resolve_bands(self._found)
        self.area = np.pi * (self.edges[1:] ** 2 - self.edges[:-1] ** 2)

        self.background.setup(self)

    def _sub_owners(self):
        """Return the background model, named `<id>_background_<name>`."""
        return [(self.background, "background_")]

    def _scale_prior(self):
        """Default prior of the scale of the background maps."""
        return priors.uniform(0.50, 2.00, shape=len(self.bands))

    def _resolve_nh(self):
        """Set `nh` from the survey maps if it was not given."""
        if self._emission is not None or isinstance(self.nh_request, float):
            return
        cache = (self.store_path / "auxiliary" / "nh.json"
                 if self.store else None)
        self.nh = hydrogen_column(self.center, kind=self.nh_request,
                                  cache=cache)

    def _reduction_key(self, files):
        """Hash of everything the reduction depends on."""
        payload = dict(
            files={k: [_fingerprint(x) for x in v] for k, v in files.items()},
            center=[self.center.icrs.ra.deg, self.center.icrs.dec.deg],
            edges=self.edges.tolist(),
            masks=[repr(m) for m in self._shapes],
            minexp=self.minexp,
            version=2,
        )
        text = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:24]

    def _reduce(self, files):
        """Read every band and sum it over the annuli."""
        self.pixel = None
        self._grids = {}
        found = []
        out = {k: [] for k in REDUCED}
        raws = files.get("background_counts") or [None] * len(
            files["images"])
        for b in range(len(files["images"])):
            band, reduced = self._extract(
                files["images"][b], files["exposures"][b],
                files["backgrounds"][b], files["psfs"][b], raws[b],
            )
            found.append(band)
            for k, v in reduced.items():
                out[k].append(v)
        self._grids = None
        self._found = found
        for key in REDUCED:
            setattr(self, key, np.array(out[key]))
        if files["backgrounds"][0] is None:
            self.bkgcounts = None
        if raws[0] is None:
            self.bkgraw = None

    def _save_reduced(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: getattr(self, k) for k in REDUCED
                  if getattr(self, k) is not None}
        found = [[np.nan, np.nan] if b is None else list(b)
                 for b in self._found]
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, found=np.array(found), pixel=self.pixel, **arrays)
        tmp.replace(path)  # never a half-written file under the real name

    def _load_reduced(self, path):
        with np.load(path) as stored:
            for key in REDUCED:
                setattr(self, key,
                        stored[key] if key in stored.files else None)
            self.pixel = float(stored["pixel"])
            self._found = [
                None if np.isnan(b).any() else tuple(b)
                for b in stored["found"]
            ]

    def _grid(self, header, shape):
        """Annulus index and region mask, shared by bands on one grid."""
        wcs = _wcs(header)
        key = (shape, wcs.to_header_string())
        if key not in self._grids:
            pixel = _pixel_scale(header, "image")
            masked = pixel_mask(self._shapes, wcs, shape)
            cx, cy = wcs.world_to_pixel(self.center)
            y, x = np.indices(shape)
            rad = np.hypot(x - cx, y - cy) * pixel
            ring = np.digitize(rad, self.edges) - 1
            ring[(rad < self.edges[0]) | (rad >= self.edges[-1])] = -1
            self._grids[key] = (pixel, masked, ring)
        return self._grids[key]

    def _extract(self, image, exposure, background, psf, raw=None):
        """Sum one band over the annuli and build its response."""
        counts, header = _image(image, "image")
        expo, _ = _image(exposure, "exposure")
        if expo.shape != counts.shape:
            raise ValueError("image and exposure differ in shape.")
        bkg = None
        if background is not None:
            bkg, _ = _image(background, "background")
            if bkg.shape != counts.shape:
                raise ValueError("image and background differ in shape.")
        if raw is not None:
            raw, _ = _image(raw, "background_counts")
            if raw.shape != counts.shape:
                raise ValueError(
                    "image and background_counts differ in shape.")
        pixel, masked, ring = self._grid(header, counts.shape)
        if self.pixel is not None and not np.isclose(
            pixel, self.pixel
        ):
            raise ValueError("The bands have different pixel sizes.")
        self.pixel = pixel

        expo = np.where(np.isfinite(expo), expo, 0.00)
        good = (expo > self.minexp * expo.max()) & ~masked
        nann = self.edges.size - 1
        use = good & (ring >= 0)
        weight = np.where(use, expo, 0.00) * pixel**2

        def per_annulus(values):
            return np.bincount(ring[use], weights=values[use],
                               minlength=nann)

        area = np.pi * (self.edges[1:] ** 2 - self.edges[:-1] ** 2)
        exposure_area = per_annulus(weight)
        if psf is None:
            response = np.diag(exposure_area)
        elif isinstance(psf, (list, tuple)):
            kernels, zone = self._zones(psf, header, counts.shape)
            response = _psf_matrix(ring, weight, kernels, nann, zone)
        else:
            response = _psf_matrix(ring, weight, self._kernel(psf), nann)
        return _energy_filter(header), dict(
            counts=per_annulus(counts),
            bkgcounts=None if bkg is None else per_annulus(bkg),
            bkgraw=None if raw is None else per_annulus(raw),
            exposure_area=exposure_area,
            pixels=np.bincount(ring[use], minlength=nann),
            unmasked=per_annulus(np.full(counts.shape, pixel**2)) / area,
            response=response,
        )

    def _resolve_bands(self, found):
        """Bands from the settings or the headers, which must agree."""
        nband = len(found)
        bands = self.bands
        if bands is None:
            if all(b is not None for b in found):
                bands = _check_bands(found)
            elif self._emission is not None and len(self._emission) == nband:
                bands = np.array(self._emission.bands, dtype=float)
            else:
                raise ValueError(
                    f"{self.name}: the image headers give no energy band: "
                    "define the bands."
                )
        for given, head in zip(bands, found):
            if head is not None and not np.allclose(given, head, atol=1e-6):
                raise ValueError(
                    f"Band {given[0]:g}-{given[1]:g} keV differs from the "
                    f"image header ({head[0]:g}-{head[1]:g} keV)."
                )
        if self._emission is not None:
            for b in bands:
                _find_band(self._emission.bands, b, "the emission table")
        return bands

    def _zones(self, psfs, header, shape):
        """Kernels of PSFs simulated at several places, and their zones.

        Each PSF image gives where it was simulated in PSF_RA, PSF_DEC
        (deg); each pixel takes the nearest one.
        """
        wcs = _wcs(header)
        kernels, xs, ys = [], [], []
        for psf in psfs:
            _, head = _image(psf, "psf")
            if "PSF_RA" not in head or "PSF_DEC" not in head:
                raise ValueError(
                    "Several PSFs per band need PSF_RA and PSF_DEC (deg) "
                    "in their headers: where each was simulated."
                )
            x, y = wcs.wcs_world2pix(
                [[float(head["PSF_RA"]), float(head["PSF_DEC"])]], 0
            )[0]
            kernels.append(self._kernel(psf))
            xs.append(x)
            ys.append(y)
        if len(kernels) == 1:
            return kernels, np.zeros(shape, dtype=int)
        yy, xx = np.indices(shape)
        xs, ys = np.array(xs), np.array(ys)
        zone = np.zeros(shape, dtype=int)
        best = np.full(shape, np.inf)
        for k in range(len(kernels)):
            d = (xx - xs[k]) ** 2 + (yy - ys[k]) ** 2
            zone = np.where(d < best, k, zone)
            best = np.minimum(d, best)
        return kernels, zone

    def _kernel(self, psf):
        if isinstance(psf, np.ndarray):
            kernel = np.asarray(psf, dtype=float)
        else:
            kernel, head = _image(psf, "psf")
            if "CDELT2" in head or "CD2_2" in head:
                scale = abs(head.get("CDELT2", head.get("CD2_2"))) * 3600
                if not np.isclose(scale, self.pixel, rtol=1e-6):
                    raise ValueError(
                        f"PSF pixels ({scale:.4g} arcsec) differ from the "
                        f"image pixels ({self.pixel:.4g} arcsec)."
                    )
        kernel = np.where(np.isfinite(kernel), kernel, 0.00)
        if kernel.sum() <= 0:
            raise ValueError("The PSF image has no positive flux.")
        return kernel / kernel.sum()

    # --- forward model (Fitter)
    def _tilted_arf(self, tilt):
        """Write the ARF times (E / E0)^tilt; return its path."""
        if self.store:
            folder = self.store_path / "emission" / "tilted"
        else:
            if getattr(self, "_tilt_tmp", None) is None:
                self._tilt_tmp = tempfile.TemporaryDirectory(
                    prefix="profiterol_")
            folder = Path(self._tilt_tmp.name)
        folder.mkdir(parents=True, exist_ok=True)
        source = Path(self._response["arf"])
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        path = folder / (f"{digest}_E{self.tilt_energy:g}_"
                         f"{'p' if tilt > 0 else 'm'}{abs(tilt):g}.arf")
        if not path.is_file():
            with fits.open(source) as hdul:
                arf = hdul["SPECRESP"]
                energy = 0.50 * (arf.data["ENERG_LO"] + arf.data["ENERG_HI"])
                arf.data["SPECRESP"] = arf.data["SPECRESP"] * (
                    energy / self.tilt_energy) ** tilt
                tmp = path.with_suffix(".tmp")
                hdul.writeto(tmp, overwrite=True)
            tmp.replace(path)
        return path

    def _tilts_needed(self):
        tilt = self.tilt
        return not (isinstance(tilt, (int, float)) and tilt == 0.00)

    def _sky_tables(self, sky, tilt=0.00):
        """Rate tables of the sky components on, for this response."""
        arf = (self._response["arf"] if tilt == 0.00
               else self._tilted_arf(tilt))
        options = dict(self._response["options"])
        out = {}
        for name in sky.active:
            spectrum, absorbed, _, _ = SKY_COMPONENTS[name]
            out[name] = EmissionTable.build(
                self._response["rmf"], arf, self.bands, 0.00,
                self.nh if absorbed else 0.00,
                temperatures=SKY_INDICES if spectrum == "powerlaw" else None,
                env=self.env,
                store_path=((self.store_path / "emission") if self.store
                            else None),
                **{**options, "spectrum": spectrum},
            )
        return out

    def _table(self, model, tilt=0.00):
        """Return the emission table at the redshift of the model.

        With `tilt`, for the ARF times (E / tilt_energy)^tilt.
        """
        if tilt != 0.00 and self._emission is not None:
            raise ValueError(
                f"{self.name}: a free effective-area tilt needs the "
                "responses (rmf, arf), not a ready emission table."
            )
        if self._emission is not None:
            table = self._emission
            if "z" in table.meta and not np.isclose(
                float(table.meta["z"]), model.z
            ):
                raise ValueError(
                    f"{self.name}: the emission table is for z = "
                    f"{table.meta['z']}, the cluster at z = {model.z}."
                )
            return table
        if self.nh is None:
            raise RuntimeError(f"{self.name}: add it to a Data first.")
        arf = (self._response["arf"] if tilt == 0.00
               else self._tilted_arf(tilt))
        return EmissionTable.build(
            self._response["rmf"], arf, self.bands,
            model.z, self.nh, env=self.env,
            store_path=(self.store_path / "emission") if self.store else None,
            **self._response["options"],
        )

    def prepare(self, model):
        """Return the forward model of this observation for `model`."""
        if getattr(self, "counts", None) is None:
            raise RuntimeError(f"{self.name}: add it to a Data first.")
        table = self._table(model)
        tilted = None
        if self._tilts_needed():
            tilted = (self._table(model, -TILT_STEP),
                      self._table(model, TILT_STEP))
        index = [_find_band(table.bands, b, "the emission table")
                 for b in self.bands]
        sky = None
        if self.background.uses_sky:
            if self.data is None or self.data.sky is None:
                raise ValueError(
                    f"{self.name}: a physical background needs the Sky of "
                    "the field: Data(..., sky=Sky(...))."
                )
            tables = [self._sky_tables(self.data.sky)]
            if self._tilts_needed():
                tables += [self._sky_tables(self.data.sky, -TILT_STEP),
                           self._sky_tables(self.data.sky, TILT_STEP)]
            sky = {name: [t[name] for t in tables] for name in tables[0]}
        da = model.cosmology.angular_diameter_distance(model.z)
        kpc = (da.to_value(u.kpc) * u.arcsec.to(u.rad))  # kpc per arcsec
        annuli = self.edges * kpc
        shells = Shells.from_annuli(annuli, nsub=self.nsub,
                                    extend=self.extend)
        dl = da.to_value(u.cm) * (1.00 + model.z)
        norm = 1e-14 / (4.00 * np.pi * dl**2) / self.ne_nh
        volumes = shells.projection(annuli) * KPC_CM**3  # cm^3
        return XrayForward(
            self, model, table, index,
            radii=shells.radii,
            # counts/s/arcsec^2 in annulus = matrix @ (ne^2 Λ)
            matrix=norm * volumes / self.area[:, None],
            kpc_per_arcsec=kpc,
            tilted=tilted,
            sky=sky,
        )

    def __repr__(self):
        if self.bands is None:
            bands = "bands not set"
        else:
            bands = ", ".join(f"{lo:g}-{hi:g}" for lo, hi in self.bands)
            bands = f"{len(self.bands)} band(s) [{bands}] keV"
        annuli = (
            "annuli not set" if self.edges is None else
            f"{self.edges.size - 1} annuli, "
            f"{self.edges[0]:g}-{self.edges[-1]:g} arcsec"
        )
        counts = (
            f", {self.counts.sum():.0f} counts"
            if getattr(self, "counts", None) is not None else ""
        )
        return (
            f"{type(self).__name__}({self.name}: {bands}, {annuli}{counts}, "
            f"background {self.background!r}; {self._describe()})"
        )


class XrayForward:
    """The forward model of an `Xray` observation for one model.

    Made by `Xray.prepare` (the fitter calls it); holds what depends on
    the model: the shells in kpc and the emission table at its redshift.
    """

    def __init__(self, obs, model, table, index, radii, matrix,
                 kpc_per_arcsec, tilted=None, sky=None):
        self.obs = obs
        self.sky = sky
        self.model = model
        self.table = table
        self.tilted = tilted
        self.kpc_per_arcsec = kpc_per_arcsec
        self._index = jp.asarray(index)
        self._radii = jp.asarray(radii)
        self._matrix = jp.asarray(matrix)
        self._response = jp.asarray(obs.response)
        self._exposure_area = jp.asarray(obs.exposure_area)
        self._counts = jp.asarray(obs.counts)
        self._bkgcounts = (
            None if obs.bkgcounts is None else jp.asarray(obs.bkgcounts)
        )
        # template and physical backgrounds: the map as used (raw, shrunk)
        bkg = obs.background
        self._map = getattr(bkg, "map", None)
        self._map = None if self._map is None else jp.asarray(self._map)
        var = getattr(bkg, "map_var", None)
        self._map_var = None if var is None else jp.asarray(var)
        self._prefix = f"{obs.id}_background_"

    def source_counts(self, pars):
        """Predicted source counts, (band, annulus); PSF and exposure in."""
        th = self.model.thermo(self._radii, pars)
        rate = self.table(th["Te"], th["Z"])[self._index]  # (band, shell)
        if self.tilted is not None:
            lo, hi = (t(th["Te"], th["Z"])[self._index] for t in self.tilted)
            rate = _tilted(rate, lo, hi, pars[f"{self.obs.id}_tilt"])
        rate = rate * pars[f"{self.obs.id}_calibration"]
        brightness = (th["C"] * th["ne"] ** 2 * rate) @ self._matrix.T
        return jp.einsum("bij,bj->bi", self._response, brightness)

    def sky_brightness(self, pars):
        """Sky surface brightness per band, counts/s/arcsec^2 (physical).

        Times the exposure (vignetted) it gives the sky counts.
        """
        total = 0.00
        for name, tables in self.sky.items():
            spectrum, _, shape, _ = SKY_COMPONENTS[name]
            value = pars[f"SKY_{name}_{shape}"]
            metal = pars["SKY_abundance"] if spectrum == "apec" else 0.00
            rate = tables[0](value, metal)[self._index]  # (band,)
            if len(tables) == 3:
                rate = _tilted(rate, tables[1](value, metal)[self._index],
                               tables[2](value, metal)[self._index],
                               pars[f"{self.obs.id}_tilt"])
            total = total + pars[f"SKY_{name}"] * rate
        return total * pars[f"{self.obs.id}_calibration"] / ARCMIN2

    def background_counts(self, pars):
        """Background model counts, (band, annulus), in the source region."""
        return self.obs.background.counts(self, pars, self._prefix)

    def log_likelihood(self, pars):
        """Log-likelihood of the counts (see the background model)."""
        return self.obs.background.log_likelihood(
            self, self.source_counts(pars), pars, self._prefix)


def _tilted(mid, lo, hi, tilt):
    """Rate at an effective-area tilt, from the rates at 0 and +/-step.

    The log of the rate is taken quadratic in the tilt.
    """
    # floored: a sky component can give no counts in a band
    mid, lo, hi = (jp.log(jp.maximum(x, 1e-300)) for x in (mid, lo, hi))
    g = tilt / TILT_STEP
    return jp.exp(mid + 0.50 * g * (hi - lo)
                  + 0.50 * g**2 * (hi - 2.00 * mid + lo))


def _find_band(bands, band, where):
    """Index of `band` among `bands` (keV, to 1e-6)."""
    for i, b in enumerate(bands):
        if np.allclose(b, band, atol=1e-6):
            return i
    raise ValueError(f"No {band[0]:g}-{band[1]:g} keV band in {where}.")
