"""Chandra (ACIS) observations, from a reprocessed event file.

profiterol makes the products with CIAO (run from the conda environment
`env`, see `ciao.py`) when the observation is added to a `Data`
collection, around the centre of the data:

1. the chips: ACIS-I (0-3) if the centre falls on it, else the chip it
   falls on (`ccds` to choose);
2. flares (`clean=True`): `deflare` (lc_clean, 259.28 s bins) on the
   9-12 keV light curve of the chips;
3. point sources (`detect=True`): `wavdetect` on a 0.5-7 keV image, the
   core excluded; written to `sources.reg` and added to the masks;
4. flares again, on the 0.5-7 keV light curve without the cluster (a
   circle of the outer annulus edge) and the sources (CIAO flare thread);
5. blank-sky background events (`blanksky`, particle scaling, 9-12 keV);
   with a physical background, also the ACIS stowed background (particles
   only, `stowedbg=yes`) and its maps, made on demand from the stored
   events (`stowed.fits`, `band<k>_stowed_particle_bgnd.img`);
6. the bands, if not given: from the counts, for a target S/N (see
   `define_bands`);
   Each band's effective energy is the mean energy of its counts less the
   blank sky, within the radius of best S/N (`band_radius`; the middle of
   the band if they are too few);
7. the responses (`specextract`, weighted ARF and RMF) from the events in
   a circle of the outer annulus edge without the masks and the sources,
   so that they weigh only what is fitted; the ARF weights on 4x4-pixel
   blocks (`binarfwmap=4`: 30 s instead of 20 min for a 4.5' circle; the
   ARF changes by a constant 1%, which cancels, as the exposure maps are
   divided by it);
8. per band, on a square grid centred on the centre (`crop`): counts
   image and exposure map (`fluximage` at the effective energy, 1.5%
   exposure threshold; the map in cm^2 s divided by the ARF at that
   energy, so in seconds with the vignetting kept), background map
   (`blanksky_image`) and PSFs (`simulate_psf`, MARX, at the effective
   energy): at the centre and on `psf` rings around it (default 2: 6 and
   12 places at 0.4 and 0.8 times the outer edge), each pixel taking the
   nearest, as the PSF grows off-axis; `psf=0` for the centre only,
   `psf=False` for none.

The event file is the level-2 output of `chandra_repro`; the auxiliary
files its header names (aspect solution, bad pixels, mask) are looked for
next to it, as `chandra_repro` leaves them.

With `store=True` the products are kept in `<store_path>/<obsid>/`, with
a `manifest.json` recording what made them, and reused on the next run if
it matches; with `store=False` they are made in a temporary folder that
lasts as long as the observation object (the fitter still needs the
responses). `Chandra.reload` reads stored products back without the
event file and without CIAO, e.g. on another machine; the store can be
moved, as `products.json` lists the files relative to its folder.
"""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from ... import priors
from ..base import AUTO
from ..regions import pixel_mask, read_regions
from .base import Xray, _check_bands
from .ciao import Runner

VERSION = 6  # of the pipeline: a new one remakes stored products
ACIS_I = (0, 1, 2, 3)
BAND_OPTIONS = dict(snr=10.0, min_width=0.3, energy_range=(0.5, 7.0),
                    max_bands=10)

_PRODUCTS = ("images", "exposures", "backgrounds", "psfs")
# made on demand: stowed maps, raw template images (blank sky, stowed)
_EXTRA = ("stowed", "backgrounds_raw", "stowed_raw")
PSF_RINGS = 2
# spread of the blank-sky scaling beyond the counting statistics (assumed)
BLANKSKY_SYSTEMATIC = 0.02


def _digest(path):
    """SHA-256 of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _relative(files, folder):
    """Paths inside `folder` made relative to it, for products.json."""
    def rel(path):
        if path is None:
            return None
        path = Path(path)
        try:
            return str(path.relative_to(folder))
        except ValueError:
            return str(path)

    out = dict(files)
    for key in _PRODUCTS + _EXTRA:
        if key not in files:
            continue
        out[key] = [[rel(q) for q in p] if isinstance(p, list) else rel(p)
                    for p in files[key]]
    for key in ("rmf", "arf", "sources"):
        out[key] = rel(files.get(key))
    return out


def _absolute(files, folder):
    """Inverse of `_relative`; every file must exist."""
    def absolute(path):
        if path is None:
            return None
        path = Path(path)
        path = path if path.is_absolute() else folder / path
        if not path.is_file():
            raise FileNotFoundError(
                f"{path}: a stored product is missing; remake the products "
                "from the event file."
            )
        return str(path)

    out = dict(files)
    for key in _PRODUCTS + _EXTRA:
        if key not in files:
            continue
        out[key] = [[absolute(q) for q in p] if isinstance(p, list)
                    else absolute(p) for p in files[key]]
    for key in ("rmf", "arf", "sources"):
        out[key] = absolute(files.get(key))
    return out


def _raw_template(events, images, bands, folder, tag):
    """Images of the raw template events, on the grid of each band's image.

    The template maps (`blanksky_image`) are these counts times the scale
    of each chip (BKGSCALn); the fit needs the counts themselves for their
    noise (`Xray(template=...)`). Events in [low, high) of each band, binned
    with the image's physical-to-image transform (LTMi_i, LTVi).
    """
    with fits.open(events) as hdul:
        data = hdul["EVENTS"].data
        x, y = np.asarray(data["x"], float), np.asarray(data["y"], float)
        energy = np.asarray(data["energy"], float) / 1e3
    out = []
    for k, (image, (lo, hi)) in enumerate(zip(images, bands)):
        with fits.open(image) as hdul:
            head = hdul[0].header.copy()
            ny, nx = hdul[0].data.shape
        sel = (energy >= lo) & (energy < hi)
        px = head["LTM1_1"] * x[sel] + head["LTV1"]
        py = head["LTM2_2"] * y[sel] + head["LTV2"]
        counts, _, _ = np.histogram2d(
            py, px, [np.arange(0.5, ny + 1.0), np.arange(0.5, nx + 1.0)])
        head["BUNIT"] = "counts"
        head["COMMENT"] = f"raw {tag} template events, {lo:g}-{hi:g} keV"
        path = folder / f"band{k}_{tag}_raw.img"
        fits.PrimaryHDU(counts.astype(np.float32), head).writeto(
            path, overwrite=True)
        out.append(str(path))
    return out


def _psf_rings(psf):
    """Rings of PSF places around the centre; None: no PSF."""
    if psf is True:
        return PSF_RINGS
    if psf is False or psf is None:
        return None
    if int(psf) != psf or psf < 0:
        raise ValueError("psf: True, False or a number of rings (>= 0).")
    return int(psf)


def _effective_energy(src, bkg, scale, lo, hi):
    """Mean energy of the counts less the background in [lo, hi) keV."""
    s = src[(src >= lo) & (src < hi)]
    b = bkg[(bkg >= lo) & (bkg < hi)]
    net = s.size - scale * b.size
    if s.size < 10 or net < 0.2 * s.size:
        return 0.5 * (lo + hi)
    eff = (s.sum() - scale * b.sum()) / net
    return float(np.clip(eff, lo, hi))


def _event_header(path):
    """Header of the EVENTS table, checked to be Chandra's."""
    with fits.open(path) as hdul:
        names = [h.name.upper() for h in hdul]
        if "EVENTS" not in names:
            raise ValueError(f"{path}: no EVENTS table: not an event file.")
        head = hdul["EVENTS"].header.copy()
    telescope = str(head.get("TELESCOP", "")).upper()
    if telescope != "CHANDRA":
        raise ValueError(
            f"{path}: not a Chandra event file (TELESCOP {telescope!r})."
        )
    return head


def _sky_wcs(header):
    """WCS of the sky (x, y) columns of an event table header."""
    names = [str(header[f"TTYPE{i}"]).lower()
             for i in range(1, header["TFIELDS"] + 1)]
    ix, iy = names.index("x") + 1, names.index("y") + 1
    w = WCS(naxis=2)
    w.wcs.ctype = [header[f"TCTYP{ix}"], header[f"TCTYP{iy}"]]
    w.wcs.crval = [header[f"TCRVL{ix}"], header[f"TCRVL{iy}"]]
    w.wcs.crpix = [header[f"TCRPX{ix}"], header[f"TCRPX{iy}"]]
    w.wcs.cdelt = [header[f"TCDLT{ix}"], header[f"TCDLT{iy}"]]
    return w


def _auxiliary(event_file, head):
    """Aspect solution(s), bad-pixel and mask files, next to the events."""
    folder = event_file.parent
    out = {}
    for key, name in (("asol", "ASOLFILE"), ("bpix", "BPIXFILE"),
                      ("mask", "MASKFILE")):
        listed = [n.strip() for n in str(head.get(name, "")).split(",")
                  if n.strip() and n.strip().lower() != "none"]
        if not listed:
            raise ValueError(
                f"{event_file.name}: no {name} in the header: is it an "
                "output of chandra_repro?"
            )
        paths = []
        for n in listed:
            path = folder / Path(n).name
            if not path.is_file() and Path(f"{path}.gz").is_file():
                path = Path(f"{path}.gz")
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path.name} (the {name} of {event_file.name}) is not "
                    f"in {folder}: put the chandra_repro products next to "
                    "the event file."
                )
            paths.append(str(path))
        out[key] = paths if key == "asol" else paths[0]
    return out


def _snr_bands(src, bkg, scale, snr, min_width, energy_range, max_bands):
    """Contiguous bands of the source events, each reaching `snr`.

    `src` and `bkg` are event energies (keV) in the source region, `bkg`
    from the blank sky, weighted by `scale`. Fine 0.05 keV bins are merged
    from low energy until a band has S/N = (N - B) / sqrt(N + B) above
    `snr` and is `min_width` wide; what is left at the top joins the last
    band. With more than `max_bands`, the target S/N is raised.
    """
    lo, hi = energy_range
    edges = np.round(np.arange(lo, hi + 1e-9, 0.05), 6)
    n = np.histogram(src, edges)[0].astype(float)
    b = np.histogram(bkg, edges)[0] * scale
    target = snr
    while True:
        cuts, acc_n, acc_b, start = [lo], 0.0, 0.0, lo
        for k in range(n.size):
            acc_n, acc_b = acc_n + n[k], acc_b + b[k]
            width = edges[k + 1] - start
            total = acc_n + acc_b
            ratio = (acc_n - acc_b) / np.sqrt(total) if total > 0 else 0.0
            if ratio >= target and width >= min_width - 1e-9:
                cuts.append(edges[k + 1])
                acc_n, acc_b, start = 0.0, 0.0, edges[k + 1]
        if len(cuts) == 1:  # too faint for one band: the whole range
            cuts.append(hi)
        cuts[-1] = hi  # the rest joins the last band
        bands = [(float(a), float(c)) for a, c in zip(cuts[:-1], cuts[1:])]
        if len(bands) <= max_bands:
            return bands
        target *= 1.25


class Chandra(Xray):
    """Chandra ACIS counts in annuli, in the bands of one ObsID.

    Parameters
    ----------
    event_file : str or Path
        Cleaned level-2 event file (see the module documentation).
    bands : sequence of (float, float), optional
        Energy bands in keV (see `define_bands`). Default: chosen from the
        counts, for a target signal-to-noise ratio.
    radial_edges : array_like, optional
        Annulus edges in arcsec (see `define_annuli`).
    masks : sequence, optional
        Regions to exclude (see `define_masks`), on top of the shared
        masks of the data (`Data(masks=...)`).
    nh : float, {"hi4pi", "total"} or None
        Absorbing column in 1e22 cm^-2. None or "hi4pi": from HI4PI;
        "total": HI4PI plus H2 (Willingale et al. 2013). See `Xray`.
    ccds : sequence of int, optional
        Chips to use. Default: ACIS-I if the centre is on it, else the
        chip the centre is on.
    clean : bool
        Remove the flares (see the module documentation).
    detect : bool
        Find the point sources (wavdetect) and mask them, with the given
        masks; they are kept in `sources.reg` among the products, which
        can be edited.
    detect_exclude : float
        Detections closer than this to the centre (arcsec) are taken for
        the cluster core and dropped.
    psf : bool or int
        Simulate the PSFs of each band (MARX): True for the centre and 2
        rings of places around it, an int for that many rings (0: the
        centre only), False for none. See the module documentation.
    crop : float, optional
        Side of the square images, arcsec. Default: 2.2 times the outer
        annulus edge.
    store, store_path
        Keep the products (and emission tables) in `store_path`, and reuse
        them; see the module documentation.
    **kwargs
        The other settings of `Xray` (background, minexp,
        ne_nh, nsub, extend, emission_options, env, name).

    """

    def __init__(
        self,
        event_file,
        *,
        bands=None,
        radial_edges=None,
        masks=(),
        nh=None,
        ccds=None,
        clean=True,
        detect=True,
        detect_exclude=20.0,
        psf=True,
        crop=None,
        store=True,
        store_path="profiterol_products",
        **kwargs,
    ):
        event_file = Path(event_file).resolve()
        if not event_file.is_file():
            raise FileNotFoundError(event_file)
        head = _event_header(event_file)
        self.event_file = event_file
        self.obsid = str(head.get("OBS_ID", "")).strip() or None
        self.instrument = str(head.get("INSTRUME", "ACIS"))
        kwargs.setdefault("name", self.obsid or event_file.stem)
        for key in ("images", "exposures", "backgrounds", "psfs", "rmf",
                    "arf", "emission"):
            if key in kwargs:
                raise TypeError(
                    f"Chandra makes its own {key}: use Xray for ready-made "
                    "products."
                )
        super().__init__(
            radial_edges=radial_edges, masks=masks, nh=nh, store=store,
            store_path=store_path, **kwargs,
        )
        self.bands = AUTO if bands is None else _check_bands(bands)
        self.band_options = dict(BAND_OPTIONS)
        self.ccds = None if ccds is None else sorted(int(c) for c in ccds)
        self.clean = bool(clean)
        self.detect = bool(detect)
        self.detect_exclude = float(detect_exclude)
        self.sources = None
        self.energies = None
        self.band_radius = None
        self.psf = _psf_rings(psf)
        self.crop = None if crop is None else float(crop)
        self._reloaded = None

    @classmethod
    def reload(cls, store_path="profiterol_products", obsid=None, **kwargs):
        """Read stored products back, without the event file or CIAO.

        Parameters
        ----------
        store_path : str or Path
            The store the products were kept in.
        obsid : str or int, optional
            Which ObsID; needed only if the store holds several.
        **kwargs
            Settings of the observation as for `Chandra` (radial_edges,
            masks, nh, background, ...), except the bands: they are those
            of the stored products.

        """
        root = Path(store_path).resolve()
        if obsid is None:
            found = sorted(p.parent.name for p in root.glob("*/manifest.json"))
            if len(found) != 1:
                raise ValueError(
                    f"{root} holds {len(found)} stored observation(s)"
                    f"{': ' + ', '.join(found) if found else ''}: give obsid."
                )
            obsid = found[0]
        folder = root / str(obsid)
        try:
            manifest = json.loads((folder / "manifest.json").read_text())
            files = json.loads((folder / "products.json").read_text())
        except FileNotFoundError:
            raise FileNotFoundError(
                f"No stored products for ObsID {obsid} in {root}."
            ) from None
        for key in ("bands", "event_file", "images", "exposures", "store",
                    "store_path"):
            if key in kwargs:
                raise TypeError(
                    f"reload takes no {key}: it is that of the stored "
                    "products."
                )
        kwargs.setdefault("name", str(obsid))
        obs = cls.__new__(cls)
        Xray.__init__(obs, store=True, store_path=root, **kwargs)
        obs.event_file = Path(manifest["event_file"])
        obs.obsid = str(obsid)
        obs.instrument = manifest.get("instrument", "ACIS")
        obs.bands = _check_bands(files["bands"])
        settings = manifest.get("settings", {})
        obs.band_options = settings.get("band_options", dict(BAND_OPTIONS))
        obs.ccds = settings.get("ccds")
        obs.clean = settings.get("clean", True)
        obs.detect = settings.get("detect", True)
        obs.detect_exclude = settings.get("detect_exclude", 20.0)
        obs.sources = None
        obs.energies = None
        obs.psf = settings.get("psf", PSF_RINGS)
        obs.crop = settings.get("crop")
        obs._reloaded = folder
        return obs

    def define_bands(self, bands=None, **options):
        """Set the energy bands, (low, high) pairs in keV.

        None: choose them from the counts when the observation is added to
        the data. The counts within the radius of best 0.5-7 keV S/N (up
        to the outer annulus edge, without the masks; kept as
        `band_radius`), less the scaled blank-sky background, are split
        into contiguous bands each with a signal-to-noise ratio of at
        least `snr` (default 10) and `min_width` keV wide (0.3), over
        `energy_range` (0.5-7 keV); with more than `max_bands` (10) the
        target is raised.
        """
        self._open()
        unknown = set(options) - set(BAND_OPTIONS)
        if unknown:
            raise TypeError(
                f"Unknown band options: {', '.join(sorted(unknown))} "
                f"(use {', '.join(BAND_OPTIONS)})."
            )
        if options and bands is not None:
            raise ValueError("Band options apply to automatic bands only.")
        if self._reloaded is not None:
            raise RuntimeError(
                f"{self.name} is reloaded from stored products: its bands "
                "are theirs. Remake the products from the event file to "
                "change them."
            )
        self.bands = AUTO if bands is None else _check_bands(bands)
        self.band_options = {**BAND_OPTIONS, **options}

    # --- products
    def _manifest(self, data, stored=None):
        """Record what the products depend on: if it changes, remake them.

        The checksum of the event file is computed only if its size or
        modification time differ from the stored manifest's.
        """
        stat = self.event_file.stat()
        same = (
            stored is not None
            and stored.get("event_file") == str(self.event_file)
            and stored.get("event_size") == stat.st_size
            and stored.get("event_mtime") == stat.st_mtime_ns
        )
        auto = isinstance(self.bands, str)
        center = data.center.icrs
        manifest = dict(
            version=VERSION,
            event_file=str(self.event_file),
            event_size=stat.st_size,
            event_mtime=stat.st_mtime_ns,
            event_sha256=(stored["event_sha256"] if same
                          else _digest(self.event_file)),
            obsid=self.obsid,
            instrument=self.instrument,
            bands=None if auto else self.bands.tolist(),
            center=[round(center.ra.deg, 8), round(center.dec.deg, 8)],
            outer=float(self.edges[-1]),
            settings=dict(
                ccds=self.ccds, clean=self.clean, psf=self.psf,
                crop=self.crop, detect=self.detect,
                detect_exclude=self.detect_exclude,
                band_options=self.band_options if auto else None,
                # the responses weigh the unmasked events only
                masks=[repr(m) for m in self._shapes],
            ),
        )
        return json.loads(json.dumps(manifest))  # as stored: lists

    def _folder(self):
        if self.store:
            folder = self.store_path / (self.obsid or self.event_file.stem)
            folder.mkdir(parents=True, exist_ok=True)
            return folder
        # removed with the object (or at exit)
        self._tmp = tempfile.TemporaryDirectory(prefix="profiterol_")
        return Path(self._tmp.name)

    def _inputs(self, data):
        """Make the products (or reuse stored ones) and list them."""
        if self._reloaded is not None:
            folder = self._reloaded
            files = json.loads((folder / "products.json").read_text())
        else:
            folder = self._folder()
            stored = folder / "manifest.json"
            old = json.loads(stored.read_text()) if stored.is_file() else None
            manifest = self._manifest(data, old)
            if old == manifest:
                files = json.loads((folder / "products.json").read_text())
            else:
                stored.unlink(missing_ok=True)  # stale: never half-trusted
                files = _relative(self._make_products(folder, data), folder)
                (folder / "products.json").write_text(
                    json.dumps(files, indent=1)
                )
                stored.write_text(json.dumps(manifest, indent=1))
        files = _absolute(files, folder)
        self._folder_path = folder
        backgrounds, raw = files["backgrounds"], None
        kind = self.background.kind
        if self.background.needs_maps:
            key, events = (("stowed", "stowed.fits")
                           if kind == "physical"
                           else ("backgrounds", "blanksky.fits"))
            changed = False
            if not files.get(key):
                self._needs_events("particle (stowed) background maps")
                files[key] = self._make_stowed(folder, files)
                changed = True
            if not files.get(f"{key}_raw") and self.background.noise != "raw":
                if not (folder / events).is_file():
                    self._needs_events("template events")
                files[f"{key}_raw"] = _raw_template(
                    folder / events, files["images"], files["bands"],
                    folder, "stowed" if key == "stowed" else "blanksky")
                changed = True
            if changed:
                (folder / "products.json").write_text(
                    json.dumps(_relative(files, folder), indent=1)
                )
            backgrounds = files[key]
            raw = files.get(f"{key}_raw")
        self._set_files(files["images"], files["exposures"], backgrounds,
                        files["psfs"], raw)
        self._response.update(rmf=files["rmf"], arf=files["arf"])
        self.bands = _check_bands(files["bands"])
        self.band_radius = files.get("band_radius")
        self.energies = files.get("energies")
        if files.get("sources") and self.sources is None:
            self.sources = files["sources"]
            self._shapes = list(self._shapes) + read_regions(self.sources)
        return self._files

    def _needs_events(self, what):
        if self._reloaded is not None:
            raise ValueError(
                f"{self.name}: the stored products have no {what}; remake "
                "them from the event file with background="
                f"{self.background.kind!r}."
            )

    def _make_stowed(self, folder, files):
        """Particle-background maps from the ACIS stowed background.

        `blanksky` with `stowedbg=yes` (scaled on 9-12 keV, as the blank
        sky) and `blanksky_image` on the grid of each band's image: the
        maps of the physical background model, made on demand from the
        stored events (seconds, not a remake of the products).
        """
        aux = _auxiliary(self.event_file, _event_header(self.event_file))
        run = Runner(self.env, folder)
        stowed = folder / "stowed.fits"
        run("blanksky", evtfile=folder / "events.fits", outfile=stowed,
            asolfile=aux["asol"], weight_method="particle", stowedbg=True,
            random=0, clobber=True)
        out = []
        for k, image in enumerate(files["images"]):
            root = folder / f"band{k}_stowed"
            run("blanksky_image", bkgfile=stowed, outroot=root,
                imgfile=image, clobber=True)
            out.append(str(folder / f"band{k}_stowed_particle_bgnd.img"))
        run.cleanup()
        return out

    def _scale_prior(self):
        """One scale for the background maps of all bands, Gaussian at 1.

        Its width: the counting error of the 9-12 keV events of the
        observation and of the blank sky (stowed background in the
        physical mode), which set the scaling, and `BLANKSKY_SYSTEMATIC`
        in quadrature.
        """
        folder = getattr(self, "_folder_path", None)
        counts = []
        template = ("stowed.fits" if self.background.kind == "physical"
                    else "blanksky.fits")
        for name in ("events.fits", template):
            path = None if folder is None else folder / name
            if path is None or not path.is_file():
                return super()._scale_prior()
            with fits.open(path) as hdul:
                energy = np.asarray(hdul["EVENTS"].data["energy"], float)
            counts.append(np.sum((energy >= 9000.0) & (energy < 12000.0)))
        if min(counts) == 0:
            return super()._scale_prior()
        sigma = np.sqrt(1.0 / counts[0] + 1.0 / counts[1]
                        + BLANKSKY_SYSTEMATIC**2)
        return priors.gaussian(1.0, float(sigma))

    def _make_products(self, folder, data):
        """Run CIAO; return the file lists, by band, and the bands."""
        head = _event_header(self.event_file)
        aux = _auxiliary(self.event_file, head)
        run = Runner(self.env, folder)
        center = data.center.icrs
        wcs = _sky_wcs(head)
        x0, y0 = (float(v) for v in wcs.world_to_pixel(center))
        pixel = abs(wcs.wcs.cdelt[0]) * 3600.0  # arcsec
        outer = float(self.edges[-1])
        cluster = f"circle({x0:.3f},{y0:.3f},{outer / pixel:.3f})"
        side = self.crop or 2.2 * outer
        half = int(np.ceil(side / pixel / 2.0))
        xc, yc = np.floor(x0) + 0.5, np.floor(y0) + 0.5
        grid = f"{xc - half}:{xc + half}:1,{yc - half}:{yc + half}:1"
        common = dict(asolfile=aux["asol"], badpixfile=aux["bpix"],
                      maskfile=aux["mask"], xygrid=grid, binsize=1,
                      expmapthresh="1.5%", background="none", cleanup=True,
                      clobber=True)

        # 1. chips
        ccds = self.ccds or self._centre_chips(x0, y0)
        ccd = f"{min(ccds)}:{max(ccds)}" if ccds == list(
            range(min(ccds), max(ccds) + 1)) else ",".join(map(str, ccds))
        events = folder / "events.fits"
        run("dmcopy", f"{self.event_file}[ccd_id={ccd}]", events,
            clobber=True)

        def deflare(step, filt):
            """Light curve, lc_clean, and keep the good times."""
            run("dmextract", f"{events}[{filt}][bin time=::259.28]",
                folder / f"lc_{step}.fits", opt="ltc1", clobber=True)
            run("deflare", folder / f"lc_{step}.fits",
                folder / f"gti_{step}.fits", method="clean", nsigma=3,
                plot=False, save="")
            run("dmcopy", f"{events}[@{folder / f'gti_{step}.fits'}]",
                folder / "events_clean.fits", clobber=True)
            (folder / "events_clean.fits").replace(events)

        # 2. flares, particle background (9-12 keV, whole chips)
        if self.clean:
            deflare("hi", "energy=9000:12000")

        # 3. point sources
        sources = None
        if self.detect:
            sources = self._detect(run, folder, events, common, wcs, center)

        # 4. flares, 0.5-7 keV without the cluster and the sources
        if self.clean:
            region = folder / "lightcurve.reg"
            lines = ["field()", f"-{cluster}"]
            if sources is not None:
                lines += [f"-{s}" for s in self._physical(sources, wcs)]
            region.write_text("\n".join(lines) + "\n")
            deflare("lo", f"energy=500:7000,sky=region({region})")

        # 5. blank sky
        blank = folder / "blanksky.fits"
        run("blanksky", evtfile=events, outfile=blank, asolfile=aux["asol"],
            weight_method="particle", stowedbg=False, random=0,
            clobber=True)

        # 6. bands, and their effective energies
        shapes = list(self._shapes)
        if sources is not None:
            shapes += read_regions(sources)
        src, bkg, scale, keep = self._spectra(events, blank, wcs, center,
                                              shapes)
        bands = (_snr_bands(src, bkg, scale, **self.band_options)
                 if isinstance(self.bands, str) else self.bands.tolist())
        effs = [_effective_energy(src, bkg, scale, lo, hi)
                for lo, hi in bands]

        # 7. responses, weighted by the unmasked events in the circle
        unmasked = folder / "response_events.fits"
        with fits.open(events) as hdul:
            hdul["EVENTS"].data = hdul["EVENTS"].data[keep]
            hdul.writeto(unmasked, overwrite=True)
        region = folder / "response.reg"
        region.write_text(f"{cluster}\n")
        run("specextract", f"{unmasked}[sky=region({region})]",
            folder / "response", weight=True, correctpsf=False,
            bkgfile="", asp=aux["asol"], badpixfile=aux["bpix"],
            mskfile=aux["mask"], grouptype="NONE", binspec="NONE",
            bkgresp=False, binarfwmap=4, clobber=True)
        unmasked.unlink(missing_ok=True)
        out = {"bands": bands, "sources": sources,
               "band_radius": self.band_radius,
               "energies": [round(e, 4) for e in effs]}
        for key in ("rmf", "arf"):
            found = sorted(folder.glob(f"response*.*{key}"))
            if not found:
                raise RuntimeError(f"specextract made no {key}.")
            out[key] = str(found[0])
        with fits.open(out["arf"]) as hdul:
            arf = hdul["SPECRESP"].data
            energy = 0.5 * (arf["ENERG_LO"] + arf["ENERG_HI"])
            area = np.asarray(arf["SPECRESP"], float)

        # 8. per band: image, exposure (s, for this ARF), background, PSFs
        places = self._psf_places(wcs, x0, y0, outer / pixel)
        for key in _PRODUCTS:
            out[key] = []
        for k, ((lo, hi), eff) in enumerate(zip(bands, effs)):
            root = folder / f"band{k}"
            run("fluximage", events, root, bands=f"{lo:g}:{hi:g}:{eff:.4f}",
                units="default", psfecf="INDEF", **common)
            name = f"band{k}_{lo:g}-{hi:g}"
            image = folder / f"{name}_thresh.img"
            exposure = folder / f"band{k}_exposure.fits"
            with fits.open(folder / f"{name}_thresh.expmap") as hdul:
                hdu = hdul[0]
                # cm^2 s over the ARF at the effective energy: seconds,
                # keeping the spatial variation (vignetting, QE, chips)
                ref = float(np.interp(eff, energy, area))
                hdu.data = hdu.data / ref
                hdu.header["BUNIT"] = "s"
                hdu.header["ARFREF"] = (ref, "cm^2, ARF at ENERG_EF")
                hdu.header["ENERG_EF"] = (eff, "keV, effective energy")
                hdu.writeto(exposure, overwrite=True)
                expo, ewcs = hdu.data, WCS(hdu.header)
            run("blanksky_image", bkgfile=blank, outroot=root,
                imgfile=image, clobber=True)
            psfs = None
            if self.psf is not None:
                psfs = []
                for i, place in enumerate(places):
                    px, py = (int(np.floor(v + 0.5))
                              for v in ewcs.world_to_pixel(place))
                    if not (0 <= py < expo.shape[0] and 0 <= px < expo.shape[1]
                            and expo[py, px] > 0) and i > 0:
                        continue  # off the chips
                    proot = folder / f"band{k}_psf{i}"
                    run("simulate_psf", infile=image, outroot=proot,
                        ra=place.ra.deg, dec=place.dec.deg,
                        spectrumfile="", monoenergy=f"{eff:.4f}", flux=1e-3,
                        simulator="marx", projector="marx",
                        random_seed=int(self.obsid or 0) * 1000 + 50 * k + i,
                        blur=0.07, readout_streak=False, pileup=False,
                        ideal=True, extended=True, binsize=1, minsize=256,
                        numiter=3, keepiter=False, asolfile=aux["asol"])
                    path = folder / f"band{k}_psf{i}.psf"
                    with fits.open(path, mode="update") as hdul:
                        head = hdul[0].header
                        head["PSF_RA"] = (place.ra.deg, "deg, simulated at")
                        head["PSF_DEC"] = (place.dec.deg, "deg, simulated at")
                        head["PSF_E"] = (eff, "keV")
                    (folder / f"band{k}_psf{i}_projrays.fits").unlink(
                        missing_ok=True)
                    psfs.append(str(path))
            out["images"].append(str(image))
            out["exposures"].append(str(exposure))
            out["backgrounds"].append(
                str(folder / f"band{k}_particle_bgnd.img"))
            out["psfs"].append(psfs)
        run.cleanup()
        return out

    def _psf_places(self, wcs, x0, y0, outer):
        """Return the centre and `psf` rings of 6, 12, ... places around it.

        Ring m at m / (rings + 0.5) times the outer edge (`outer`, sky
        pixels), so the outermost zone reaches it.
        """
        xs, ys = [x0], [y0]
        rings = self.psf or 0
        for m in range(1, rings + 1):
            radius = outer * m / (rings + 0.5)
            phase = 0.5 * (m % 2 == 0)
            for i in range(6 * m):
                phi = 2.0 * np.pi * (i + phase) / (6 * m)
                xs.append(x0 + radius * np.cos(phi))
                ys.append(y0 + radius * np.sin(phi))
        return wcs.pixel_to_world(np.array(xs), np.array(ys))

    def _detect(self, run, folder, events, common, wcs, center):
        """Find the point sources (wavdetect); write sources.reg (ds9).

        On a 0.5-7 keV image with its exposure and PSF maps (39.3% ECF),
        wavelet scales 1-8 pixels and a threshold of one false source per
        image. Each mask is the 3-sigma ellipse of wavdetect or a circle
        of 3 PSF radii (39.3% ECF; ~95% of the counts), the larger.
        Detections within `detect_exclude` arcsec of the centre are
        dropped (the cluster core). The file can be edited by hand: it is
        read again on every run.
        """
        root = folder / "broad"
        run("fluximage", events, root, bands="0.5:7:2.3", units="default",
            psfecf=0.393, **common)
        image = folder / "broad_0.5-7_thresh.img"
        with fits.open(image) as hdul:
            npix = hdul[0].data.size
        run("wavdetect", infile=image, outfile=folder / "broad_src.fits",
            scellfile=folder / "broad_scell.fits",
            imagefile=folder / "broad_recon.fits",
            defnbkgfile=folder / "broad_nbkg.fits",
            regfile=folder / "broad_src.reg",
            expfile=folder / "broad_0.5-7_thresh.expmap",
            psffile=folder / "broad_0.5-7_thresh.psfmap",
            scales="1 2 4 8", sigthresh=f"{1.0 / npix:.3g}", ellsigma=3,
            clobber=True)
        with fits.open(folder / "broad_src.fits") as hdul:
            src = hdul[1].data
            ra = np.asarray(src["RA"], float)
            dec = np.asarray(src["DEC"], float)
            axes = np.asarray(src["R"], float).reshape(len(src), -1)
            angle = np.asarray(src["ROTANG"], float)
        pixel = abs(wcs.wcs.cdelt[0]) * 3600.0
        coords = SkyCoord(ra, dec, unit="deg")
        sep = coords.separation(center).arcsec
        # PSF radius (39.3% ECF, arcsec) at each source: the masks cover
        # 3 times it (about 95% of the counts), growing off-axis
        with fits.open(folder / "broad_0.5-7_thresh.psfmap") as hdul:
            psfmap = hdul[0].data
            pwcs = WCS(hdul[0].header)
        px, py = (np.round(v).astype(int)
                  for v in pwcs.world_to_pixel(coords))
        inside = ((px >= 0) & (px < psfmap.shape[1]) & (py >= 0)
                  & (py < psfmap.shape[0]))
        r39 = np.full(len(ra), np.nan)
        r39[inside] = psfmap[py[inside], px[inside]]
        r39 = np.where(np.isfinite(r39) & (r39 > 0), r39, 1.0)
        lines = ["# Region file format: DS9 version 4.1",
                 "# point sources found by wavdetect (profiterol)", "fk5"]
        for r, d, (a, b), t, s, p in zip(ra, dec, axes[:, :2], angle, sep,
                                         r39):
            if s < self.detect_exclude:
                continue
            # the 3 sigma ellipse (ellsigma) or 3 PSF radii, at least 2"
            a, b = (np.nan_to_num(v) * pixel for v in (a, b))
            a, b = max(a, 3.0 * p, 2.0), max(b, 3.0 * p, 2.0)
            lines.append(f'ellipse({r:.6f},{d:.6f},{a:.2f}",{b:.2f}",'
                         f"{t:.1f})")
        path = folder / "sources.reg"
        path.write_text("\n".join(lines) + "\n")
        for name in ("broad_scell.fits", "broad_recon.fits",
                     "broad_nbkg.fits"):
            (folder / name).unlink(missing_ok=True)
        return str(path)

    @staticmethod
    def _physical(path, wcs):
        """Convert the ellipses of a sources.reg to sky pixels, for CIAO."""
        pixel = abs(wcs.wcs.cdelt[0]) * 3600.0
        out = []
        for reg in read_regions(path):
            x, y = (float(v) for v in wcs.world_to_pixel(reg.center))
            a = reg.width.to_value("arcsec") / 2.0 / pixel
            b = reg.height.to_value("arcsec") / 2.0 / pixel
            t = reg.angle.to_value("deg")
            out.append(f"ellipse({x:.2f},{y:.2f},{a:.2f},{b:.2f},{t:.1f})")
        return out

    def _centre_chips(self, x0, y0):
        """ACIS-I if the centre is on it, else the chip it is on."""
        with fits.open(self.event_file) as hdul:
            ev = hdul["EVENTS"].data
            near = np.hypot(ev["x"] - x0, ev["y"] - y0) < 60.0  # ~30"
            chips = np.asarray(ev["ccd_id"][near])
        if chips.size == 0:
            raise ValueError(
                f"{self.name}: no events near the centre: is it in the "
                "field of view?"
            )
        chip = int(np.bincount(chips).argmax())
        return list(ACIS_I) if chip in ACIS_I else [chip]

    def _spectra(self, events, blank, wcs, center, shapes):
        """Energies of the counts and the blank sky where the cluster is.

        Sets `band_radius`, the radius of best 0.5-7 keV S/N (see
        `define_bands`). Returns the energies (keV) of the source and
        blank-sky events within it, unmasked, the scale of the blank sky
        (from the 9-12 keV counts, as `blanksky`) and which source events
        are unmasked within the outer edge (for the responses).
        """
        pixel = abs(wcs.wcs.cdelt[0]) * 3600.0
        outer = float(self.edges[-1])

        def read(path):
            with fits.open(path) as hdul:
                ev = hdul["EVENTS"].data
                return (np.asarray(ev["x"], float), np.asarray(ev["y"], float),
                        np.asarray(ev["energy"], float) / 1e3)

        def inside(x, y):
            """Give the radius (arcsec) of the unmasked events, else inf."""
            x0, y0 = (float(v) for v in wcs.world_to_pixel(center))
            rad = np.hypot(x - x0, y - y0) * pixel
            keep = rad < outer
            if shapes:
                half = int(np.ceil(outer / pixel)) + 1
                sub = wcs.deepcopy()
                sub.wcs.crpix = sub.wcs.crpix - (np.floor([x0, y0]) - half)
                shape = (2 * half + 1, 2 * half + 1)
                masked = pixel_mask(shapes, sub, shape)
                ix = np.floor(x - (np.floor(x0) - half) + 0.5).astype(int)
                iy = np.floor(y - (np.floor(y0) - half) + 0.5).astype(int)
                ok = keep & (ix >= 0) & (ix < shape[1]) & (iy >= 0) & (
                    iy < shape[0])
                keep[ok] &= ~masked[iy[ok], ix[ok]]
            return np.where(keep, rad, np.inf)

        sx, sy, se = read(events)
        bx, by, be = read(blank)
        high = (9.0, 12.0)
        n_src = np.sum((se >= high[0]) & (se < high[1]))
        n_bkg = np.sum((be >= high[0]) & (be < high[1]))
        if n_bkg == 0:
            raise RuntimeError("The blank sky has no 9-12 keV events.")
        scale = n_src / n_bkg
        rs, rb = inside(sx, sy), inside(bx, by)
        # the circle where the cluster stands out best (0.5-7 keV S/N)
        lo, hi = BAND_OPTIONS["energy_range"]
        es, eb = (se >= lo) & (se < hi), (be >= lo) & (be < hi)
        radii = np.geomspace(min(10.0, outer), outer, 40)
        n = np.array([np.sum(es & (rs < r)) for r in radii], float)
        b = np.array([np.sum(eb & (rb < r)) for r in radii]) * scale
        ratio = np.where(n + b > 0, (n - b) / np.sqrt(np.maximum(n + b, 1)),
                         0.0)
        self.band_radius = float(radii[np.argmax(ratio)])
        return (se[rs < self.band_radius], be[rb < self.band_radius], scale,
                np.isfinite(rs))
