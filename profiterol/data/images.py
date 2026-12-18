"""Images on the sky: reading, pixel scales, and blurred annuli.

Shared by the observations that are reduced from images (X-ray counts,
Compton-y maps).
"""

import warnings

import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy.signal import fftconvolve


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


def _psf_matrix(index, weight, kernels, nann, zone=None, source=None,
                nsource=None):
    """C_ij = sum_{p in i} weight_p (kernel_p * ring_j)(p), ring by ring.

    `kernels` is one PSF image or a list; with a list, `zone` gives the
    kernel of each pixel (the PSF where the counts land). The rings j are
    those of `index` (the annuli i), or of `source`, an index image of
    `nsource` other rings (e.g. a model grid wider than the data). Each
    ring is convolved in a cut-out just larger than the ring plus the
    kernel, per zone just larger than the part of the zone it reaches,
    which keeps the inner rings and the zones cheap.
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
    if source is None:
        source, nsource = index, nann
    matrix = np.zeros((nann, nsource))
    for j in range(nsource):
        ring = source == j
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
