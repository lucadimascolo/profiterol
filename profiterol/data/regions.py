"""Sky masks: ds9 region files, including the pie sectors (`panda`).

The `regions` package reads most ds9 shapes but silently skips `panda`.
`read_regions` reads a file line by line: `panda` shapes become `Sector`s
and everything else is handed to `regions`. Every shape is in sky
coordinates; `pixel_mask` turns a list of them into a boolean image.
"""

import re
import warnings

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

_UNITS = {'"': u.arcsec, "'": u.arcmin, "d": u.deg, "": u.deg}
_NUMBER = r"([-+0-9.eE]+)"


class Sector:
    """A pie sector (annular wedge) on the sky.

    Parameters
    ----------
    center : SkyCoord
        Centre of the sector.
    angles : (float, float)
        Start and stop angles in degrees, counter-clockwise from West
        (0 = West, 90 = North), as ds9 for sky regions. The sector runs
        from start to stop counter-clockwise; stop may exceed 360.
    radii : (Quantity, Quantity)
        Inner and outer radius (angles).

    """

    def __init__(self, center, angles, radii):
        if not isinstance(center, SkyCoord):
            raise TypeError("center must be a SkyCoord.")
        start, stop = (float(a) for a in angles)
        if stop <= start:
            stop += 360.00 * np.ceil((start - stop) / 360.00 + 1e-12)
        if stop - start > 360.00:
            raise ValueError("A sector cannot span more than 360 degrees.")
        inner, outer = (u.Quantity(r, u.arcsec) for r in radii)
        if inner < 0 or outer <= inner:
            raise ValueError("Radii must satisfy 0 <= inner < outer.")
        self.center = center
        self.angles = (start, stop)
        self.radii = (inner, outer)

    def __repr__(self):
        inner, outer = (r.to_value(u.arcsec) for r in self.radii)
        return (
            f"Sector(center=({self.center.ra.deg:.6f}, "
            f"{self.center.dec.deg:.6f}), angles={self.angles}, "
            f"radii=({inner:g}, {outer:g}) arcsec)"
        )

    def contains(self, coords):
        """Return whether sky positions fall inside the sector."""
        sep = self.center.separation(coords)
        # position angle is measured East of North; ds9 counts from West
        pa = self.center.position_angle(coords).to_value(u.deg)
        theta = np.mod(pa + 90.00, 360.00)
        start, stop = self.angles
        inside = np.mod(theta - start, 360.00) <= stop - start
        if np.isclose(stop - start, 360.00):
            inside = np.ones_like(inside, dtype=bool)
        return (sep >= self.radii[0]) & (sep < self.radii[1]) & inside


def _quantity(text):
    match = re.fullmatch(_NUMBER + r"([\"'d]?)", text.strip())
    if match is None:
        raise ValueError(f"Cannot read the angle {text!r}.")
    return float(match.group(1)) * _UNITS[match.group(2)]


def _panda(args, frame):
    """Turn the arguments of a ds9 panda into Sectors."""
    values = [a.strip() for a in args.split(",")]
    if len(values) != 8:
        raise ValueError(f"A panda needs 8 arguments, got {len(values)}.")
    ra, dec = float(values[0]), float(values[1])
    start, stop, nangle = float(values[2]), float(values[3]), int(values[4])
    inner, outer = _quantity(values[5]), _quantity(values[6])
    nradius = int(values[7])
    center = SkyCoord(ra, dec, unit="deg", frame=frame)
    if stop <= start:
        stop += 360.00
    angles = np.linspace(start, stop, nangle + 1)
    radii = np.linspace(inner.to_value(u.arcsec), outer.to_value(u.arcsec),
                        nradius + 1) * u.arcsec
    return [
        Sector(center, (a0, a1), (r0, r1))
        for a0, a1 in zip(angles[:-1], angles[1:])
        for r0, r1 in zip(radii[:-1], radii[1:])
    ]


def read_regions(path):
    """Read a ds9 region file, `panda` shapes included.

    Only sky frames (fk5, icrs) are supported. Shapes marked as excluded
    (a leading `-`) are refused: masks are built from the shapes to mask.
    """
    import regions

    frame, out = None, []
    with open(path) as f:
        lines = f.read().splitlines()
    for raw in lines:
        line = raw.split("#")[0].strip()
        if not line or line.startswith("global"):
            continue
        if line.lower() in ("fk5", "icrs", "j2000"):
            frame = "icrs" if line.lower() == "icrs" else "fk5"
            continue
        if line.lower() in ("image", "physical", "galactic", "ecliptic"):
            raise ValueError(f"{path}: only fk5/icrs regions are supported.")
        if line.startswith("-"):
            raise ValueError(f"{path}: excluded shapes are not supported.")
        match = re.fullmatch(r"panda\s*\((.*)\)", line)
        if match:
            out += _panda(match.group(1), frame or "fk5")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            parsed = regions.Regions.parse(
                f"{frame or 'fk5'}\n{line}", format="ds9"
            )
        out += list(parsed)
    return out


def pixel_mask(shapes, wcs, shape):
    """Boolean image: True where any of the shapes falls (pixel centres)."""
    mask = np.zeros(shape, dtype=bool)
    if not shapes:
        return mask
    y, x = np.indices(shape)
    coords = None
    for reg in shapes:
        if isinstance(reg, Sector):
            if coords is None:
                coords = wcs.pixel_to_world(x, y)
            mask |= reg.contains(coords)
        else:
            pix = reg.to_pixel(wcs)
            sub = pix.to_mask(mode="center").to_image(shape)
            if sub is not None:
                mask |= sub.astype(bool)
    return mask
