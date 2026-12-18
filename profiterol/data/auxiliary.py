"""Auxiliary data: the Galactic absorbing column towards a target.

`hydrogen_column` gives the column density in 1e22 cm^-2:

- "hi4pi": atomic hydrogen from the HI4PI survey (HI4PI Collaboration
  2016, A&A 594, A116), the mean of the HEALPix pixels (Nside 1024, 3.4
  arcmin, beam 16.2 arcmin) whose centres are within `radius` of the
  target (the pixel holding the target if there is none);
- "total": N_HI + 2 N_H2, with the molecular column of Willingale et al.
  (2013, MNRAS 431, 394, eq. 7),
  N_H2 = 7.2e20 [1 - exp(-N_HI E(B-V) / 3e20)]^1.1 cm^-2,
  and E(B-V) of Schlegel, Finkbeiner & Davis (1998) from the IRSA dust
  service (or given).

The HI4PI map is read from `download_auxiliary("hi4pi")`'s copy if there
is one (offline use), and otherwise only the rows around the target are
read from the LAMBDA file with HTTP range requests.
"""

import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

HI4PI_URL = (
    "https://lambda.gsfc.nasa.gov/data/foregrounds/HI4PI/NHI_HPX.fits"
)
HI4PI_FILE = "hi4pi_nhi.npy"
NSIDE = 1024
IRSA_DUST = "https://irsa.ipac.caltech.edu/cgi-bin/DUST/nph-dust"
KINDS = ("hi4pi", "total")
# Willingale et al. (2013), eq. 7
H2_MAX, H2_NC, H2_ALPHA = 7.2e20, 3.0e20, 1.1
_FITS_BLOCK = 2880


def auxiliary_path(path=None):
    """Return the folder for auxiliary maps.

    `path`, else the environment variable PROFITEROL_AUXILIARY, else
    ~/.profiterol/auxiliary.
    """
    if path is None:
        path = os.environ.get(
            "PROFITEROL_AUXILIARY", Path.home() / ".profiterol" / "auxiliary"
        )
    return Path(path).expanduser()


# --- HEALPix, RING ordering (Gorski et al. 2005)
def ang2pix(nside, lon, lat):
    """Return the RING pixel holding (lon, lat) in degrees."""
    lon = np.atleast_1d(np.asarray(lon, float))
    lat = np.atleast_1d(np.asarray(lat, float))
    z = np.sin(np.radians(lat))
    za = np.abs(z)
    tt = np.mod(np.radians(lon), 2.00 * np.pi) / (0.50 * np.pi)  # [0, 4)
    pix = np.empty(z.shape, dtype=np.int64)

    eq = za <= 2.00 / 3.00
    t1 = nside * (0.50 + tt[eq])
    t2 = nside * z[eq] * 0.75
    jp = (t1 - t2).astype(np.int64)
    jm = (t1 + t2).astype(np.int64)
    ir = nside + 1 + jp - jm
    kshift = 1 - (ir & 1)
    ip = np.mod((jp + jm - nside + kshift + 1) // 2, 4 * nside)
    pix[eq] = 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip

    cap = ~eq
    tp = tt[cap] - np.floor(tt[cap])
    tmp = nside * np.sqrt(3.00 * (1.00 - za[cap]))
    jp = (tp * tmp).astype(np.int64)
    jm = ((1.00 - tp) * tmp).astype(np.int64)
    ir = jp + jm + 1
    ip = np.mod((tt[cap] * ir).astype(np.int64), 4 * ir)
    pix[cap] = np.where(
        z[cap] > 0, 2 * ir * (ir - 1) + ip,
        12 * nside**2 - 2 * ir * (ir + 1) + ip,
    )
    return pix


def pix2ang(nside, pix):
    """Return the (lon, lat) in degrees of the centres of RING pixels."""
    pix = np.atleast_1d(np.asarray(pix, dtype=np.int64))
    npix, ncap = 12 * nside**2, 2 * nside * (nside - 1)
    z = np.empty(pix.shape)
    phi = np.empty(pix.shape)

    north = pix < ncap
    p = pix[north]
    ir = (1 + np.sqrt(1 + 2 * p).astype(np.int64)) >> 1
    iphi = p + 1 - 2 * ir * (ir - 1)
    z[north] = 1.00 - ir**2 / (3.00 * nside**2)
    phi[north] = (iphi - 0.50) * np.pi / (2.00 * ir)

    belt = (pix >= ncap) & (pix < npix - ncap)
    p = pix[belt] - ncap
    ir = p // (4 * nside) + nside
    iphi = p % (4 * nside) + 1
    fodd = np.where((ir + nside) & 1, 1.00, 0.50)
    z[belt] = (2 * nside - ir) * 2.00 / (3.00 * nside)
    phi[belt] = (iphi - fodd) * np.pi / (2.00 * nside)

    south = pix >= npix - ncap
    p = npix - pix[south]
    ir = (1 + np.sqrt(2 * p - 1).astype(np.int64)) >> 1
    iphi = 4 * ir + 1 - (p - 2 * ir * (ir - 1))
    z[south] = -1.00 + ir**2 / (3.00 * nside**2)
    phi[south] = (iphi - 0.50) * np.pi / (2.00 * ir)

    return np.degrees(phi), np.degrees(np.arcsin(np.clip(z, -1, 1)))


def _separation(lon1, lat1, lon2, lat2):
    """Angular distance in degrees (haversine)."""
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = (np.sin(0.50 * (lat2 - lat1)) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin(0.50 * (lon2 - lon1)) ** 2)
    return np.degrees(2.00 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def _disc(nside, lon, lat, radius):
    """Return the pixels whose centres are within `radius` (deg).

    The pixel holding (lon, lat) if there is none.
    """
    size = np.degrees(np.sqrt(4.00 * np.pi / (12 * nside**2)))
    reach = radius + 2.00 * size
    step = size / 4.00
    grid = np.arange(-reach, reach + step, step)
    dy, dx = np.meshgrid(grid, grid, indexing="ij")
    keep = np.hypot(dx, dy) <= reach
    glat = np.clip(lat + dy[keep], -90.00, 90.00)
    glon = lon + dx[keep] / max(np.cos(np.radians(lat)), 1e-3)
    cand = np.unique(ang2pix(nside, glon, glat))
    clon, clat = pix2ang(nside, cand)
    sel = cand[_separation(lon, lat, clon, clat) <= radius]
    return sel if sel.size else ang2pix(nside, lon, lat)


# --- the HI4PI table
def _read(url, start=None, stop=None):
    """Read bytes [start, stop) of `url` (all if start is None)."""
    req = urllib.request.Request(url)
    if start is not None:
        req.add_header("Range", f"bytes={start}-{stop - 1}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        if start is not None and resp.status != 206:
            raise RuntimeError(f"{url} does not serve byte ranges.")
        return resp.read()


def _header(head, start):
    """Parse the FITS header at byte `start`: (cards dict, data start)."""
    cards, pos = {}, start
    while True:
        if pos + 80 > len(head):
            raise RuntimeError("HI4PI: the table header was not read whole.")
        card = head[pos:pos + 80].decode("ascii")
        pos += 80
        if card.startswith("END "):
            break
        m = re.match(r"(\w+)\s*=\s*'?([^'/]*?)'?\s*(/|$)", card)
        if m:
            cards[m.group(1)] = m.group(2).strip()
    return cards, start + -(-(pos - start) // _FITS_BLOCK) * _FITS_BLOCK


def _table_layout(head):
    """Return (data offset, row length, nrows, NHI offset) of the table."""
    primary, pos = _header(head, 0)
    size = abs(int(primary["BITPIX"])) // 8
    for k in range(1, int(primary.get("NAXIS", 0)) + 1):
        size *= int(primary[f"NAXIS{k}"])
    if int(primary.get("NAXIS", 0)) == 0:
        size = 0
    pos += -(-size // _FITS_BLOCK) * _FITS_BLOCK
    ext, offset = _header(head, pos)
    sizes = {"K": 8, "D": 8, "E": 4, "J": 4}
    pos, nhi = 0, None
    for k in range(1, int(ext["TFIELDS"]) + 1):
        if ext[f"TTYPE{k}"] == "NHI":
            if ext[f"TFORM{k}"] not in ("D", "1D"):
                raise RuntimeError("HI4PI: unexpected NHI format.")
            nhi = pos
        pos += sizes[ext[f"TFORM{k}"][-1]]
    if (int(ext["NAXIS1"]) != pos or int(ext["NAXIS2"]) != 12 * NSIDE**2
            or ext.get("ORDERING") != "RING" or nhi is None
            or ext.get("TTYPE1") != "HPXINDEX"):
        raise RuntimeError("HI4PI: unexpected table layout.")
    return offset, pos, int(ext["NAXIS2"]), nhi


def _remote_nhi(pix, url=HI4PI_URL):
    """Read NHI (cm^-2) of `pix` from the remote table, by byte ranges."""
    offset, row, _, col = _table_layout(_read(url, 0, 4 * _FITS_BLOCK))
    pix = np.sort(np.asarray(pix))
    runs = np.split(pix, np.flatnonzero(np.diff(pix) > 64) + 1)
    values = {}
    for run in runs:
        lo, hi = int(run[0]), int(run[-1]) + 1
        raw = _read(url, offset + lo * row, offset + hi * row)
        rows = np.frombuffer(raw, dtype=np.uint8).reshape(hi - lo, row)
        index = rows[:, :8].copy().view(">i8").ravel()
        if not np.array_equal(index, np.arange(lo, hi)):
            raise RuntimeError("HI4PI: the rows are not in pixel order.")
        nhi = rows[:, col:col + 8].copy().view(">f8").ravel()
        values.update(zip(range(lo, hi), nhi))
    return np.array([values[int(p)] for p in pix])


def download_auxiliary(maps=("hi4pi",), path=None, overwrite=False,
                       url=HI4PI_URL):
    """Download the auxiliary maps, for offline use.

    Parameters
    ----------
    maps : sequence of str
        Which maps: "hi4pi" (the HI4PI column-density map, 577 MB read;
        the NHI column is kept as float32, 50 MB).
    path : str or Path, optional
        Where to keep them (see `auxiliary_path`).
    overwrite : bool
        Download again even if the file is there.
    url : str
        Where the HI4PI table is (LAMBDA).

    Returns
    -------
    dict
        The path of each map.

    """
    maps = [maps] if isinstance(maps, str) else list(maps)
    unknown = set(maps) - {"hi4pi"}
    if unknown:
        raise ValueError(f"Unknown maps {sorted(unknown)}: use 'hi4pi'.")
    folder = auxiliary_path(path)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    target = folder / HI4PI_FILE
    if overwrite or not target.exists():
        offset, row, nrows, col = _table_layout(
            _read(url, 0, 4 * _FITS_BLOCK)
        )
        nhi = np.empty(nrows, dtype=np.float32)
        chunk = 1 << 18
        with urllib.request.urlopen(url, timeout=120) as resp:
            resp.read(offset)
            done = 0
            while done < nrows:
                n = min(chunk, nrows - done)
                raw = resp.read(n * row)
                while len(raw) < n * row:
                    more = resp.read(n * row - len(raw))
                    if not more:
                        raise RuntimeError("HI4PI: download cut short.")
                    raw += more
                rows = np.frombuffer(raw, dtype=np.uint8).reshape(n, row)
                index = rows[:, :8].copy().view(">i8").ravel()
                if index[0] != done or index[-1] != done + n - 1:
                    raise RuntimeError("HI4PI: rows not in pixel order.")
                nhi[done:done + n] = rows[:, col:col + 8].copy().view(">f8")[
                    :, 0
                ]
                done += n
        tmp = target.with_suffix(".tmp.npy")
        np.save(tmp, nhi)
        tmp.replace(target)
    out["hi4pi"] = target
    return out


def hi4pi(coord, radius=0.1, path=None):
    """Return the HI4PI N_HI towards `coord` in cm^-2.

    The mean of the pixels whose centres are within `radius` degrees (the
    pixel holding `coord` if there is none).
    """
    gal = _coord(coord).galactic
    pix = _disc(NSIDE, gal.l.deg, gal.b.deg, float(radius))
    local = auxiliary_path(path) / HI4PI_FILE
    if local.exists():
        nhi = np.load(local, mmap_mode="r")[pix].astype(float)
    else:
        nhi = _remote_nhi(pix)
    return float(np.mean(nhi))


def sfd_ebv(coord):
    """Return E(B-V) of Schlegel et al. (1998) from the IRSA dust service."""
    icrs = _coord(coord).icrs
    query = urllib.parse.urlencode({
        "locstr": f"{icrs.ra.deg:.6f} {icrs.dec.deg:.6f} equ j2000",
        "regSize": "2.0",
    })
    text = _read(f"{IRSA_DUST}?{query}").decode()
    m = re.search(r"<refPixelValueSFD>\s*([-+0-9.eE]+)", text)
    if m is None:
        raise RuntimeError("IRSA dust service: no E(B-V) in the answer.")
    return float(m.group(1))


def molecular_column(nhi, ebv):
    """Return N_H2 in cm^-2 (Willingale et al. 2013, eq. 7)."""
    return H2_MAX * (1.00 - np.exp(-nhi * ebv / H2_NC)) ** H2_ALPHA


def _coord(coord):
    if isinstance(coord, SkyCoord):
        return coord
    ra, dec = coord
    return SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")


def hydrogen_column(coord, kind="hi4pi", radius=0.1, ebv=None, path=None,
                    cache=None):
    """Return the Galactic absorbing column towards `coord` in 1e22 cm^-2.

    Parameters
    ----------
    coord : SkyCoord or (float, float)
        The target; (ra, dec) in degrees are ICRS.
    kind : {"hi4pi", "total"}
        Atomic hydrogen only, or N_HI + 2 N_H2 (Willingale et al. 2013).
    radius : float
        Radius in degrees over which the HI4PI pixels are averaged.
    ebv : float, optional
        E(B-V) for "total". Default: SFD from the IRSA dust service.
    path : str or Path, optional
        Folder of the downloaded maps (see `auxiliary_path`).
    cache : str or Path, optional
        A JSON file keeping the values already found.

    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}.")
    icrs = _coord(coord).icrs
    key = (f"{kind} {icrs.ra.deg:.5f} {icrs.dec.deg:.5f} r={radius:g}"
           + ("" if ebv is None else f" ebv={ebv:g}"))
    stored = {}
    if cache is not None and Path(cache).exists():
        stored = json.loads(Path(cache).read_text())
        if key in stored:
            return stored[key]
    nh = hi4pi(icrs, radius=radius, path=path)
    if not nh > 0:
        raise ValueError(
            f"HI4PI gives N_HI = {nh:.3g} cm^-2 towards {icrs.to_string()} "
            "(absorption against a bright continuum source?): give nh."
        )
    if kind == "total":
        ebv = sfd_ebv(icrs) if ebv is None else float(ebv)
        nh = nh + 2.00 * molecular_column(nh, ebv)
    value = round(nh / 1e22, 6)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        stored[key] = value
        Path(cache).write_text(json.dumps(stored, indent=1))
    return value
