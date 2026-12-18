import numpy as np
import pytest
from astropy.io import fits

from profiterol.data import auxiliary as aux


def test_healpix_pixel_centres_round_trip():
    for nside in (1, 2, 8, 1024):
        npix = 12 * nside**2
        pix = (np.arange(npix) if npix < 10000 else
               np.random.default_rng(0).integers(0, npix, 5000))
        lon, lat = aux.pix2ang(nside, pix)
        np.testing.assert_array_equal(aux.ang2pix(nside, lon, lat), pix)
    # every pixel is reached and they have equal areas
    rng = np.random.default_rng(1)
    z = rng.uniform(-1, 1, 200000)
    hits = np.bincount(
        aux.ang2pix(4, rng.uniform(0, 360, z.size), np.degrees(np.arcsin(z))),
        minlength=192,
    )
    assert hits.size == 192 and hits.min() > 0
    assert hits.std() / hits.mean() < 0.1


def test_disc_selects_the_pixels_within_the_radius():
    lon, lat = 33.3, -58.7
    pix = aux._disc(64, lon, lat, 3.0)
    clon, clat = aux.pix2ang(64, pix)
    assert np.all(aux._separation(lon, lat, clon, clat) <= 3.0)
    # and all of them: none missed among the neighbours
    every = np.arange(12 * 64**2)
    alon, alat = aux.pix2ang(64, every)
    near = every[aux._separation(lon, lat, alon, alat) <= 3.0]
    np.testing.assert_array_equal(np.sort(pix), near)
    # too small a radius: the pixel holding the target
    np.testing.assert_array_equal(aux._disc(64, lon, lat, 0.0),
                                  aux.ang2pix(64, lon, lat))


def test_molecular_column():
    assert aux.molecular_column(3e20, 0.0) == 0.0
    assert aux.molecular_column(1e23, 10.0) == pytest.approx(7.2e20)
    nhi, ebv = 4.3e20, 0.0486
    expect = 7.2e20 * (1 - np.exp(-nhi * ebv / 3e20)) ** 1.1
    assert aux.molecular_column(nhi, ebv) == pytest.approx(expect)


@pytest.fixture
def small_sky(tmp_path, monkeypatch):
    """An HI4PI-like table at Nside 8, N_HI = 1e20 (1 + pixel / 100)."""
    nside = 8
    monkeypatch.setattr(aux, "NSIDE", nside)
    npix = 12 * nside**2
    pix = np.arange(npix)
    lon, lat = aux.pix2ang(nside, pix)
    nhi = 1e20 * (1.0 + pix / 100.0)
    cols = [fits.Column("HPXINDEX", "K", array=pix),
            fits.Column("RA2000", "D", array=lon),
            fits.Column("DEC2000", "D", array=lat),
            fits.Column("GLON", "D", array=lon),
            fits.Column("GLAT", "D", array=lat),
            fits.Column("NHI", "D", array=nhi)]
    table = fits.BinTableHDU.from_columns(cols)
    table.header["NSIDE"] = nside
    table.header["ORDERING"] = "RING"
    path = tmp_path / "NHI_HPX.fits"
    fits.HDUList([fits.PrimaryHDU(np.zeros(1)), table]).writeto(path)
    raw = path.read_bytes()
    reads = []

    def read(url, start=None, stop=None):
        reads.append((start, stop))
        return raw if start is None else raw[start:stop]

    monkeypatch.setattr(aux, "_read", read)
    return nside, nhi, reads


def test_hi4pi_from_byte_ranges(small_sky):
    nside, nhi, reads = small_sky
    coord = (120.0, 30.0)  # ICRS
    gal = aux._coord(coord).galactic
    pix = aux._disc(nside, gal.l.deg, gal.b.deg, 10.0)
    assert pix.size > 1
    got = aux.hi4pi(coord, radius=10.0, path="nowhere")
    assert got == pytest.approx(nhi[pix].mean())
    assert all(start is not None for start, _ in reads)  # ranges only


class _Stream:
    def __init__(self, raw):
        self.raw, self.pos = raw, 0

    def read(self, n):
        out = self.raw[self.pos:self.pos + n]
        self.pos += len(out)
        return out

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_download_and_the_cache(small_sky, tmp_path, monkeypatch):
    nside, nhi, _ = small_sky
    raw = (tmp_path / "NHI_HPX.fits").read_bytes()
    monkeypatch.setattr(aux.urllib.request, "urlopen",
                        lambda url, timeout: _Stream(raw))
    out = aux.download_auxiliary("hi4pi", path=tmp_path / "aux")
    np.testing.assert_allclose(np.load(out["hi4pi"]), nhi, rtol=1e-6)

    def offline(*args, **kwargs):
        raise AssertionError("read the network")

    monkeypatch.setattr(aux, "_read", offline)
    coord = (120.0, 30.0)
    cache = tmp_path / "nh.json"
    hi = aux.hydrogen_column(coord, radius=10.0, path=tmp_path / "aux",
                             cache=cache)
    total = aux.hydrogen_column(coord, kind="total", radius=10.0,
                                ebv=0.05, path=tmp_path / "aux", cache=cache)
    assert total == pytest.approx(
        hi + 2 * aux.molecular_column(hi * 1e22, 0.05) / 1e22, rel=1e-4
    )
    # values come back from the cache, without the map
    (tmp_path / "aux" / aux.HI4PI_FILE).unlink()
    assert aux.hydrogen_column(coord, radius=10.0, cache=cache) == hi
    with pytest.raises(ValueError):
        aux.hydrogen_column(coord, kind="dust")


def test_no_positive_column_is_an_error(small_sky, monkeypatch):
    monkeypatch.setattr(aux, "hi4pi", lambda *a, **k: -1e20)
    with pytest.raises(ValueError, match="give nh"):
        aux.hydrogen_column((266.4, -28.9))
