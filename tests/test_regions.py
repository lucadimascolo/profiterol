from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

from profiterol.data import Sector, pixel_mask, read_regions

ROOT = Path(__file__).resolve().parents[2]
REGIONS = ROOT / "data" / "SPT2106" / "regions"
C = SkyCoord(316.52, -58.74, unit="deg")


def offset(theta, r=30.0):
    """Sky position at ds9 angle theta (0 = W, 90 = N) and r arcsec."""
    pa = (theta - 90.0) * u.deg  # position angle, East of North
    return C.directional_offset_by(pa, r * u.arcsec)


def wcs(n=201, pix=1.0):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [C.ra.deg, C.dec.deg]
    w.wcs.crpix = [(n + 1) / 2, (n + 1) / 2]
    w.wcs.cdelt = [-pix / 3600, pix / 3600]
    return w


def test_sector_angles_follow_ds9():
    sec = Sector(C, (85.87, 365.18), (0, 96.57))
    inside = {t: bool(sec.contains(offset(t))) for t in (0, 45, 90, 180, 270)}
    assert inside == {0: True, 45: False, 90: True, 180: True, 270: True}
    se = Sector(C, (185.0, 265.0), (0, 60))
    assert bool(se.contains(offset(225)))  # south-east
    assert not bool(se.contains(offset(45)))


def test_sector_radii_and_errors():
    sec = Sector(C, (0, 360), (10, 20))
    assert bool(sec.contains(offset(123, 15)))
    assert not bool(sec.contains(offset(123, 5)))
    assert not bool(sec.contains(offset(123, 25)))
    assert Sector(C, (300, 30), (0, 1)).angles == (300.0, 390.0)
    with pytest.raises(ValueError):
        Sector(C, (0, 10), (20, 10))
    with pytest.raises(TypeError):
        Sector((1, 2), (0, 10), (0, 10))


def test_pixel_mask_area():
    w = wcs()
    sec = Sector(C, (0, 90), (0, 80))
    mask = pixel_mask([sec], w, (201, 201))
    np.testing.assert_allclose(mask.sum(), np.pi * 80**2 / 4, rtol=0.03)
    # the north-west quadrant: up (N, +y) and right (W, +x) of centre
    y, x = np.nonzero(mask)
    assert np.all(x >= 99) and np.all(y >= 99)


def test_read_regions(tmp_path):
    f = tmp_path / "r.reg"
    f.write_text(
        "# Region file format: DS9 version 4.1\n"
        "global color=green\nfk5\n"
        'circle(316.5,-58.7,5.0")\n'
        'ellipse(316.4,-58.8,7.6",5.2",154.2) # color=white\n'
        'panda(316.52,-58.74,0,180,2,0",60",1)\n'
    )
    shapes = read_regions(f)
    kinds = [type(s).__name__ for s in shapes]
    assert kinds == ["CircleSkyRegion", "EllipseSkyRegion", "Sector", "Sector"]
    assert shapes[2].angles == (0.0, 90.0)
    assert shapes[3].radii[1].to_value(u.arcsec) == pytest.approx(60.0)


def test_read_regions_refuses(tmp_path):
    f = tmp_path / "r.reg"
    f.write_text("image\ncircle(10,10,5)\n")
    with pytest.raises(ValueError, match="fk5"):
        read_regions(f)
    f.write_text('fk5\n-circle(316.5,-58.7,5.0")\n')
    with pytest.raises(ValueError, match="excluded"):
        read_regions(f)


@pytest.mark.skipif(not REGIONS.is_dir(), reason="needs the SPT2106 data")
def test_spt2106_regions():
    src = read_regions(REGIONS / "SPT2106_sources_fk5.reg")
    assert len(src) == 81
    pie = read_regions(
        REGIONS / "SPT2106_cluster_excl_south_east_rmin-0asec_fk5.reg"
    )
    assert len(pie) == 1 and isinstance(pie[0], Sector)
    assert pie[0].angles == pytest.approx((85.87399, 365.18386))
