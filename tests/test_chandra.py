import json

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from profiterol.data import Chandra, Data, xray
from profiterol.data.xray import Flat, Template
from profiterol.data.xray.chandra import (
    _auxiliary,
    _effective_energy,
    _psf_rings,
    _snr_bands,
)

C = SkyCoord(316.52, -58.74, unit="deg")
N, PIX = 61, 2.0
EDGES = np.linspace(0, 50, 11)
BANDS = [(0.5, 2.0), (2.0, 7.0)]


def event_file(path, obsid=101, telescope="CHANDRA", table="EVENTS"):
    cols = [fits.Column(name="energy", format="E", array=[1000.0, 3000.0])]
    events = fits.BinTableHDU.from_columns(cols, name=table)
    events.header["TELESCOP"] = telescope
    events.header["OBS_ID"] = obsid
    events.header["INSTRUME"] = "ACIS"
    fits.HDUList([fits.PrimaryHDU(), events]).writeto(path)
    return path


def image(path, value):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [C.ra.deg, C.dec.deg]
    w.wcs.crpix = [(N + 1) / 2, (N + 1) / 2]
    w.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    fits.PrimaryHDU(np.full((N, N), float(value)), w.to_header()).writeto(
        path, overwrite=True
    )
    return str(path)


@pytest.fixture
def fake_ciao(monkeypatch):
    """Stand in for the CIAO run: write flat products, count the runs."""
    runs = []

    def make(self, folder, data):
        runs.append(folder)
        bands = BANDS if isinstance(self.bands, str) else self.bands.tolist()
        out = {k: [] for k in ("images", "exposures", "backgrounds", "psfs")}
        for k, _ in enumerate(bands):
            out["images"].append(image(folder / f"img{k}.fits", k + 1))
            out["exposures"].append(image(folder / f"exp{k}.fits", 1e4))
            out["backgrounds"].append(image(folder / f"bkg{k}.fits", 0.01))
            out["psfs"].append(None)
        for name in ("rmf", "arf"):
            (folder / f"resp.{name}").write_bytes(b"")
            out[name] = str(folder / f"resp.{name}")
        out["bands"] = bands
        return out

    monkeypatch.setattr(Chandra, "_make_products", make)
    monkeypatch.setattr(xray.base, "hydrogen_column",
                        lambda coord, kind, cache: 0.05)
    return runs


def chandra(evt, **kw):
    kw.setdefault("radial_edges", EDGES)
    kw.setdefault("background", Flat(radius=20.0))
    return Chandra(evt, **kw)


def test_event_file_checks(tmp_path):
    with pytest.raises(FileNotFoundError):
        Chandra(tmp_path / "missing.fits")
    with pytest.raises(ValueError, match="not a Chandra"):
        Chandra(event_file(tmp_path / "x.fits", telescope="XMM"))
    with pytest.raises(ValueError, match="no EVENTS"):
        Chandra(event_file(tmp_path / "s.fits", table="SPECTRUM"))
    evt = event_file(tmp_path / "evt.fits")
    obs = Chandra(evt)
    assert obs.name == obs.obsid == "101"
    assert obs.bands == "auto"
    with pytest.raises(TypeError, match="makes its own images"):
        Chandra(evt, images=["a.fits"])


def test_settings_after_creation(tmp_path):
    obs = Chandra(event_file(tmp_path / "evt.fits"),
                  store_path=tmp_path / "store")
    obs.define_bands([(0.5, 2.0)])
    np.testing.assert_allclose(obs.bands, [(0.5, 2.0)])
    obs.define_bands()  # back to automatic
    assert obs.bands == "auto"
    obs.define_annuli(EDGES)
    with pytest.raises(ValueError, match="low < high"):
        obs.define_bands([(2.0, 1.0)])


def test_auxiliary_files_must_be_there(tmp_path):
    evt = event_file(tmp_path / "evt.fits")
    obs = chandra(evt, store_path=tmp_path / "store")
    with pytest.raises(ValueError, match="no ASOLFILE"):
        Data(C, obs)
    assert obs.data is None
    assert not (tmp_path / "store" / "101" / "manifest.json").exists()
    with fits.open(evt, mode="update") as hdul:
        for key, name in (("ASOLFILE", "pcadf_asol1.fits"),
                          ("BPIXFILE", "bpix1.fits"),
                          ("MASKFILE", "msk1.fits")):
            hdul["EVENTS"].header[key] = name
    for name in ("pcadf_asol1.fits", "bpix1.fits"):
        (tmp_path / name).write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="msk1.fits .the MASKFILE"):
        Data(C, chandra(evt, store_path=tmp_path / "store"))
    (tmp_path / "msk1.fits").write_bytes(b"")
    head = fits.getheader(evt, "EVENTS")
    aux = _auxiliary(evt, head)
    assert aux["asol"] == [str(tmp_path / "pcadf_asol1.fits")]
    assert aux["mask"] == str(tmp_path / "msk1.fits")


def test_bands_from_the_signal_to_noise():
    rng = np.random.default_rng(0)
    src = rng.exponential(1.5, 20000) + 0.5  # many counts at low energy
    bkg = rng.uniform(0.5, 7.0, 5000)
    bands = _snr_bands(src, bkg, 0.1, snr=30.0, min_width=0.3,
                       energy_range=(0.5, 7.0), max_bands=10)
    assert bands[0][0] == 0.5 and bands[-1][1] == 7.0
    assert all(a[1] == b[0] for a, b in zip(bands[:-1], bands[1:]))
    widths = np.diff(np.array(bands), axis=1).ravel()
    assert np.all(widths >= 0.3 - 1e-9) and widths[-1] > widths[0]
    assert 2 < len(bands) <= 10
    few = _snr_bands(src, bkg, 0.1, snr=30.0, min_width=0.3,
                     energy_range=(0.5, 7.0), max_bands=3)
    assert len(few) <= 3
    faint = _snr_bands(src[:10], bkg, 0.1, snr=30.0, min_width=0.3,
                       energy_range=(0.5, 7.0), max_bands=10)
    assert faint == [(0.5, 7.0)]


def test_band_options(tmp_path):
    obs = Chandra(event_file(tmp_path / "evt.fits"))
    obs.define_bands(snr=50.0)
    assert obs.band_options["snr"] == 50.0
    with pytest.raises(TypeError, match="Unknown band options"):
        obs.define_bands(target=3)
    with pytest.raises(ValueError, match="automatic bands only"):
        obs.define_bands([(0.5, 2.0)], snr=10.0)


def test_store_keeps_and_reuses(tmp_path, fake_ciao):
    evt = event_file(tmp_path / "evt.fits")
    store = tmp_path / "store"
    a = chandra(evt, store_path=store)
    Data(C, a)
    assert len(fake_ciao) == 1 and fake_ciao[0] == store / "101"
    manifest = json.loads((store / "101" / "manifest.json").read_text())
    assert manifest["bands"] is None  # automatic
    np.testing.assert_allclose(a.bands, BANDS)
    # band k of the fake products holds k + 1 counts per pixel
    per_pixel = a.counts / a.pixels
    np.testing.assert_allclose(per_pixel[0], 1)
    np.testing.assert_allclose(per_pixel[1], 2)

    b = chandra(evt, store_path=store)
    Data(C, b)
    assert len(fake_ciao) == 1  # reused
    np.testing.assert_allclose(b.counts, a.counts)

    c = chandra(evt, store_path=store, bands=[(0.5, 2.0)])
    Data(C, c)
    assert len(fake_ciao) == 2  # other bands: remade
    assert json.loads(
        (store / "101" / "manifest.json").read_text()
    )["bands"] == [[0.5, 2.0]]


def test_store_remakes_for_another_event_file(tmp_path, fake_ciao):
    store = tmp_path / "store"
    evt = event_file(tmp_path / "evt.fits")
    Data(C, chandra(evt, store_path=store))
    evt.unlink()
    event_file(evt, obsid=101)  # same name, same ObsID...
    with fits.open(evt, mode="update") as hdul:
        hdul["EVENTS"].data["energy"][0] = 1500.0  # ...other events
    Data(C, chandra(evt, store_path=store))
    assert len(fake_ciao) == 2


def test_no_store(tmp_path, fake_ciao, monkeypatch):
    monkeypatch.chdir(tmp_path)
    obs = chandra(event_file(tmp_path / "evt.fits"), store=False)
    Data(C, obs)
    folder = fake_ciao[0]
    assert folder.is_dir() and not str(folder).startswith(str(tmp_path))
    assert not (tmp_path / "profiterol_products").exists()
    assert obs._response["rmf"].startswith(str(folder))  # kept for the fit
    del obs
    import gc

    gc.collect()
    assert not folder.exists()


def test_default_store_path_is_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    obs = Chandra(event_file(tmp_path / "evt.fits"))
    assert obs.store_path == tmp_path / "profiterol_products"
    assert isinstance(obs, xray.Xray)


def test_reload_without_event_file(tmp_path, fake_ciao):
    store = tmp_path / "store"
    evt = event_file(tmp_path / "evt.fits")
    first = chandra(evt, store_path=store)
    Data(C, first)
    files = json.loads((store / "101" / "products.json").read_text())
    assert files["images"][0] == "img0.fits"  # relative to its folder
    evt.unlink()  # no event file from here on

    obs = Chandra.reload(store, radial_edges=EDGES,
                         background=Flat(radius=20.0))
    assert obs.name == obs.obsid == "101"
    np.testing.assert_allclose(obs.bands, BANDS)
    Data(C, obs)
    assert len(fake_ciao) == 1  # no CIAO run
    np.testing.assert_allclose(obs.counts, first.counts)
    assert obs._response["rmf"] == str(store / "101" / "resp.rmf")
    with pytest.raises(RuntimeError, match="settings are fixed"):
        obs.define_annuli(EDGES)
    again = Chandra.reload(store, obsid=101)
    with pytest.raises(RuntimeError, match="reloaded from stored"):
        again.define_bands([(0.5, 2.0)])
    with pytest.raises(TypeError, match="no bands"):
        Chandra.reload(store, bands=BANDS)


def test_reload_from_a_moved_store(tmp_path, fake_ciao):
    import shutil

    store = tmp_path / "store"
    Data(C, chandra(event_file(tmp_path / "evt.fits"), store_path=store))
    moved = tmp_path / "elsewhere" / "copy"
    shutil.copytree(store, moved)
    shutil.rmtree(store)
    obs = Chandra.reload(moved, radial_edges=EDGES,
                         background=Flat(radius=20.0))
    Data(C, obs)
    assert obs._response["arf"] == str(moved / "101" / "resp.arf")


def test_reload_errors(tmp_path, fake_ciao):
    store = tmp_path / "store"
    with pytest.raises(ValueError, match="0 stored observation"):
        Chandra.reload(store)
    Data(C, chandra(event_file(tmp_path / "a.fits", obsid=101),
                    store_path=store))
    Data(C, chandra(event_file(tmp_path / "b.fits", obsid=202),
                    store_path=store))
    with pytest.raises(ValueError, match="2 stored observation.*101, 202"):
        Chandra.reload(store)
    with pytest.raises(FileNotFoundError, match="ObsID 303"):
        Chandra.reload(store, obsid=303)
    (store / "202" / "img1.fits").unlink()
    obs = Chandra.reload(store, obsid=202, radial_edges=EDGES)
    with pytest.raises(FileNotFoundError, match="stored product is missing"):
        Data(C, obs)


def test_psf_settings_and_places(tmp_path):
    assert _psf_rings(True) == 2 and _psf_rings(0) == 0
    assert _psf_rings(False) is None and _psf_rings(3) == 3
    with pytest.raises(ValueError):
        _psf_rings(-1)
    obs = chandra(event_file(tmp_path / "evt.fits"))
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [316.52, -58.74]
    w.wcs.crpix = [4096.5, 4096.5]
    w.wcs.cdelt = [-0.492 / 3600, 0.492 / 3600]
    places = obs._psf_places(w, 4096.5, 4096.5, 500.0)
    assert len(places) == 1 + 6 + 12
    sep = places.separation(places[0]).arcsec / 0.492
    np.testing.assert_allclose(np.unique(np.round(sep, 3)),
                               [0.0, 200.0, 400.0], atol=1e-3)
    obs.psf = 0
    assert len(obs._psf_places(w, 4096.5, 4096.5, 500.0)) == 1


def test_effective_energy():
    rng = np.random.default_rng(3)
    src = np.concatenate([np.full(1000, 1.0), rng.uniform(0.5, 2.0, 1000)])
    bkg = rng.uniform(0.5, 2.0, 4000)  # scaled by 0.25: the second half
    assert _effective_energy(src, bkg, 0.25, 0.5, 2.0) == pytest.approx(
        1.0, abs=0.03)
    # too few counts above the background: the middle of the band
    assert _effective_energy(src[1000:], bkg, 0.25, 0.5, 2.0) == 1.25


def test_template_background_prior_from_the_scaling(tmp_path, fake_ciao):
    from profiterol.data.xray.chandra import BLANKSKY_SYSTEMATIC

    evt = event_file(tmp_path / "evt.fits")
    store = tmp_path / "store"
    folder = store / "101"
    folder.mkdir(parents=True)
    for name, n in (("events.fits", 400), ("blanksky.fits", 1600)):
        energy = np.concatenate([np.full(n, 10000.0), np.full(50, 1000.0)])
        cols = [fits.Column(name="energy", format="E", array=energy)]
        fits.HDUList([fits.PrimaryHDU(),
                      fits.BinTableHDU.from_columns(cols, name="EVENTS")]
                     ).writeto(folder / name)
    # the raw template images have their own test (test_xray)
    obs = chandra(evt, store_path=store,
                  background=Template(noise="raw"))
    Data(C, obs)
    sigma = np.sqrt(1 / 400 + 1 / 1600 + BLANKSKY_SYSTEMATIC**2)
    scale = obs.background.scale
    assert float(scale.loc) == 1.0
    assert float(scale.scale) == pytest.approx(sigma)
    assert scale.shape() == ()  # one scale for every band
    assert obs.background.sky.shape() == (2,)
