from pathlib import Path

import jax
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.special import gamma

import profiterol as pf
from profiterol.data import Data, Sector, Xray
from profiterol.data.xray import Flat, Physical, Template
from profiterol.emission import EmissionTable
from profiterol.profiles import Beta, Constant

ROOT = Path(__file__).resolve().parents[2]
SUPPORT = ROOT / "legacy" / "v0.1.1" / "support"
REGIONS = ROOT / "data" / "SPT2106" / "regions"
C = SkyCoord(316.52, -58.74, unit="deg")
N, PIX, EXPO = 241, 2.0, 1.0e4
EDGES = np.concatenate([[0.0], np.geomspace(4.0, 200.0, 20)])


def hdu(data, band=None):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [C.ra.deg, C.dec.deg]
    w.wcs.crpix = [(N + 1) / 2, (N + 1) / 2]
    w.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    h = w.to_header()
    if band is not None:  # CIAO energy filter, in eV
        h["DSTYP1"] = "energy"
        h["DSVAL1"] = f"{band[0] * 1e3:g}:{band[1] * 1e3:g}"
    return fits.PrimaryHDU(np.asarray(data, dtype=float), h)


def flat_table(rate=1.0, bands=((0.5, 2.0),)):
    temps = np.geomspace(0.5, 50, 20)
    rates = np.full((len(bands), 2, temps.size), rate)
    rates *= np.arange(1, len(bands) + 1)[:, None, None]
    return EmissionTable(rates, temps, bands)


def xray(counts=None, expo=None, **kw):
    """An Xray observation, not yet added to the data."""
    counts = np.zeros((N, N)) if counts is None else counts
    expo = np.full((N, N), EXPO) if expo is None else expo
    radius = kw.pop("background_radius", 100.0)
    kw.setdefault("background", Flat(radius=radius))
    kw.setdefault("emission", flat_table())
    kw.setdefault("radial_edges", EDGES)
    kw.setdefault("store", False)
    return Xray(hdu(counts), hdu(expo), **kw)


def profile(counts=None, expo=None, **kw):
    """An Xray observation, added to the data (so reduced)."""
    obs = xray(counts, expo, **kw)
    Data(C, obs)
    return obs


def fit_for(obs, ne0=1e-2, rc=150.0, beta=0.7):
    model = pf.models.Cluster(
        z=0.5,
        density=Beta(norm=ne0, rc=rc, beta=beta),
        temperature=Constant(norm=5.0),
    )
    return pf.Fitter(model, obs.data)


def analytic_counts(obs, fit, ne0, rc, beta):
    """Projected beta-model emission (ne^2 ~ (1 + x^2)^(-3 beta))."""
    kpc = fit.forward[obs.id].kpc_per_arcsec
    model = fit.model
    da = model.cosmology.angular_diameter_distance(model.z).to_value(u.cm)
    norm = 1e-14 / (4 * np.pi * (da * (1 + model.z)) ** 2) / obs.ne_nh
    a = 3 * beta - 0.5
    rc_cm = rc * (1 * u.kpc).to_value(u.cm)
    los = np.sqrt(np.pi) * rc_cm * gamma(a) / gamma(3 * beta)
    x = EDGES * kpc / rc
    cyl = np.pi * rc_cm**2 * (1 + x**2) ** (1 - a) / (a - 1)
    flux = norm * ne0**2 * los * (cyl[:-1] - cyl[1:])
    return flux / obs.area * obs.exposure_area[0]


def test_extraction_no_mask():
    counts = np.zeros((N, N))
    counts[120, 120] = 7  # the centre pixel
    obs = profile(counts)
    assert obs.background.level is None  # too few counts for a prior
    assert obs.counts.shape == (1, EDGES.size - 1)
    assert obs.counts.sum() == 7 and obs.counts[0, 0] == 7
    big = (EDGES[1:] < N / 2 * PIX) & (obs.pixels[0] > 100)
    np.testing.assert_allclose(obs.unmasked[0, big], 1, rtol=0.06)
    np.testing.assert_allclose(
        obs.exposure_area, EXPO * obs.pixels * PIX**2
    )


def test_lazy_settings_then_fixed():
    obs = Xray(hdu(np.ones((N, N))), hdu(np.full((N, N), EXPO)),
               emission=flat_table(), store=False)
    assert "annuli not set" in repr(obs)
    with pytest.raises(ValueError, match="define the annuli"):
        Data(C, obs)
    assert obs.data is None and obs.id is None  # a failed add leaves it free
    obs.define_annuli(EDGES)
    obs.define_bands([(0.5, 2.0)])
    obs.add_mask(Sector(C, (90, 270), (0, 1000)))
    obs.background.level = -6.0
    data = Data(C, obs)
    assert obs.data is data and obs.id == "OBS00"
    np.testing.assert_allclose(obs.unmasked[0, 8:18], 0.5, atol=0.03)
    for change in (lambda: obs.define_annuli(EDGES),
                   lambda: obs.define_bands([(0.5, 2.0)]),
                   lambda: obs.add_mask(Sector(C, (0, 90), (0, 10)))):
        with pytest.raises(RuntimeError, match="settings are fixed"):
            change()
    with pytest.raises(ValueError, match="another Data"):
        Data(C, obs)


def test_source_counts_match_analytic_projection():
    obs = profile(np.ones((N, N)))
    fit = fit_for(obs)
    pars = fit.extract(np.array([-5.0]))
    model = np.asarray(fit.forward[obs.id].source_counts(pars))[0]
    exact = analytic_counts(obs, fit, 1e-2, 150.0, 0.7)
    good = obs.unmasked[0] > 0.9
    np.testing.assert_allclose(model[good][2:], exact[good][2:], rtol=5e-3)


def test_center_comes_from_the_data():
    """Binning around another centre moves the counts."""
    counts = np.zeros((N, N))
    counts[120, 120] = 5
    shifted = SkyCoord(C.ra + 20 * u.arcsec / np.cos(C.dec), C.dec)
    a, b = xray(counts), xray(counts)
    Data(C, a)
    Data(shifted, b)
    assert a.counts[0, 0] == 5 and b.counts[0, 0] == 0
    assert b.counts.sum() == 5


def test_delta_psf_is_no_psf():
    a = profile(np.ones((N, N)))
    b = profile(np.ones((N, N)), psfs=np.ones((1, 1)))
    np.testing.assert_allclose(b.response, a.response)
    assert np.allclose(a.response[0], np.diag(np.diag(a.response[0])))


def test_psf_conserves_flux_inside():
    y, x = np.indices((31, 31)) - 15
    kernel = np.exp(-(x**2 + y**2) / (2 * 2.0**2))
    obs = profile(np.ones((N, N)), psfs=kernel)
    # light from an inner ring stays inside the outer edge
    cols = obs.response[0].sum(axis=0)
    ea = obs.exposure_area[0]
    np.testing.assert_allclose(cols[3:12], ea[3:12], rtol=1e-6)
    assert np.all(np.diag(obs.response[0])[:3] < ea[:3])


def test_sector_mask_halves_the_counts():
    half = Sector(C, (90, 270), (0, 1000))  # the eastern half
    full = profile(np.ones((N, N)))
    east = profile(np.ones((N, N)), masks=[half])
    sel = slice(8, 18)
    np.testing.assert_allclose(east.unmasked[0, sel], 0.5, atol=0.03)
    f1, f2 = fit_for(full), fit_for(east)
    p = np.array([-5.0])
    s1 = np.asarray(f1.forward["OBS00"].source_counts(f1.extract(p)))[0]
    s2 = np.asarray(f2.forward["OBS00"].source_counts(f2.extract(p)))[0]
    np.testing.assert_allclose(s2[sel] / s1[sel], 0.5, atol=0.03)


def test_default_background_prior():
    rng = np.random.default_rng(1)
    level = 1e-6  # counts/s/arcsec^2
    counts = rng.poisson(level * EXPO * PIX**2, (N, N))
    obs = xray(counts)
    assert obs.background.level == "auto"  # set from the data when added
    Data(C, obs)
    level_ = obs.background.level
    assert level_.shape() == (1,)
    low, high = float(level_.low[0]), float(level_.high[0])
    assert low < np.log10(level) < high


def test_likelihood_prefers_truth():
    rng = np.random.default_rng(2)
    truth = dict(ne0=5e-2, rc=150.0, beta=0.7)
    probe = profile(np.ones((N, N)), background_radius=0.0)
    f = fit_for(probe, **truth)
    src = np.asarray(
        f.forward["OBS00"].source_counts(f.extract(np.array([-6.0])))
    )
    # simulate annulus counts directly: the image itself is not needed
    obs = profile(np.ones((N, N)), background_radius=0.0)
    obs.counts = rng.poisson(src + 1e-6 * obs.exposure_area).astype(float)
    obs.background.level = -6.0
    model = pf.models.Cluster(
        z=0.5,
        density=Beta(norm=pf.priors.loguniform(1e-4, 1e-1), rc=150.0,
                     beta=0.7),
        temperature=Constant(norm=5.0),
    )
    fit = pf.Fitter(model, obs.data)
    ll = jax.jit(lambda v: fit.log_likelihood(fit.extract(v)))
    grid = np.geomspace(2.5e-2, 1e-1, 61)
    values = np.array([float(ll(np.array([g]))) for g in grid])
    assert abs(grid[values.argmax()] / 5e-2 - 1) < 0.05
    g = jax.grad(lambda v: fit.log_posterior(v))(np.array([5e-2]))
    assert np.all(np.isfinite(g))


def test_template_background():
    bkg = np.full((N, N), 0.01)
    obs = profile(np.ones((N, N)), backgrounds=hdu(bkg),
                  background="template")
    fit = fit_for(obs)
    assert fit.free == ["OBS00_background_scale", "OBS00_background_sky"]
    assert fit.shapes["OBS00_background_scale"] == (1,)
    # the residual sky: +/- half the outer surface brightness (1/EXPO/PIX^2)
    assert float(obs.background.sky.high[0]) == pytest.approx(
        0.5 / EXPO / PIX**2)
    pars = fit.extract(np.array([1.5, -1e-6]))
    np.testing.assert_allclose(
        fit.forward["OBS00"].background_counts(pars),
        1.5 * obs.bkgcounts - 1e-6 * obs.exposure_area,
    )
    assert "OBS00_background_factor" not in fit.priors
    # the template alone, one scale for every band
    obs = xray(np.ones((N, N)), backgrounds=hdu(bkg),
               background=Template(sky=0.0,
                                   scale=pf.priors.gaussian(1.0, 0.05)))
    Data(C, obs)
    fit = fit_for(obs)
    assert fit.free == ["OBS00_background_scale"]
    pars = fit.extract(np.array([1.1]))
    np.testing.assert_allclose(
        fit.forward["OBS00"].background_counts(pars), 1.1 * obs.bkgcounts
    )
    # a sky below the template has no probability
    pars = fit.extract(np.array([1.0]))
    pars["OBS00_background_sky"] = -1.0
    assert fit.forward["OBS00"].log_likelihood(pars) == -np.inf


def test_data_registration_and_ties():
    a, b = xray(np.ones((N, N))), xray(np.ones((N, N)))
    b.background.level = pf.priors.boundto(a.background, "level")
    data = Data(C, a, b)
    assert [o.id for o in data] == ["OBS00", "OBS01"]
    fit = fit_for(a)
    assert fit.free == ["OBS00_background_level"]
    pars = fit.extract(np.array([-6.5]))
    assert pars["OBS01_background_level"] == pytest.approx(-6.5)
    # a background model belongs to one observation
    with pytest.raises(ValueError, match="already belongs"):
        xray(background=a.background)
    with pytest.raises(ValueError, match="already in the data"):
        data.add_observation(a)
    with pytest.raises(RuntimeError, match="Data first"):
        xray().prepare(fit.model)
    assert "OBS01: Xray" in repr(data)


def test_tie_between_model_and_data():
    """A nuisance parameter may follow a model parameter, and back."""
    obs = profile(np.ones((N, N)))
    model = pf.models.Cluster(
        z=0.5, density=Beta(norm=1e-2, rc=150.0, beta=0.7),
        temperature=Constant(norm=pf.priors.uniform(1, 10)),
    )
    obs.background.level = pf.priors.function(
        lambda t: -t, (model.temperature, "norm")
    )
    fit = pf.Fitter(model, obs.data)
    assert fit.extract(np.array([7.0]))["OBS00_background_level"] == -7.0


def test_bad_inputs():
    with pytest.raises(ValueError, match="background must be"):
        xray(background="nope")
    with pytest.raises(ValueError, match="background maps"):
        xray(background="template")
    with pytest.raises(ValueError, match="noise must be"):
        Template(noise="smooth")
    with pytest.raises(ValueError, match="band"):
        profile(np.ones((N, N)), bands=[(2.0, 7.0)])
    with pytest.raises(ValueError, match="define the bands"):
        profile(np.ones((N, N)),
                emission=flat_table(bands=((0.5, 2), (2, 7))))
    with pytest.raises(ValueError, match="increasing"):
        xray(radial_edges=[0, 10, 5])
    with pytest.raises(ValueError, match="shape"):
        Data(C, Xray(hdu(np.ones((N, N))), hdu(np.ones((N, 3))),
                     radial_edges=EDGES, emission=flat_table()))
    with pytest.raises(ValueError, match="rmf"):
        Data(C, Xray(hdu(np.ones((N, N))), hdu(np.ones((N, N))),
                     radial_edges=EDGES, bands=[(0.5, 2.0)]))
    with pytest.raises(ValueError, match="exposures"):
        Xray([hdu(np.ones((N, N)))] * 2, [hdu(np.ones((N, N)))] * 3)
    with pytest.raises(ValueError, match=r"2 band\(s\) for 1 image"):
        xray(bands=[(0.5, 1.0), (1.0, 2.0)])
    unset = profile(np.ones((N, N)), background_radius=1000.0)
    assert unset.background.level is None
    with pytest.raises(ValueError, match="Unset parameters: OBS00_back"):
        fit_for(unset)


def test_bands_from_the_headers():
    band = (0.75, 1.0)
    obs = Xray(hdu(np.ones((N, N)), band), hdu(np.full((N, N), EXPO)),
               radial_edges=EDGES, emission=flat_table(bands=(band,)),
               background=Flat(radius=100.0), store=False)
    Data(C, obs)
    np.testing.assert_allclose(obs.bands, [band])
    other = Xray(hdu(np.ones((N, N)), band), hdu(np.full((N, N), EXPO)),
                 radial_edges=EDGES, bands=[(0.5, 1.0)],
                 emission=flat_table(bands=((0.5, 1.0),)), store=False)
    with pytest.raises(ValueError, match="differs from the image header"):
        Data(C, other)


def test_bands_share_the_annuli():
    """Two bands: one table lookup each, a background value each."""
    bands = ((0.5, 2.0), (2.0, 7.0))
    img = hdu(np.ones((N, N)))
    obs = Xray([img, img], hdu(np.full((N, N), EXPO)), bands=bands,
               radial_edges=EDGES, emission=flat_table(bands=bands),
               background=Flat(radius=100.0), store=False)
    Data(C, obs)
    assert obs.counts.shape == obs.exposure_area.shape == (2, EDGES.size - 1)
    assert obs.background.level.shape() == (2,)
    fit = fit_for(obs)
    pars = fit.extract(np.array([-5.0, -7.0]))
    fwd = fit.forward["OBS00"]
    src = np.asarray(fwd.source_counts(pars))
    np.testing.assert_allclose(src[1], 2 * src[0])  # band 2 emits twice
    bkg = np.asarray(fwd.background_counts(pars))
    np.testing.assert_allclose(bkg[1] / bkg[0], 1e-2)
    # a table holding more bands, in another order
    wide = flat_table(bands=((2.0, 7.0), (0.3, 0.5), (0.5, 2.0)))
    other = Xray([img, img], hdu(np.full((N, N), EXPO)), bands=bands,
                 radial_edges=EDGES, emission=wide,
                 background=Flat(radius=100.0), store=False)
    Data(C, other)
    f2 = fit_for(other)
    src2 = np.asarray(
        f2.forward["OBS00"].source_counts(f2.extract(np.array([-5, -7.])))
    )
    np.testing.assert_allclose(src2[0], 3 * src2[1])  # 0.5-2 is row 3
    assert "2 band(s)" in repr(obs)


def test_table_redshift_must_match():
    table = flat_table()
    table.meta["z"] = 0.3
    with pytest.raises(ValueError, match="z = 0.3"):
        fit_for(profile(np.ones((N, N)), emission=table))


@pytest.mark.skipif(
    not (SUPPORT.is_dir() and REGIONS.is_dir()),
    reason="needs the legacy SPT2106 images and the region files",
)
def test_spt2106_counts_match_legacy():
    """Counts per annulus equal pyproffit's (legacy build.pickle)."""
    edges = np.concatenate([np.arange(0, 52), [
        52.07, 53.16, 54.27, 55.41, 56.57, 57.76, 58.97, 60.2]])
    root = SUPPORT / "SPT2106_12180_clean_crop_0.75-1.00"
    obs = Xray(
        f"{root}_thresh.img", f"{root}_thresh.expmap",
        radial_edges=edges, emission=flat_table(bands=((0.75, 1.0),)),
        backgrounds=f"{root}_thresh.bkg",
        masks=[REGIONS / "SPT2106_sources_fk5.reg",
               REGIONS / "SPT2106_cluster_excl_south_east_rmin-0asec_fk5.reg"],
        background=Flat(radius=30.0), store=False,
    )
    Data((316.51925, -58.74116388888889), obs)
    np.testing.assert_allclose(obs.bands, [(0.75, 1.0)])  # from the header
    # legacy (pyproffit, same masks and centre), from build.pickle
    counts = obs.counts[0]
    assert counts[:12].tolist() == [1, 2, 1, 1, 1, 0, 4, 0, 0, 2, 0, 1]
    assert counts.sum() == 35
    np.testing.assert_allclose(obs.unmasked[0, 3], 0.81, atol=0.01)


def test_reduction_is_stored_and_reused(tmp_path, monkeypatch):
    runs = []
    reduce = Xray._reduce

    def counting(self, files):
        runs.append(1)
        return reduce(self, files)

    monkeypatch.setattr(Xray, "_reduce", counting)
    y, x = np.indices((15, 15)) - 7
    kernel = np.exp(-(x**2 + y**2) / 8.0)
    rng = np.random.default_rng(3)
    counts = rng.poisson(1.0, (N, N)).astype(float)

    def make(**kw):
        obs = xray(counts, psfs=kernel, store=True,
                   store_path=tmp_path / "store", **kw)
        Data(C, obs)
        return obs

    a = make()
    b = make()
    assert len(runs) == 1  # the second read the stored reduction
    for key in ("counts", "exposure_area", "pixels", "unmasked", "response"):
        np.testing.assert_array_equal(getattr(b, key), getattr(a, key))
    assert b.pixel == a.pixel and b.bkgcounts is None
    np.testing.assert_allclose(b.background.level.low,
                               a.background.level.low)
    assert len(list((tmp_path / "store" / "reduced").glob("*.npz"))) == 1

    make(masks=[Sector(C, (0, 90), (0, 50))])  # other masks
    make(radial_edges=EDGES[:-2])  # other annuli
    make(minexp=0.5)
    obs = xray(counts, psfs=kernel, store=True,
               store_path=tmp_path / "store")
    Data(SkyCoord(C.ra, C.dec + 2 * u.arcsec), obs)  # another centre
    assert len(runs) == 5
    other = counts.copy()
    other[0, 0] += 1  # other input contents
    Data(C, xray(other, psfs=kernel, store=True,
                 store_path=tmp_path / "store"))
    assert len(runs) == 6


def _psf_hdu(kernel, ra, dec):
    h = fits.PrimaryHDU(np.asarray(kernel, float))
    h.header["PSF_RA"], h.header["PSF_DEC"] = ra, dec
    return h


def test_psf_zones_with_one_kernel_are_one_psf():
    y, x = np.indices((31, 31)) - 15
    kernel = np.exp(-(x**2 + y**2) / (2 * 2.0**2))
    one = profile(np.ones((N, N)), psfs=kernel)
    places = [(C.ra.deg, C.dec.deg), (C.ra.deg + 0.02, C.dec.deg),
              (C.ra.deg, C.dec.deg - 0.03)]
    zones = profile(np.ones((N, N)),
                    psfs=[[_psf_hdu(kernel, *p) for p in places]])
    np.testing.assert_allclose(zones.response, one.response, rtol=1e-8,
                               atol=1e-6 * one.response.max())


def test_psf_zones_take_the_nearest_kernel():
    from profiterol.data.xray.base import _psf_matrix

    rng = np.random.default_rng(2)
    n = 41
    yy, xx = np.indices((n, n))
    index = np.minimum((np.hypot(xx - 20, yy - 20) / 4).astype(int), 5)
    index[np.hypot(xx - 20, yy - 20) >= 24] = -1
    weight = rng.uniform(0.5, 1.5, (n, n))
    kernels = [rng.uniform(0, 1, (7, 7)), rng.uniform(0, 1, (9, 9))]
    kernels = [k / k.sum() for k in kernels]
    zone = (xx > 25).astype(int)
    got = _psf_matrix(index, weight, kernels, 6, zone)
    # brute force: full-image convolutions, each pixel its zone's
    from scipy.signal import fftconvolve

    expect = np.zeros((6, 6))
    for j in range(6):
        ring = (index == j).astype(float)
        blurred = [fftconvolve(ring, k, mode="same") for k in kernels]
        b = np.where(zone == 1, blurred[1], blurred[0])
        sel = index >= 0
        expect[:, j] = np.bincount(index[sel], weights=(weight * b)[sel],
                                   minlength=6)
    np.testing.assert_allclose(got, expect, rtol=1e-9, atol=1e-12)


def test_psf_zones_need_their_places():
    kernel = np.ones((3, 3))
    with pytest.raises(ValueError, match="PSF_RA"):
        profile(np.ones((N, N)),
                psfs=[[fits.PrimaryHDU(kernel), fits.PrimaryHDU(kernel)]])


def test_nh_from_the_survey_when_added(monkeypatch, tmp_path):
    from profiterol.data.xray import base

    asked = []

    def column(coord, kind, cache):
        asked.append((round(coord.ra.deg, 3), kind))
        return 0.05

    monkeypatch.setattr(base, "hydrogen_column", column)
    for name in ("r.rmf", "r.arf"):
        (tmp_path / name).write_bytes(b"")
    rmf = dict(rmf=tmp_path / "r.rmf", arf=tmp_path / "r.arf", emission=None,
               bands=[(0.5, 2.0)])
    obs = profile(**rmf)
    assert obs.nh == 0.05 and obs.nh_request == "hi4pi"
    obs = profile(nh="total", **rmf)
    assert obs.nh == 0.05 and asked[-1] == (316.52, "total")
    obs = profile(nh=0.03, **rmf)
    assert obs.nh == 0.03 and len(asked) == 2
    with pytest.raises(ValueError, match="nh must be"):
        xray(nh="dust")


RESPONSES = ROOT / "data" / "SPT2106" / "analysis" / "12180"


@pytest.mark.skipif(
    not (RESPONSES / "SPT2106_12180_clean_crop.arf").is_file(),
    reason="needs the SPT2106 responses and a ciao env",
)
def test_effective_area_tilt(tmp_path):
    root = RESPONSES / "SPT2106_12180_clean_crop"
    bands = [(0.5, 1.2), (1.2, 2.5), (2.5, 7.0)]
    temps = np.geomspace(1.0, 20.0, 12)
    common = dict(rmf=f"{root}.rmf", arf=f"{root}.arf", nh=0.0431,
                  emission=None, bands=bands, store=True,
                  store_path=tmp_path,
                  emission_options=dict(temperatures=temps))
    obs = Xray([hdu(np.ones((N, N)))] * 3,
               [hdu(np.full((N, N), EXPO))] * 3,
               radial_edges=EDGES, background=Flat(radius=100.0), **common)
    Data(C, obs)
    obs.tilt = pf.priors.uniform(-0.3, 0.3)
    obs.calibration = pf.priors.gaussian(1.0, 0.05)
    fit = fit_for(obs)
    fwd = fit.forward["OBS00"]
    assert fwd.tilted is not None
    # the tilted ARF
    with fits.open(f"{root}.arf") as a, fits.open(
            obs._tilted_arf(0.1)) as b:
        e = 0.5 * (a[1].data["ENERG_LO"] + a[1].data["ENERG_HI"])
        np.testing.assert_allclose(b[1].data["SPECRESP"],
                                   a[1].data["SPECRESP"] * (e / 2.0) ** 0.1,
                                   rtol=1e-6)

    def counts(tilt, cal=1.0):
        pars = fit.extract(fit._as_vector({
            "OBS00_background_level": -6.0, "OBS00_calibration": cal,
            "OBS00_tilt": tilt}))
        return np.asarray(fwd.source_counts(pars))

    base = counts(0.0)
    np.testing.assert_allclose(counts(0.0, 1.1), 1.1 * base, rtol=1e-12)
    # a table built at tilt 0.05 against the interpolation
    other = obs._table(fit.model, 0.05)
    pars = fit.extract(fit._as_vector({
        "OBS00_background_level": -6.0, "OBS00_calibration": 1.0,
        "OBS00_tilt": 0.0}))
    th = fit.model.thermo(fwd._radii, pars)
    ref = np.asarray(other(th["Te"], th["Z"]))
    got = np.asarray(fwd.table(th["Te"], th["Z"]))
    lo, hi = (np.asarray(t(th["Te"], th["Z"])) for t in fwd.tilted)
    g = 0.5
    interp = np.exp(np.log(got) + 0.5 * g * (np.log(hi) - np.log(lo))
                    + 0.5 * g**2 * (np.log(hi) - 2 * np.log(got)
                                    + np.log(lo)))
    np.testing.assert_allclose(interp, ref, rtol=2e-4)
    # a positive tilt favours the hard band
    ratio = counts(0.1) / base
    assert ratio[2].mean() > ratio[1].mean() > ratio[0].mean()


def _physical(tmp_path, monkeypatch, rates):
    """Physical-mode observations with flat cluster and sky tables."""
    from profiterol.data import Sky

    monkeypatch.setattr(Xray, "_table", lambda self, model, tilt=0.0:
                        flat_table(bands=self.bands))
    built = []

    def sky_tables(self, sky, tilt=0.0):
        built.append(tilt)
        return {name: flat_table(rates[name], bands=self.bands)
                for name in sky.active}

    monkeypatch.setattr(Xray, "_sky_tables", sky_tables)
    for name in ("r.rmf", "r.arf"):
        (tmp_path / name).write_bytes(b"")
    kw = dict(rmf=tmp_path / "r.rmf", arf=tmp_path / "r.arf", emission=None,
              bands=[(0.5, 2.0)], nh=0.05, background="physical",
              backgrounds=hdu(np.full((N, N), 0.01)))
    return Sky, kw, built


def test_physical_background(tmp_path, monkeypatch):
    rates = dict(lhb=2.0, halo=3.0, cxb=5.0, hot=7.0)
    Sky, kw, built = _physical(tmp_path, monkeypatch, rates)
    a, b = xray(np.ones((N, N)), **kw), xray(np.ones((N, N)), **kw)
    assert "sky" not in a.background.parameters
    data = Data(C, a, b)
    # without the sky of the field
    with pytest.raises(ValueError, match="Sky of the field"):
        fit_for(a)
    data.sky = Sky(cxb=pf.priors.gaussian(4e-7, 1e-7))
    a.background.scale = b.background.scale = 1.0
    fit = fit_for(a)
    # one sky for both observations; the hot foreground is off
    assert fit.free == ["SKY_lhb", "SKY_halo", "SKY_cxb"]
    assert "SKY_hot" in fit.priors and data.sky.active == ["lhb", "halo",
                                                           "cxb"]
    assert built == [0.0, 0.0]  # no tilt: one set of tables each
    pars = fit.extract(np.array([1e-6, 2e-6, 4e-7]))
    sky = (2.0 * 1e-6 + 3.0 * 2e-6 + 5.0 * 4e-7) / 3600.0
    for obs in (a, b):
        fwd = fit.forward[obs.id]
        np.testing.assert_allclose(fwd.sky_brightness(pars), [sky])
        np.testing.assert_allclose(
            fwd.background_counts(pars),
            obs.bkgcounts + sky * obs.exposure_area, rtol=1e-12)
    # the calibration scales the sky too, the particles not
    pars["OBS01_calibration"] = 1.2
    np.testing.assert_allclose(fit.forward["OBS01"].sky_brightness(pars),
                               [1.2 * sky])
    assert "SKY:" in repr(data)


def test_physical_background_needs_maps_and_responses():
    with pytest.raises(ValueError, match="physical background needs"):
        xray(background="physical")
    with pytest.raises(ValueError, match="responses"):
        xray(background=Physical(), backgrounds=hdu(np.ones((N, N))))


def test_tilt_interpolation_survives_empty_bands():
    from profiterol.data.xray.base import _tilted

    zero = np.zeros(2)
    assert np.all(np.asarray(_tilted(zero, zero, zero, 0.05)) < 1e-200)
    rate = np.array([1.0, 2.0])
    np.testing.assert_allclose(_tilted(rate, rate, rate, 0.07), rate)


@pytest.mark.skipif(
    not (RESPONSES / "SPT2106_12180_clean_crop.arf").is_file(),
    reason="needs the SPT2106 responses and a ciao env",
)
def test_sky_tables_against_the_arf(tmp_path):
    from profiterol.data import Sky
    from profiterol.data.sky import INDICES

    root = RESPONSES / "SPT2106_12180_clean_crop"
    bands = [(0.5, 1.0), (2.0, 7.0)]
    obs = Xray([hdu(np.ones((N, N)))] * 2, [hdu(np.full((N, N), EXPO))] * 2,
               rmf=f"{root}.rmf", arf=f"{root}.arf", nh=0.0431, bands=bands,
               radial_edges=EDGES, background="physical",
               backgrounds=[hdu(np.ones((N, N)))] * 2, store=True,
               store_path=tmp_path)
    Data(C, obs)
    tables = obs._sky_tables(Sky(hot=1e-6))
    assert sorted(tables) == ["cxb", "halo", "hot", "lhb"]
    assert tables["cxb"].meta["spectrum"] == "powerlaw"
    np.testing.assert_allclose(tables["cxb"].temperatures, INDICES)
    # power law, 2-7 keV: the ARF integral (absorption < 1%, the RMF
    # moves a few % of the counts across the band edges)
    with fits.open(f"{root}.arf") as hdul:
        arf = hdul[1].data
        lo, hi = arf["ENERG_LO"], arf["ENERG_HI"]
        e = 0.5 * (lo + hi)
        sel = (lo >= 2.0) & (hi <= 7.0)
        area = arf["SPECRESP"][sel]
        expect = np.sum(e[sel] ** -1.46 * (hi - lo)[sel] * area)
    got = float(tables["cxb"](1.46, 0.0)[1])
    assert got == pytest.approx(expect, rel=0.08)
    # a steeper index: softer
    soft = np.asarray(tables["cxb"](2.0, 0.0)) / np.asarray(
        tables["cxb"](1.4, 0.0))
    assert soft[0] > soft[1]
    # the Local Hot Bubble is unabsorbed and soft, the halo absorbed
    assert tables["lhb"].meta["nh"] == 0.0
    assert tables["halo"].meta["nh"] == pytest.approx(0.0431)
    lhb = np.asarray(tables["lhb"](0.099, 1.0))
    assert lhb[0] > 100 * lhb[1]


# --- background templates with their own noise
def test_template_fit_and_shrinkage():
    from profiterol.data.xray import template

    rng = np.random.default_rng(3)
    area = np.concatenate([np.full(52, 3.0), np.geomspace(10, 3000, 60)])
    expo = area * 1e4 * np.linspace(1.0, 0.7, area.size)  # vignetted
    a, c, sigma = 0.05, 2e-6, 0.15
    rho = a * area + c * expo
    lam = rng.gamma(1 / sigma**2, rho * sigma**2)
    raw = rng.poisson(lam).astype(float)
    fa, fc, fs = template.fit_template(raw, area, expo)
    model = fa * area + fc * expo
    np.testing.assert_allclose(model.sum(), raw.sum(), rtol=0.02)
    assert 0.07 < fs < 0.3
    est, var, fit = template.shrink(raw, 0.2 * raw, area, expo)
    # in map units (scale 0.2); the posterior mean, by formula
    al = 1 / fit[2] ** 2
    np.testing.assert_allclose(est, 0.2 * (al + raw) / (al + model) * model,
                               rtol=1e-10)
    # closer to the truth than the raw counts in the small inner annuli
    assert (np.abs(est[:52] - 0.2 * lam[:52]).mean()
            < np.abs(0.2 * raw[:52] - 0.2 * lam[:52]).mean() / 3)
    # sigma -> 0: the model; sigma -> large: the raw counts
    est0, var0, _ = template.shrink(raw, 0.2 * raw, area, expo,
                                    (fa, fc, 1e-4))
    np.testing.assert_allclose(est0, 0.2 * model, rtol=1e-5)
    estinf, _, _ = template.shrink(raw, 0.2 * raw, area, expo,
                                   (fa, fc, 1e3))
    big = raw > 0
    np.testing.assert_allclose(estinf[big], 0.2 * raw[big], rtol=1e-3)
    assert np.all(var0 < var + 1e-12)


def test_gamma_poisson_likelihood():
    from scipy import stats

    from profiterol.data.xray.base import _gamma_poisson, _poisson

    k = np.array([0.0, 3.0, 12.0])
    mu = np.array([0.5, 4.0, 10.0])
    var = np.array([0.1, 2.0, 30.0])
    kappa = mu**2 / var
    expect = stats.nbinom.logpmf(k, kappa, kappa / (kappa + mu))
    np.testing.assert_allclose(_gamma_poisson(k, mu, var), expect,
                               rtol=1e-10)
    np.testing.assert_allclose(_gamma_poisson(k, mu, 0 * var),
                               _poisson(k, mu), rtol=1e-12)
    assert _gamma_poisson(np.array([1.0]), np.array([-1.0]),
                          np.array([1.0]))[0] == -np.inf


def test_template_noise_with_raw_counts():
    rng = np.random.default_rng(5)
    raw = rng.poisson(0.05, (N, N)).astype(float)
    maps = dict(backgrounds=hdu(0.2 * raw))
    obs = profile(np.ones((N, N)), background_counts=hdu(raw),
                  background="template", **maps)
    bkg = obs.background
    assert bkg.noise_used == "shrink" and "shrink" in repr(bkg)
    # the shrunk map keeps the total
    assert bkg.map[0].sum() == pytest.approx(obs.bkgcounts[0].sum(),
                                             rel=0.05)
    assert bkg.map_var is not None and len(bkg.map_fit) == 1
    fit = fit_for(obs)
    pars = fit.extract(np.array([1.0] + [0.0]))
    fwd = fit.forward["OBS00"]
    np.testing.assert_allclose(fwd.background_counts(pars), bkg.map,
                               rtol=1e-12)
    # the raw template, with its Poisson variance (w^2 R = 0.2 M)
    obs = profile(np.ones((N, N)), background_counts=hdu(raw),
                  background=Template(noise="raw"), **maps)
    np.testing.assert_allclose(obs.background.map, obs.bkgcounts)
    np.testing.assert_allclose(obs.background.map_var,
                               0.2 * obs.bkgcounts, rtol=1e-6)
    # no variance in the likelihood
    obs = profile(np.ones((N, N)), background_counts=hdu(raw),
                  background=Template(variance=False), **maps)
    assert obs.background.map_var is None
    # without the raw counts: raw only, no variance
    obs = profile(np.ones((N, N)), background="template", **maps)
    assert obs.background.noise_used == "raw"
    assert obs.background.map_var is None
    with pytest.raises(ValueError, match="needs the raw template"):
        profile(np.ones((N, N)), background=Template(noise="shrink"),
                **maps)


def test_raw_template_images(tmp_path):
    from profiterol.data.xray.chandra import _raw_template

    head = fits.Header()
    head["LTM1_1"], head["LTV1"] = 1.0, -100.0
    head["LTM2_2"], head["LTV2"] = 1.0, -200.0
    fits.PrimaryHDU(np.zeros((10, 20)), head).writeto(tmp_path / "i.img")
    # events at physical (x, y): image pixel (x - 100, y - 200), 1-based
    x = np.array([101.0, 101.2, 120.4, 105.0])
    y = np.array([201.0, 200.9, 209.6, 205.0])
    energy = np.array([600.0, 1500.0, 900.0, 3000.0])  # eV
    cols = [fits.Column(name=n, format="E", array=v)
            for n, v in (("x", x), ("y", y), ("energy", energy))]
    hdu_ = fits.BinTableHDU.from_columns(cols, name="EVENTS")
    fits.HDUList([fits.PrimaryHDU(), hdu_]).writeto(tmp_path / "e.fits")
    (path,) = _raw_template(tmp_path / "e.fits", [tmp_path / "i.img"],
                            [(0.5, 2.0)], tmp_path, "blanksky")
    img = fits.getdata(path)
    assert img.sum() == 3  # the 3 keV event is out of the band
    assert img[0, 0] == 2 and img[9, 19] == 1


def test_clumping_scales_the_emission():
    """C ne^2 is what the X-rays see: C = 4 is the same as twice ne."""
    obs = profile(np.ones((N, N)))
    clumped = pf.models.Cluster(
        z=0.5,
        density=Beta(norm=1e-2, rc=150.0, beta=0.7),
        temperature=Constant(norm=5.0),
        clumping=4.0,
    )
    fit = pf.Fitter(clumped, obs.data)
    pars = fit.extract(np.array([-5.0]))
    got = fit.forward[obs.id].source_counts(pars)
    twice = fit_for(obs, ne0=2e-2)
    want = twice.forward[obs.id].source_counts(twice.extract(
        np.array([-5.0])))
    np.testing.assert_allclose(got, want, rtol=1e-10)


def test_shared_masks():
    """Masks of the data apply to every observation, with their own."""
    half = Sector(C, (90, 270), (0, 1000))  # the eastern half
    quarter = Sector(C, (0, 90), (0, 1000))
    a, b = xray(np.ones((N, N))), xray(np.ones((N, N)), masks=[quarter])
    data = Data(C, a, b, masks=[half])
    assert "1 shared mask(s)" in repr(data)
    sel = slice(8, 18)
    np.testing.assert_allclose(a.unmasked[0, sel], 0.5, atol=0.03)
    np.testing.assert_allclose(b.unmasked[0, sel], 0.25, atol=0.03)
    with pytest.raises(RuntimeError, match="before the observations"):
        data.add_mask(quarter)


def test_shared_masks_do_not_pile_up_on_failure():
    obs = xray(np.ones((N, N)), radial_edges=None)
    with pytest.raises(ValueError, match="define the annuli"):
        Data(C, obs, masks=[Sector(C, (90, 270), (0, 1000))])
    assert obs._shapes == []


def test_fingerprint_reuses_known_checksums(tmp_path, monkeypatch):
    import os

    from profiterol.data.xray import base

    path = tmp_path / "image.fits"
    path.write_bytes(b"abc")
    known = {}
    first = base._fingerprint(path, known)
    assert known[str(path.resolve())][2] == first

    reads = []
    real_open = open
    monkeypatch.setattr(
        "builtins.open",
        lambda *a, **k: reads.append(a[0]) or real_open(*a, **k))
    assert base._fingerprint(path, known) == first
    assert reads == []  # same size and time: not read again

    path.write_bytes(b"abd")  # same size, new contents and time
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert base._fingerprint(path, known) != first
    assert len(reads) == 1
    assert base._fingerprint(path) == base._fingerprint(path, {})
