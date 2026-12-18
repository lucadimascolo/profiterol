import warnings

import jax
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from regions import CircleSkyRegion
from scipy.special import gamma

import profiterol as pf
from profiterol import priors
from profiterol.data import Data, Sector
from profiterol.external import ComptonY
from profiterol.external.sz import Y_PER_PE
from profiterol.profiles import Beta, Constant

C = SkyCoord(316.52, -58.74, unit="deg")
N, PIX = 201, 2.0
EDGES = np.linspace(10.0, 190.0, 13)
Z, NE0, RC, BETA, KT = 0.5, 1e-2, 200.0, 1.1, 6.0


def wcs():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [C.ra.deg, C.dec.deg]
    w.wcs.crpix = [(N + 1) / 2, (N + 1) / 2]
    w.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    return w


def model(ne0=NE0, **kw):
    return pf.models.Cluster(
        z=Z, density=Beta(norm=ne0, rc=RC, beta=BETA),
        temperature=Constant(norm=KT), **kw,
    )


def kpc_per_arcsec():
    cosmo = model().cosmology
    return (cosmo.angular_diameter_distance(Z).to_value(u.kpc)
            * u.arcsec.to(u.rad))


def y_of_radius(R):
    """Projected beta-model pressure, R in arcsec."""
    kpc = kpc_per_arcsec()
    rc_cm = RC * (1.0 * u.kpc).to_value(u.cm)
    a = 1.5 * BETA
    y0 = (Y_PER_PE * NE0 * KT * np.sqrt(np.pi) * rc_cm
          * gamma(a - 0.5) / gamma(a))
    return y0 * (1.0 + (R * kpc / RC) ** 2) ** (0.5 - a)


def y_annuli(edges):
    """Exact average of y_of_radius in the annuli."""
    kpc = kpc_per_arcsec()
    x2 = (np.asarray(edges) * kpc / RC) ** 2
    b1 = 1.5 - 1.5 * BETA
    prim = (1.0 + x2) ** b1 / b1 * (RC / kpc) ** 2  # int 2R y/y0 dR
    y0 = y_of_radius(0.0)
    return y0 * np.diff(prim) / np.diff(np.asarray(edges) ** 2)


def maps(nsamp=300, noise=1e-6, seed=1, truth=None):
    yy, xx = np.indices((N, N))
    R = np.hypot(xx - (N - 1) / 2, yy - (N - 1) / 2) * PIX
    truth = y_of_radius(R) if truth is None else truth
    rng = np.random.default_rng(seed)
    return truth[None] + noise * rng.standard_normal((nsamp, N, N))


def sz(m=None, **kw):
    if "quantiles" not in kw:
        kw["samples"] = maps() if m is None else m
    kw.setdefault("radial_edges", EDGES)
    return ComptonY(wcs=wcs(), **kw)


def added(ext, masks=()):
    Data(C, ext, masks=masks)
    return ext


def test_forward_matches_the_analytic_projection():
    obs = added(sz(extend=50.0))
    fit = pf.Fitter(model(), obs.data)
    got = np.asarray(fit.forward[obs.id].compton_y(fit.extract([])))
    want = y_annuli(EDGES)
    np.testing.assert_allclose(got, want, rtol=3e-3)


def test_reduction_mean_and_covariance():
    m = maps(nsamp=400, noise=1e-5)
    obs = added(sz(m))
    assert obs.y.shape == (EDGES.size - 1,)
    assert obs.covariance.shape == (obs.y.size,) * 2
    np.testing.assert_allclose(obs.y, y_annuli(EDGES), rtol=2e-2)
    # white noise: the error of an annulus average is noise / sqrt(npix)
    yy, xx = np.indices((N, N))
    R = np.hypot(xx - (N - 1) / 2, yy - (N - 1) / 2) * PIX
    npix = np.histogram(R, EDGES)[0]
    np.testing.assert_allclose(obs.errors, 1e-5 / np.sqrt(npix), rtol=0.15)


def test_masks_nans_and_shared_masks():
    m = maps()
    m[:, :, : N // 2] = np.nan  # one half of every map is missing
    obs = added(sz(m))
    full = np.pi * np.diff(EDGES**2)
    np.testing.assert_allclose(obs.unmasked / full, 0.5, atol=0.04)
    # a shared quarter (north-east) on top of the NaN half (east)
    quarter = Sector(C, (0, 180), (0 * u.arcsec, 400 * u.arcsec))
    obs = added(sz(m), masks=[quarter])
    np.testing.assert_allclose(obs.unmasked / full, 0.25, atol=0.04)
    # the model y does not depend on the masks (no beam)
    fit = pf.Fitter(model(), obs.data)
    got = np.asarray(fit.forward[obs.id].compton_y(fit.extract([])))
    np.testing.assert_allclose(got, y_annuli(EDGES), rtol=1e-2)


def test_own_mask_and_annulus_out():
    hole = CircleSkyRegion(C, 26 * u.arcsec)  # covers the first annulus
    obs = added(sz(masks=[hole]))
    assert not obs.valid[0] and obs.valid[1:].all()
    assert obs.y.size == EDGES.size - 2


def test_beam_conserves_a_uniform_sky():
    obs = added(sz(beam=20.0))
    # the model grid: a central disc, the annuli and rings beyond
    assert obs.model_edges[0] == 0 and obs.model_edges[-1] > EDGES[-1]
    rows = obs.response.sum(axis=1)
    # a uniform sky stays uniform, but at the edges of the map
    np.testing.assert_allclose(rows[:-1], 1.0, atol=1e-3)
    assert obs.response[0, 0] > 0  # the disc inside the inner edge


def test_beam_smooths_the_model():
    fwhm = 30.0
    yy, xx = np.indices((N, N))
    R = np.hypot(xx - (N - 1) / 2, yy - (N - 1) / 2) * PIX
    from scipy.ndimage import gaussian_filter

    sig = fwhm / np.sqrt(8 * np.log(2)) / PIX
    smooth = gaussian_filter(y_of_radius(R), sig, mode="constant")
    obs = added(sz(maps(truth=smooth, noise=1e-8), beam=fwhm, extend=50.0))
    fit = pf.Fitter(model(), obs.data)
    got = np.asarray(fit.forward[obs.id].compton_y(fit.extract([])))
    # against the smoothed pixel map: 0.3% in the inner annulus
    np.testing.assert_allclose(got, obs.y, rtol=5e-3)
    nobeam = added(sz())
    np.testing.assert_allclose(nobeam.response, np.eye(nobeam.y.size),
                               atol=1e-12)


def test_beam_image_must_match_pixels():
    from astropy.io import fits

    h = wcs().to_header()
    h["CDELT1"], h["CDELT2"] = -1.0 / 3600, 1.0 / 3600
    beam = fits.PrimaryHDU(np.ones((5, 5)), h)
    with pytest.raises(ValueError, match="Beam pixels"):
        added(sz(beam=beam))


def test_quantile_maps():
    truth = maps(nsamp=1, noise=0.0)[0]
    q = np.array([truth - 2e-6, truth, truth + 2e-6])
    obs = added(sz(quantiles=q))
    np.testing.assert_allclose(obs.errors, 2e-6, rtol=1e-6)
    assert np.count_nonzero(obs.covariance - np.diag(np.diag(
        obs.covariance))) == 0
    with pytest.raises(ValueError, match="84th"):
        added(sz(quantiles=q[::-1]))
    with pytest.raises(ValueError, match="three maps"):
        sz(quantiles=q[:2])
    with pytest.raises(ValueError, match="either"):
        ComptonY(samples=maps(nsamp=3), quantiles=q, radial_edges=EDGES,
                 wcs=wcs())
    with pytest.raises(ValueError, match="either"):
        ComptonY(radial_edges=EDGES, wcs=wcs())


def test_too_few_samples():
    with pytest.raises(ValueError, match="more samples than annuli"):
        added(sz(maps(nsamp=8)))
    with pytest.warns(UserWarning, match="noisy"):
        added(sz(maps(nsamp=40)))


def test_array_needs_wcs():
    with pytest.raises(ValueError, match="wcs"):
        ComptonY(samples=maps(nsamp=3), radial_edges=EDGES)


def test_recovery_and_check():
    obs = added(sz(maps(nsamp=300, noise=2e-6),
                   calibration=1.0))
    m = model(ne0=priors.loguniform(1e-3, 1e-1))
    fit = pf.Fitter(m, obs.data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit.run("optimize", nstarts=3)
    ne0 = fit.results["density_norm"]
    assert abs(ne0 / NE0 - 1) < 0.02
    rows = fit.check(show=False)
    assert rows[0]["band"] is None and rows[0]["annuli"] == obs.y.size
    assert np.isfinite(rows[0]["deviance"])
    pred = fit.predict()
    assert pred[obs.id]["y"].shape == obs.y.shape


def test_calibration_is_a_parameter():
    obs = added(sz(calibration=priors.gaussian(1.0, 0.05)))
    fit = pf.Fitter(model(), obs.data)
    assert fit.free == [f"{obs.id}_calibration"]
    p1 = fit.extract([1.0])
    p2 = fit.extract([1.1])
    y1 = np.asarray(fit.forward[obs.id].compton_y(p1))
    y2 = np.asarray(fit.forward[obs.id].compton_y(p2))
    np.testing.assert_allclose(y2 / y1, 1.1)


def test_clumping_does_not_enter():
    obs = added(sz())
    f1 = pf.Fitter(model(), obs.data)
    f2 = pf.Fitter(model(clumping=3.0), obs.data)
    y1 = f1.forward[obs.id].compton_y(f1.extract([]))
    y2 = f2.forward[obs.id].compton_y(f2.extract([]))
    np.testing.assert_allclose(np.asarray(y1), np.asarray(y2))


def test_joint_with_xray():
    from test_xray import xray

    from profiterol.data.xray import Flat

    x = xray(background=Flat(radius=100.0, level=-8.0))
    y = sz()
    data = Data(C, x)
    data.add_external(y)
    fit = pf.Fitter(model(), data)
    key = jax.random.PRNGKey(0)
    values = [float(np.mean(fit.priors[k].sample(key, (100,))))
              for k in fit.free]
    ll = fit.log_likelihood(fit.extract(values))
    assert np.isfinite(float(ll))
    assert set(fit.forward) == {x.id, y.id}


def test_external_ids_and_refusals():
    from test_xray import xray

    from profiterol.data.xray import Flat

    x, y = xray(background=Flat(radius=100.0, level=-8.0)), sz()
    with pytest.raises(TypeError, match="add_external"):
        Data(C).add_observation(y)
    with pytest.raises(TypeError, match="add_observation"):
        Data(C).add_external(x)
    data = Data(C, y, x)  # sorted by type
    assert (x.id, y.id) == ("OBS00", "EXT00")
    assert data.members == (x, y) and len(data) == 2
    assert "EXT00_calibration" in data.priors
    assert "1 external result" in repr(data)
    with pytest.raises(RuntimeError, match="before"):
        data.add_mask(Sector(C, (0, 90), (0 * u.arcsec, 10 * u.arcsec)))
    with pytest.raises(ValueError, match="already"):
        data.add_external(y)
    only = Data(C, sz())
    fit = pf.Fitter(model(), only)
    assert fit.observations == only.externals
