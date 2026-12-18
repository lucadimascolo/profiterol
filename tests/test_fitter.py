import numpy as np
import pytest
from test_xray import fit_for, profile

import profiterol as pf
from profiterol.profiles import Beta, Constant

TRUTH = dict(ne0=5e-2, rc=150.0, beta=0.7, background=-6.0)


@pytest.fixture(scope="module")
def simulated():
    """Annulus counts from a beta model plus a flat background."""
    rng = np.random.default_rng(3)
    probe = profile(np.ones((241, 241)), background_radius=0.0)
    f = fit_for(probe, ne0=TRUTH["ne0"], rc=TRUTH["rc"], beta=TRUTH["beta"])
    src = np.asarray(f.forward["OBS00"].source_counts(
        f.extract(np.array([TRUTH["background"]]))))
    obs = profile(np.ones((241, 241)), background_radius=0.0)
    bkg = 10 ** TRUTH["background"] * obs.exposure_area
    obs.counts = rng.poisson(src + bkg).astype(float)
    obs.background.level = pf.priors.uniform(-7.0, -5.0)
    return obs


def make_fit(obs):
    model = pf.models.Cluster(
        z=0.5,
        density=Beta(norm=pf.priors.loguniform(1e-3, 1.0),
                     rc=pf.priors.uniform(50.0, 400.0), beta=0.7),
        temperature=Constant(norm=5.0),
    )
    return pf.Fitter(model, obs.data)


def check(values, tol):
    ne0, rc, bkg = values
    assert abs(ne0 / TRUTH["ne0"] - 1) < tol
    assert abs(rc / TRUTH["rc"] - 1) < tol
    assert abs(bkg - TRUTH["background"]) < 0.1


def test_run_needs_a_known_method(simulated):
    fit = make_fit(simulated)
    with pytest.raises(ValueError, match="Unknown method"):
        fit.run("emcee")
    with pytest.raises(RuntimeError, match="Nothing fitted"):
        fit.profiles([100.0])
    assert fit.results is None


def test_optimize_recovers_truth(simulated, tmp_path):
    fit = make_fit(simulated)
    fit.run("optimize", nstarts=3, seed=1)
    check(fit.best_fit, 0.1)
    assert fit.labels == [
        "density_norm", "density_rc", "OBS00_background_level"]
    assert set(fit.results) == set(fit.labels)
    assert "optimize: MAP" in repr(fit)
    again = make_fit(simulated).load(fit.dump(tmp_path / "map.npz"))
    np.testing.assert_array_equal(again.best_fit, fit.best_fit)
    assert again.max_log_posterior == fit.max_log_posterior
    prof = fit.profiles([50.0, 200.0])
    assert prof["ne"].shape == (2,) and np.all(prof["Te"] == 5.0)
    # a dict start, by name
    fit.run("optimize", x0={"density_norm": 1e-2, "density_rc": 300.0,
                            "OBS00_background_level": -5.5})
    check(fit.best_fit, 0.1)
    with pytest.raises(ValueError, match="missing"):
        fit.run("optimize", x0={"density_norm": 1e-2})


def test_numpyro_samples_the_posterior(simulated):
    fit = make_fit(simulated)
    fit.run("optimize")
    fit.run("numpyro", num_warmup=300, num_samples=500, progress_bar=False)
    assert fit.best_fit is not None  # kept: NUTS started from it
    assert fit.samples.shape == (500, 3)
    np.testing.assert_allclose(fit.weights.sum(), 1)
    med, lo, hi = fit.results["density_rc"]
    assert abs(med - TRUTH["rc"]) < 3 * max(lo, hi) + 5
    check(fit.quantiles([0.5])[0], 0.1)
    prof = fit.profiles([50.0, 200.0], quantities=("ne", "K"), nsamples=50)
    assert prof["ne"].shape == (3, 2)
    assert np.all(np.diff(prof["ne"], axis=0) >= 0)
    assert "numpyro: median" in repr(fit) and "min ESS" in repr(fit)
    assert 20 < fit.ess and fit.rhat is None


def test_nautilus_gives_the_evidence(simulated, tmp_path):
    pytest.importorskip("nautilus")
    fit = make_fit(simulated)
    fit.run("nautilus", n_live=200, n_eff=1000, seed=1, verbose=False,
            checkpoint=tmp_path / "run")
    assert (tmp_path / "run.hdf5").exists()
    assert np.isfinite(fit.logz)
    np.testing.assert_allclose(fit.weights.sum(), 1)
    check(fit.quantiles([0.5])[0], 0.1)
    assert "log Z" in repr(fit)

    # dump and load into a new fitter with the same parameters
    path = fit.dump(tmp_path / "results")
    again = make_fit(simulated).load(path)
    assert again.method == "nautilus" and again.logz == fit.logz
    np.testing.assert_array_equal(again.samples, fit.samples)
    assert repr(again) == repr(fit)
    other = pf.Fitter(pf.models.Cluster(
        z=0.5, density=Beta(norm=pf.priors.loguniform(1e-3, 1.0), rc=150.0),
        temperature=Constant(norm=5.0)), simulated.data)
    with pytest.raises(ValueError, match="free parameters"):
        other.load(path)


def test_array_prior_through_the_methods(simulated):
    """An array-valued prior takes several entries of the vector."""
    model = pf.models.Cluster(
        z=0.5,
        density=Beta(norm=pf.priors.loguniform(1e-3, 1.0),
                     rc=150.0, beta=0.7),
        temperature=Constant(norm=pf.priors.uniform(2.0, 10.0, shape=1)),
    )
    fit = pf.Fitter(model, simulated.data)
    assert fit.ndim == 3
    fit.run("optimize")
    assert fit.best_fit.shape == (3,)
    assert "temperature_norm" in repr(fit)


def test_metallicity_prior(simulated):
    """A prior (or number) for the metallicity is a uniform Z, free."""
    import jax

    model = pf.models.Cluster(
        z=0.5,
        density=Beta(norm=pf.priors.loguniform(1e-3, 1.0), rc=150.0,
                     beta=0.7),
        temperature=Constant(norm=5.0),
        metallicity=pf.priors.uniform(0.1, 1.0),
    )
    temps = np.geomspace(0.5, 50, 20)
    rates = np.ones((1, 2, temps.size))
    rates[:, 1] = 3.0  # the rate at Z = 1: the metals matter
    obs = profile(np.ones((241, 241)), background_radius=0.0,
                  emission=pf.emission.EmissionTable(rates, temps,
                                                     ((0.5, 2.0),)))
    obs.background.level = pf.priors.uniform(-7.0, -5.0)
    fit = pf.Fitter(model, obs.data)
    assert fit.free == ["density_norm", "metallicity_norm",
                        "OBS00_background_level"]
    x = np.array([0.05, 0.3, -6.0])
    grad = jax.grad(fit.log_posterior)(x)
    assert np.isfinite(fit.log_posterior(x)) and grad[1] != 0
    fixed = pf.models.Cluster(z=0.5, density=Beta(norm=0.05, rc=150.0),
                              temperature=Constant(norm=5.0),
                              metallicity=0.4)
    assert fixed.metallicity.norm == 0.4


def test_checks_and_figures(simulated):
    from profiterol.fitter.checks import expected_deviance

    # the expected deviance against simulated Poisson counts
    rng = np.random.default_rng(0)
    mu = np.array([0.3, 2.0, 15.0])
    k = rng.poisson(mu, size=(200000, 3))
    from profiterol.fitter.checks import _deviance

    mean, var = expected_deviance(mu)
    np.testing.assert_allclose(mean, _deviance(k, mu).mean(0), rtol=0.01)
    np.testing.assert_allclose(var, _deviance(k, mu).var(0), rtol=0.03)

    fit = make_fit(simulated)
    fit.run("optimize", nstarts=2, seed=1)
    rows = fit.check(show=False)
    assert len(rows) == 1 and rows[0]["ppp"] is None
    assert abs(rows[0]["sigma"]) < 4  # simulated from the model
    pred = fit.predict()["OBS00"]
    assert pred["total"].shape == simulated.counts.shape

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    fit.plot_brightness().savefig("/dev/null", format="png")
    fit.plot_profiles().savefig("/dev/null", format="png")
    with pytest.raises(RuntimeError, match="sampler"):
        fit.plot_corner()
    fit.samples = fit.best_fit[None] * rng.normal(1, 0.01, (500, 3))
    fit.weights = np.full(500, 1 / 500)
    rows = fit.check(show=False, nsamples=200)
    assert 0.0 <= rows[0]["ppp"] <= 1.0
    fit.plot_corner().savefig("/dev/null", format="png")
