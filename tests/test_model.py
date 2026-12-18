from types import SimpleNamespace

import jax
import jax.numpy as jp
import numpy as np
import numpyro.distributions as dist
import pytest

import profiterol as pf
from profiterol.profiles import (
    Beta,
    Constant,
    Profile,
    density,
    gNFW,
    temperature,
)

R = np.geomspace(1.0, 3000.0, 40)


def make_cluster(**kw):
    return pf.models.Cluster(
        z=0.5,
        density=Beta(norm=1e-2, rc=100.0, beta=0.7),
        temperature=Constant(norm=5.0),
        **kw,
    )


class Null(pf.data.Observation):
    """An observation that adds nothing to the likelihood."""

    def setup(self, data):
        pass

    def prepare(self, model):
        return SimpleNamespace(log_likelihood=lambda pars: 0.0)


def in_model(cluster):
    return pf.Fitter(cluster, pf.data.Data((0.0, 0.0), Null()))


class Knots(Profile):
    """Toy profile with an array parameter: piecewise linear in log r."""

    def __init__(self, logr, values=None):
        super().__init__()
        self._logr = jp.asarray(logr)
        self._parameter("values", values, None, "Values at the knots")
        self._done()

    def profile(self, r, values):
        return jp.interp(jp.log(r), self._logr, values)


# --- priors
def test_priors_validation():
    assert isinstance(pf.priors.uniform(0, 1), dist.Uniform)
    assert isinstance(pf.priors.loguniform(1e-3, 1), dist.LogUniform)
    with pytest.raises(ValueError):
        pf.priors.uniform(1, 0)
    with pytest.raises(ValueError):
        pf.priors.loguniform(0, 1)
    with pytest.raises(ValueError):
        pf.priors.gaussian(0, -1)
    with pytest.raises(ValueError):
        pf.priors.uniform(np.zeros(3), np.array([1.0, 0.0, 1.0]))


def test_array_priors_shapes():
    assert pf.priors.uniform(0, 1, shape=5).shape() == (5,)
    assert pf.priors.gaussian(0, 1, shape=(2, 3)).shape() == (2, 3)
    assert pf.priors.loguniform(np.ones(4), 10.0).shape() == (4,)


def test_function_checks_names_and_arity():
    ne = Beta(norm=1e-2, rc=100.0)
    with pytest.raises(ValueError):
        pf.priors.boundto(ne, "nope")
    with pytest.raises(TypeError):
        pf.priors.function(lambda a, b: a, (ne, "rc"))


# --- profiles
def test_profile_guarded_setattr():
    ne = Beta()
    ne.rc = 50.0
    with pytest.raises(AttributeError):
        ne.Rc = 50.0


@pytest.mark.parametrize(
    "comp, pars, expected",
    [
        (
            Beta(),
            dict(norm=2.0, rc=10.0, beta=1.0),
            lambda r: 2.0 * (1 + (r / 10) ** 2) ** -1.5,
        ),
        (
            gNFW(),
            dict(norm=3.0, rs=200.0, alpha=1.0, beta=3.0, gamma=1.0),
            lambda r: 3.0 / ((r / 200) * (1 + r / 200) ** 2),
        ),
        (
            temperature.Vikhlinin06(),
            dict(
                T0=6.0, rcool=50.0, acool=2.0, tmin=0.5,
                rt=500.0, a=0.0, b=2.0, c=0.0,
            ),
            lambda r: 6.0 * ((r / 50) ** 2 + 0.5) / ((r / 50) ** 2 + 1),
        ),
        (Constant(), dict(norm=0.3), lambda r: 0.3 * np.ones_like(r)),
    ],
)
def test_profiles(comp, pars, expected):
    np.testing.assert_allclose(comp.profile(R, **pars), expected(R))


def test_vikhlinin_density_reduces_to_beta():
    v06 = density.Vikhlinin06().profile(
        R, ne0=1e-2, rc=100.0, alpha=0.0, beta=0.7, rs=1e3, gamma=3.0,
        epsilon=0.0, ne02=0.0, rc2=1.0, beta2=0.5,
    )
    beta = Beta().profile(R, norm=1e-2, rc=100.0, beta=0.7)
    np.testing.assert_allclose(v06, beta)


def test_generic_amplitude_takes_slot_units():
    cl = pf.models.Cluster(
        z=0.5,
        density=Beta(norm=1e-2, rc=100.0),
        pressure=Beta(norm=1e-1, rc=200.0),
        metallicity=Beta(norm=0.5, rc=300.0),
    )
    assert cl.density.units["norm"] == "cm^-3"
    assert cl.pressure.units["norm"] == "keV cm^-3"
    assert cl.metallicity.units["norm"] == "Zsun"
    assert cl.metallicity.units["rc"] == "kpc"


# --- cluster closure
def test_cluster_over_determined():
    with pytest.raises(ValueError, match="over-determined"):
        pf.models.Cluster(
            z=0.5, density=Beta(), temperature=Constant(), pressure=gNFW()
        )


@pytest.mark.parametrize(
    "kw", [dict(), dict(density=Beta()), dict(pressure=gNFW())]
)
def test_cluster_under_determined(kw):
    with pytest.raises(ValueError, match="exactly two"):
        pf.models.Cluster(z=0.5, **kw)


def test_specific_profile_in_wrong_slot():
    with pytest.raises(TypeError, match="temperature profile"):
        pf.models.Cluster(
            z=0.5, density=temperature.Vikhlinin06(), temperature=Constant()
        )


def test_failed_cluster_leaves_profiles_free():
    ne = Beta()
    with pytest.raises(ValueError):
        pf.models.Cluster(z=0.5, density=ne)
    pf.models.Cluster(z=0.5, density=ne, temperature=Constant())


def test_profile_cannot_fill_two_slots():
    shape = Beta()
    with pytest.raises(ValueError, match="two slots"):
        pf.models.Cluster(z=0.5, density=shape, temperature=shape)
    cl = make_cluster()
    with pytest.raises(ValueError, match="already the density"):
        pf.models.Cluster(z=0.5, density=cl.density, temperature=Constant())


def test_cluster_bad_redshift():
    with pytest.raises(ValueError):
        pf.models.Cluster(z=-1, density=Beta(), temperature=Constant())


@pytest.mark.parametrize("derived", ["pressure", "temperature", "density"])
def test_closure_consistency(derived):
    comps = dict(
        density=Beta(norm=1e-2, rc=100.0, beta=0.7),
        temperature=Constant(norm=5.0),
        pressure=gNFW(norm=5e-2, rs=300.0),
    )
    del comps[derived]
    cl = pf.models.Cluster(z=0.5, **comps)
    out = cl.thermo(R, in_model(cl).extract([]))
    assert cl.derived == (derived, "entropy")
    np.testing.assert_allclose(out["Pe"], out["ne"] * out["Te"])
    np.testing.assert_allclose(out["K"], out["Te"] * out["ne"] ** (-2 / 3))
    np.testing.assert_allclose(out["Z"], 0.3)


# --- model bookkeeping
def test_model_naming_and_free_order():
    cl = make_cluster()
    cl.density.rc = pf.priors.loguniform(10.0, 1e3)
    cl.temperature.norm = pf.priors.uniform(1.0, 20.0)
    model = in_model(cl)
    assert model.free == ["density_rc", "temperature_norm"]
    pars = model.extract([200.0, 7.0])
    assert pars["density_rc"] == 200.0
    assert pars["density_norm"] == 1e-2
    assert pars["metallicity_norm"] == 0.3


def test_fitter_rejects_unset_and_wrong_types():
    with pytest.raises(ValueError, match="Unset parameters: density_norm"):
        in_model(pf.models.Cluster(
            z=0.5, density=Beta(), temperature=Constant(norm=5.0)
        ))
    data = pf.data.Data((0.0, 0.0), Null())
    with pytest.raises(TypeError, match="Cluster"):
        pf.Fitter(Beta(norm=1.0, rc=1.0), data)
    with pytest.raises(TypeError, match="Data"):
        pf.Fitter(make_cluster(), [Null()])
    with pytest.raises(ValueError, match="no observation"):
        pf.Fitter(make_cluster(), pf.data.Data((0.0, 0.0)))


def test_one_model_several_fitters():
    """The same model (and the same data) can be fitted more than once."""
    cl = make_cluster()
    data = pf.data.Data((0.0, 0.0), Null())
    a, b = pf.Fitter(cl, data), pf.Fitter(cl, data)
    assert a.priors == b.priors
    assert "z = 0.5" in repr(a)


def test_ties_resolve_in_any_order():
    cl = make_cluster(metallicity=Beta(norm=0.5))
    cl.metallicity.rc = pf.priors.function(
        lambda rc: 2 * rc, (cl.density, "rc")
    )
    cl.density.rc = pf.priors.function(
        lambda T: 10 * T, (cl.temperature, "norm")
    )
    cl.temperature.norm = pf.priors.uniform(1.0, 20.0)
    pars = in_model(cl).extract([4.0])
    assert pars["density_rc"] == 40.0
    assert pars["metallicity_rc"] == 80.0


def test_tie_to_profile_outside_model():
    other = Beta(norm=1e-2, rc=50.0)
    cl = make_cluster()
    cl.density.rc = pf.priors.boundto(other, "rc")
    with pytest.raises(ValueError, match="neither in the model"):
        in_model(cl).extract([])


# --- array-valued parameters
def make_array_model():
    logr = np.log(np.geomspace(1.0, 3000.0, 4))
    cl = pf.models.Cluster(
        z=0.5,
        density=Beta(norm=pf.priors.loguniform(1e-4, 1.0), rc=100.0),
        temperature=Knots(logr, values=pf.priors.uniform(1.0, 20.0, shape=4)),
    )
    cl.density.beta = pf.priors.uniform(0.3, 1.5)
    return cl, in_model(cl)


def test_array_parameter_layout():
    cl, model = make_array_model()
    assert model.free == [
        "density_norm", "density_beta",
        "temperature_values",
    ]
    assert model.ndim == 6
    assert model.labels[-1] == "temperature_values[3]"
    values = [1e-2, 0.7, 2.0, 4.0, 6.0, 8.0]
    pars = model.extract(values)
    assert np.shape(pars["density_norm"]) == ()
    np.testing.assert_allclose(
        pars["temperature_values"], [2.0, 4.0, 6.0, 8.0]
    )
    out = cl.thermo(np.geomspace(1.0, 3000.0, 4), pars)
    np.testing.assert_allclose(out["Te"], [2.0, 4.0, 6.0, 8.0])
    with pytest.raises(ValueError, match="Expected 6"):
        model.extract(values[:-1])


def test_array_parameter_prior_and_transform():
    _, model = make_array_model()
    values = jp.array([1e-2, 0.7, 2.0, 4.0, 6.0, 8.0])
    expected = (
        -np.log(1e-2 * np.log(1e4)) - np.log(1.2) - 4 * np.log(19.0)
    )
    np.testing.assert_allclose(model.log_prior(values), expected)
    outside = values.at[3].set(30.0)
    assert model.log_prior(outside) == -np.inf
    u = jp.full(6, 0.5)
    x = model.prior_transform(u)
    np.testing.assert_allclose(x, [1e-2, 0.9, 10.5, 10.5, 10.5, 10.5])


def test_thermo_is_jittable_and_differentiable():
    cl = make_cluster()
    cl.density.norm = pf.priors.loguniform(1e-4, 1.0)
    cl.temperature.norm = pf.priors.uniform(1.0, 20.0)
    model = in_model(cl)
    r = jp.asarray(R)

    @jax.jit
    def total_pressure(values):
        return jp.sum(cl.thermo(r, model.extract(values))["Pe"])

    grad = jax.grad(total_pressure)(jp.array([1e-2, 5.0]))
    beta = (1 + (r / 100.0) ** 2) ** (-1.5 * 0.7)
    np.testing.assert_allclose(grad[0], 5.0 * jp.sum(beta))
    np.testing.assert_allclose(grad[1], 1e-2 * jp.sum(beta))


def test_array_model_is_jittable():
    cl, model = make_array_model()
    f = jax.jit(lambda v: model.log_prior(v) + jp.sum(
        cl.thermo(jp.asarray(R), model.extract(v))["Pe"]
    ))
    v = jp.array([1e-2, 0.7, 2.0, 4.0, 6.0, 8.0])
    assert np.isfinite(f(v))
    assert np.all(np.isfinite(jax.grad(f)(v)))


def test_selfsimilar_a10_pressure():
    from astropy import units as u

    from profiterol.profiles.pressure import SelfSimilar

    cosmo = pf.cosmology.DEFAULT  # h70 = 1
    upp = SelfSimilar(m500=3e14)  # Arnaud et al. 2010, upp
    assert (upp.family, upp.flavor) == ("A10", "upp")
    with pytest.raises(RuntimeError, match="Cluster"):
        upp.r500(3e14)
    cl = pf.models.Cluster(z=0.3, density=Beta(norm=1e-2, rc=100.0),
                           pressure=upp)
    assert cl.derived == ("temperature", "entropy")
    rho = cosmo.critical_density(0.3).to_value(u.Msun / u.kpc**3)
    r500 = (3 * 3e14 / (4 * np.pi * 500 * rho)) ** (1 / 3)
    assert float(upp.r500(3e14)) == pytest.approx(r500)
    # A10 eq. 13 at M500 = 3e14 h70^-1: 1.65e-3 E(z)^(8/3) keV cm^-3 (the
    # 250 fb mu / mue G rho_c M500 / R500 form gives it to 0.02%)
    p500 = 1.65e-3 * cosmo.efunc(0.3) ** (8 / 3)
    assert float(upp.p500(3e14)) == pytest.approx(p500, rel=5e-4)
    # at r = rs = r500 / c500 the shape is 1 / 2^((beta - gamma) / alpha)
    rs = r500 / 1.177
    pars = {f"pressure_{k}": getattr(upp, k) for k in upp.units}
    pars.update({f"density_{k}": getattr(cl.density, k)
                 for k in cl.density.units})
    pars["metallicity_norm"] = 0.3
    th = cl.thermo(jp.array([rs]), pars)
    expect = (float(upp.p500(3e14)) * 8.403
              / 2 ** ((5.4905 - 0.3081) / 1.0510))
    assert float(th["Pe"][0]) == pytest.approx(expect, rel=1e-10)
    assert float(th["Te"][0]) == pytest.approx(expect / float(th["ne"][0]))
    assert "A10 upp (Arnaud et al. 2010" in repr(upp)


def test_selfsimilar_families(capsys):
    from profiterol.profiles.pressure import FAMILIES, SelfSimilar

    with pytest.raises(ValueError, match="Unknown family"):
        SelfSimilar(family="X99")
    with pytest.raises(ValueError, match="Unknown flavor"):
        SelfSimilar(family="A10", flavor="ncc")
    # a family without "upp" takes its first flavor
    assert SelfSimilar(family="G19").flavor == "all"
    # the family's values are the defaults; any can be freed
    p13 = SelfSimilar(family="P13", flavor="cc",
                      c500=pf.priors.uniform(0.3, 3.0))
    assert p13.p0 == FAMILIES["P13"]["flavors"]["cc"]["P0"]
    assert hasattr(p13.c500, "sample")
    # G17: P0 is the pressure at R500
    g17 = SelfSimilar(m500=5e14, family="G17", flavor="mps")
    pf.models.Cluster(z=0.5, density=Beta(norm=1e-2, rc=100.0),
                      pressure=g17)
    r500 = float(g17.r500(5e14))
    pe = g17.profile(np.array([r500]), 5e14, g17.p0, g17.c500, g17.alpha,
                     g17.beta, g17.gamma)
    assert float(pe[0]) == pytest.approx(g17.p0 * float(g17.p500(5e14)))
    # S23: the slopes scale with mass and redshift
    s23 = SelfSimilar(m500=1e15, family="S23")
    pf.models.Cluster(z=1.0, density=Beta(norm=1e-2, rc=100.0),
                      pressure=s23)
    alpha, beta, _ = s23._slopes(1e15, s23.alpha, s23.beta, s23.gamma)
    assert float(alpha) == pytest.approx(10**0.12 * 2.0**-0.41)
    assert float(beta) == pytest.approx(10**0.74 * 2.0**0.02)
    SelfSimilar.zoo()
    out = capsys.readouterr().out
    assert all(f in out for f in FAMILIES)


def test_density_and_pressure_through_the_fitter():
    """(ne, Pe): Te derived, the posterior differentiable in both."""
    from profiterol.profiles.pressure import SelfSimilar

    cl = pf.models.Cluster(
        z=0.5,
        density=Beta(norm=pf.priors.loguniform(1e-3, 1.0), rc=100.0),
        pressure=SelfSimilar(m500=pf.priors.loguniform(1e13, 1e16)),
    )
    fit = pf.Fitter(cl, pf.data.Data((10.0, 10.0), Null()))
    assert fit.free == ["density_norm", "pressure_m500"]
    x = np.array([1e-2, 5e14])
    assert np.all(np.isfinite(jax.grad(fit.log_posterior)(x)))
    th = cl.thermo(R, fit.extract(x))
    np.testing.assert_allclose(th["Te"], th["Pe"] / th["ne"])


def test_piecewise_profile():
    from profiterol.profiles import Piecewise

    radii = np.array([10.0, 100.0, 1000.0])
    comp = Piecewise(radii=radii, values=pf.priors.uniform(1.0, 30.0, shape=3))
    values = np.array([2.0, 8.0, 4.0])
    r = np.array([1.0, 10.0, np.sqrt(10.0) * 10.0, 100.0, 1000.0, 5000.0])
    got = np.asarray(comp.profile(r, radii, values))
    # log-log between the nodes, constant beyond them
    np.testing.assert_allclose(got, [2.0, 2.0, 4.0, 8.0, 4.0, 4.0],
                               rtol=1e-6)
    model = pf.models.Cluster(z=0.3, density=pf.profiles.Beta(
        norm=1e-2, rc=100.0), temperature=comp)
    assert model.priors["temperature_values"] is comp.values


# --- clumping
def test_clumping_defaults_to_none():
    cl = make_cluster()
    assert cl.clumping is None and "clumping" not in cl.profiles
    th = cl.thermo(R, {"density_norm": 1e-2, "density_rc": 100.0,
                       "density_beta": 0.7, "temperature_norm": 5.0,
                       "metallicity_norm": 0.3})
    np.testing.assert_allclose(th["C"], 1.0)
    np.testing.assert_allclose(th["ne_x"], th["ne"])


def test_clumping_slot():
    from profiterol.profiles.clumping import PowerLaw

    comp = PowerLaw(delta=pf.priors.uniform(0.0, 2.0), r0=1000.0)
    cl = make_cluster(clumping=comp)
    assert "PowerLaw (clumping)" in repr(cl)
    fit = in_model(cl)
    assert fit.free == ["clumping_delta"]
    th = cl.thermo(R, fit.extract(np.array([0.5])))
    np.testing.assert_allclose(th["C"], 1.0 + 0.5 * (R / 1000.0) ** 2)
    np.testing.assert_allclose(th["ne_x"], np.sqrt(th["C"]) * th["ne"])
    # the mean density sets the pressure, not the X-ray one
    np.testing.assert_allclose(th["Pe"], th["ne"] * th["Te"])
    assert np.isfinite(jax.grad(fit.log_posterior)(np.array([0.5]))[0])
    # a number or a prior is a uniform clumping factor
    cl = make_cluster(clumping=1.2)
    assert isinstance(cl.clumping, Constant)
    assert cl.priors["clumping_norm"] == 1.2
    with pytest.raises(TypeError, match="cannot be used as density"):
        pf.models.Cluster(z=0.5, density=PowerLaw(delta=1.0, r0=1.0),
                          temperature=Constant(norm=5.0))
