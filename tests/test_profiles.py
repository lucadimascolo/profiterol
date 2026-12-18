import itertools

import jax
import jax.numpy as jp
import numpy as np
import pytest
from numpyro.distributions.transforms import biject_to
from test_model import in_model

import profiterol as pf
from profiterol import priors
from profiterol.profiles import (
    Beta,
    Constant,
    GaussianProcess,
    Product,
    Profile,
    Spline,
    Sum,
    density,
    entropy,
    gNFW,
    kernels,
    pressure,
    temperature,
)

R = np.geomspace(1.0, 3000.0, 60)


class Fn(Profile):
    """A fixed function of r, for tests."""

    def __init__(self, func):
        super().__init__()
        object.__setattr__(self, "_func", func)
        self._done()

    def profile(self, r):
        return self._func(r)


def ne_ref(r):
    return 1e-2 * (1 + (r / 150.0) ** 2) ** (-1.05)


def te_ref(r):
    return 4.0 + 6.0 * (r / 300.0) / (1 + r / 300.0)


REF = dict(
    density=ne_ref,
    temperature=te_ref,
    pressure=lambda r: ne_ref(r) * te_ref(r),
    entropy=lambda r: te_ref(r) * ne_ref(r) ** (-2 / 3),
)


def thermo(cl):
    return cl.thermo(R, in_model(cl).extract(
        [0.0] * in_model(cl).ndim))


# --- ordered prior
def test_ordered_same_prior_for_all():
    p = priors.ordered(priors.loguniform(10.0, 1000.0), 3)
    u = np.random.default_rng(0).uniform(size=(40000, 3))
    x = np.asarray(jax.vmap(p.unit_transform)(jp.asarray(u)))
    assert np.all(np.diff(x, axis=1) > 0)
    assert np.all((x > 10) & (x < 1000))
    y = np.asarray(p.sample(jax.random.PRNGKey(1), (40000,)))
    assert np.all(np.diff(y, axis=1) > 0)
    np.testing.assert_allclose(np.log(x).mean(0), np.log(y).mean(0),
                               atol=0.03)
    # density: n! prod p(x_i) on increasing vectors
    v = jp.asarray([20.0, 50.0, 400.0])
    want = np.log(6.0) - 3 * np.log(np.log(100.0)) - np.log(20 * 50 * 400)
    assert float(p.log_prob(v)) == pytest.approx(want)
    assert bool(p.support(v)) and not bool(p.support(v[::-1]))
    # an array-valued prior with equal entries is the same
    q = priors.ordered(priors.uniform(0.0, 2.0, shape=2))
    assert q.size == 2
    assert float(q.log_prob(jp.asarray([0.5, 1.0]))) == pytest.approx(
        np.log(2.0) - 2 * np.log(2.0))


def test_ordered_refuses_different_priors():
    with pytest.raises(ValueError, match="same prior for every value"):
        priors.ordered(priors.gaussian(jp.asarray([1.0, 3.0]), 1.0))
    with pytest.raises(ValueError, match="same prior for every value"):
        priors.ordered(priors.uniform(jp.asarray([0.0, 1.0]), 5.0))
    with pytest.raises(ValueError, match="same prior for every value"):
        density.MultiBeta(3, rc=priors.gaussian(
            jp.asarray([30.0, 200.0, 800.0]), 50.0))
    # equal entries are one prior
    p = priors.ordered(priors.gaussian(jp.asarray([1.0, 1.0]), 1.0))
    x = p.unit_transform(jp.asarray([0.3, 0.6]))
    assert float(x[0]) < float(x[1])
    t = biject_to(p.support)
    assert bool(p.support(t(jp.asarray([0.2, -1.0]))))


def test_ordered_bijection_and_errors():
    p = priors.ordered(priors.loguniform(1.0, 100.0), 4)
    t = biject_to(p.support)
    z = jp.asarray(np.random.default_rng(2).normal(size=(10, 4)))
    x = t(z)
    assert bool(jp.all(p.support(x)))
    np.testing.assert_allclose(np.asarray(t.inv(x)), np.asarray(z),
                               atol=1e-8)
    with pytest.raises(ValueError, match="number of values"):
        priors.ordered(priors.uniform(0.0, 1.0))
    with pytest.raises(ValueError, match="for 3 values"):
        priors.ordered(priors.uniform(0.0, 1.0, shape=2), 3)


def test_multibeta_orders_the_radii_itself():
    mb = density.MultiBeta(3, rc=priors.uniform(10.0, 1000.0, shape=3))
    assert isinstance(mb.rc, priors.Ordered)
    mb.rc = priors.loguniform(10.0, 1000.0)  # one prior for each radius
    assert isinstance(mb.rc, priors.Ordered) and mb.rc.size == 3
    mb.rc = [30.0, 200.0, 800.0]  # fixed: left alone
    assert not isinstance(mb.rc, priors.Ordered)
    with pytest.raises(ValueError, match="2 values for 3"):
        mb.rc = priors.ordered(priors.uniform(1.0, 2.0), 2)


def test_ordered_prior_in_the_fitter_and_nuts():
    mb = density.MultiBeta(2, ne0=[1e-2, 1e-3],
                           rc=priors.loguniform(10.0, 1000.0))
    cl = pf.models.Cluster(z=0.5, density=mb, temperature=Constant(5.0))
    fit = in_model(cl)
    assert fit.shapes == {"density_rc": (2,)}
    x = np.asarray(fit.prior_transform(jp.asarray([0.3, 0.9])))
    assert x[0] < x[1]
    assert np.isfinite(float(fit.log_prior(x)))
    assert float(fit.log_prior(x[::-1])) == -np.inf
    fit.run("numpyro", num_warmup=200, num_samples=300, progress_bar=False)
    s = fit.samples
    assert np.all(s[:, 0] < s[:, 1])
    fit.run("optimize", nstarts=2)
    assert fit.best_fit[0] < fit.best_fit[1]


# --- MultiBeta
def beta(r, n0, rc, b):
    return n0 * (1 + (r / rc) ** 2) ** (-1.5 * b)


def test_multibeta_reduces_to_beta_and_adds_densities():
    one = density.MultiBeta(1, ne0=1e-2, rc=120.0, beta=0.7)
    np.testing.assert_allclose(one.profile(R, 1e-2, 120.0, 0.7),
                               beta(R, 1e-2, 120.0, 0.7))
    two = density.MultiBeta(2)
    got = two.profile(R, jp.asarray([1e-2, 2e-3]), jp.asarray([50.0, 400.0]),
                      jp.asarray([0.6, 0.9]))
    want = beta(R, 1e-2, 50.0, 0.6) + beta(R, 2e-3, 400.0, 0.9)
    np.testing.assert_allclose(got, want)
    # one beta for all
    got = two.profile(R, jp.asarray([1e-2, 2e-3]), jp.asarray([50.0, 400.0]),
                      0.7)
    want = beta(R, 1e-2, 50.0, 0.7) + beta(R, 2e-3, 400.0, 0.7)
    np.testing.assert_allclose(got, want)
    # the same as Beta + Beta
    cl = pf.models.Cluster(
        z=0.5, temperature=Constant(5.0),
        density=Beta(norm=1e-2, rc=50.0, beta=0.6)
        + Beta(norm=2e-3, rc=400.0, beta=0.9))
    np.testing.assert_allclose(
        thermo(cl)["ne"], beta(R, 1e-2, 50.0, 0.6) + beta(R, 2e-3, 400.0, 0.9))


def test_quadrature_mode():
    def double(r):  # the published double beta model, in ne^2
        return np.sqrt(beta(r, 1e-2, 50.0, 0.6) ** 2
                       + beta(r, 2e-3, 400.0, 0.9) ** 2)

    mb = density.MultiBeta(2, mode="quadrature")
    got = mb.profile(R, jp.asarray([1e-2, 2e-3]), jp.asarray([50.0, 400.0]),
                     jp.asarray([0.6, 0.9]))
    np.testing.assert_allclose(got, double(R))
    q = Sum(Beta(norm=1e-2, rc=50.0, beta=0.6),
            Beta(norm=2e-3, rc=400.0, beta=0.9), mode="quadrature")
    cl = pf.models.Cluster(z=0.5, density=q, temperature=Constant(5.0))
    np.testing.assert_allclose(thermo(cl)["ne"], double(R))
    # quadrature sums flatten among themselves only
    q = Sum(Beta(), Beta(), mode="quadrature")
    q3 = Sum(q, Beta(norm=1e-3, rc=900.0), mode="quadrature")
    assert len(q3.children) == 3
    q = Sum(Beta(), Beta(), mode="quadrature")
    mixed = q + Beta(norm=1e-3, rc=900.0)
    assert len(mixed.children) == 2 and mixed.mode == "linear"
    with pytest.raises(ValueError, match="Unknown mode"):
        density.MultiBeta(2, mode="cubic")
    with pytest.raises(ValueError, match="Unknown mode"):
        Sum(Beta(), Beta(), mode="cubic")


def test_multibeta_sizes():
    with pytest.raises(ValueError, match="3 values for 2"):
        density.MultiBeta(2, ne0=[1, 2, 3])
    with pytest.raises(ValueError, match="positive integer"):
        density.MultiBeta(0)
    mb = density.MultiBeta(3)
    mb.rc = priors.uniform(1.0, 10.0, shape=3)
    with pytest.raises(ValueError, match="2 values for 3"):
        mb.beta = priors.uniform(0.3, 1.5, shape=2)


def test_multibeta_single_prior_is_per_component():
    mb = density.MultiBeta(3, ne0=priors.loguniform(1e-5, 1e-1),
                           rc=priors.loguniform(10.0, 1000.0),
                           beta=priors.uniform(0.3, 1.5))
    assert mb.ne0.shape() == (3,) and mb.beta.shape() == (3,)
    assert isinstance(mb.rc, priors.Ordered)
    assert not isinstance(mb.ne0, priors.Ordered)  # no ordering there
    cl = pf.models.Cluster(z=0.5, density=mb, temperature=Constant(5.0))
    fit = in_model(cl)
    assert fit.shapes == {"density_ne0": (3,), "density_rc": (3,),
                          "density_beta": (3,)}
    # a number is the same fixed value for all
    assert density.MultiBeta(3, beta=0.7).beta == 0.7


def test_multibeta_common():
    mb = density.MultiBeta(2, ne0=priors.loguniform(1e-5, 1e-1),
                           rc=priors.loguniform(10.0, 1000.0),
                           beta=priors.uniform(0.3, 1.5), common="beta")
    assert mb.beta.shape() == ()
    cl = pf.models.Cluster(z=0.5, density=mb, temperature=Constant(5.0))
    fit = in_model(cl)
    assert fit.shapes["density_beta"] == ()
    pars = fit.extract([1e-2, 1e-3, 50.0, 500.0, 0.8])
    got = cl.thermo(R, pars)["ne"]
    want = beta(R, 1e-2, 50.0, 0.8) + beta(R, 1e-3, 500.0, 0.8)
    np.testing.assert_allclose(got, want)
    with pytest.raises(ValueError, match="common to the components"):
        mb.beta = priors.uniform(0.3, 1.5, shape=2)
    with pytest.raises(ValueError, match="only ne0 and beta"):
        density.MultiBeta(2, common=("rc",))


# --- entropy and the closure
@pytest.mark.parametrize("pair", list(itertools.combinations(REF, 2)))
def test_closure_any_pair(pair):
    cl = pf.models.Cluster(z=0.5, **{s: Fn(REF[s]) for s in pair})
    out = thermo(cl)
    for key, slot in zip(("ne", "Te", "Pe", "K"), REF):
        np.testing.assert_allclose(out[key], REF[slot](R), rtol=1e-10)
    assert set(cl.derived) == set(REF) - set(pair)


def test_closure_over_and_under_determined():
    with pytest.raises(ValueError, match="over-determined"):
        pf.models.Cluster(z=0.5, density=Fn(ne_ref), temperature=Fn(te_ref),
                          entropy=Fn(REF["entropy"]))
    with pytest.raises(ValueError, match="exactly two"):
        pf.models.Cluster(z=0.5, entropy=Fn(REF["entropy"]))


def test_cavagnolo_and_baseline():
    c = entropy.Cavagnolo09()
    np.testing.assert_allclose(c.profile(R, 10.0, 150.0, 1.1),
                               10.0 + 150.0 * (R / 100) ** 1.1)
    base = entropy.Baseline(m500=5e14)
    with pytest.raises(RuntimeError, match="Cluster"):
        base.r500(5e14)
    cl = pf.models.Cluster(z=0.3, density=Beta(norm=1e-2, rc=200.0),
                           entropy=base)
    ez = float(cl.cosmology.efunc(0.3))
    k500 = 106.0 * (5.0 / 0.15) ** (2 / 3) * ez ** (-2 / 3)
    assert float(base.k500(5e14)) == pytest.approx(k500)
    r500 = float(base.r500(5e14))
    k = base.profile(jp.asarray([r500]), 5e14, 1.42, 1.1, 0.15)
    assert float(k[0]) == pytest.approx(1.42 * k500)
    assert cl.entropy.units["m500"] == "Msun"
    out = thermo(cl)
    np.testing.assert_allclose(out["K"], out["Te"] * out["ne"] ** (-2 / 3))


def test_entropy_specific_profile_slot():
    with pytest.raises(TypeError, match="entropy profile"):
        pf.models.Cluster(z=0.5, density=entropy.Cavagnolo09(),
                          temperature=Constant(5.0))


# --- composition
def test_sum_and_product():
    a = Beta(norm=1e-2, rc=50.0, beta=0.8)
    b = Beta(norm=2e-3, rc=500.0, beta=0.6)
    cl = pf.models.Cluster(z=0.5, density=a + b, temperature=Constant(5.0))
    assert isinstance(cl.density, Sum)
    prior = in_model(cl).priors
    assert {"density_0_norm", "density_1_rc"} <= set(prior)
    assert cl.density.children["0"].units["norm"] == "cm^-3"
    out = thermo(cl)
    want = (a.profile(R, 1e-2, 50.0, 0.8) + b.profile(R, 2e-3, 500.0, 0.6))
    np.testing.assert_allclose(out["ne"], want)

    g = gNFW(norm=5e-2, rs=300.0)
    f = Beta(norm=1.0, rc=1000.0, beta=-0.2)  # a rising factor
    cl = pf.models.Cluster(z=0.5, density=Beta(norm=1e-2, rc=100.0),
                           pressure=2 * g * f)
    assert isinstance(cl.pressure, Product)
    parts = list(cl.pressure.children.values())
    assert len(parts) == 3  # flattened
    assert parts[0].units["norm"] == ""  # the number
    assert parts[1].units["norm"] == "keV cm^-3"
    assert parts[2].units["norm"] == ""
    out = thermo(cl)
    want = 2 * g.profile(R, 5e-2, 300.0, 1.051, 5.4905, 0.3081) * \
        f.profile(R, 1.0, 1000.0, -0.2)
    np.testing.assert_allclose(out["Pe"], want)


def test_composite_ties_and_errors():
    a = Beta(norm=1e-2, rc=priors.loguniform(10.0, 100.0), beta=0.8)
    b = Beta(norm=2e-3, rc=500.0, beta=priors.boundto(a, "beta"))
    cl = pf.models.Cluster(z=0.5, density=a + b, temperature=Constant(5.0))
    fit = in_model(cl)
    assert fit.free == ["density_0_rc"]
    pars = fit.extract([30.0])
    assert pars["density_1_beta"] == 0.8
    with pytest.raises(TypeError, match="different quantities"):
        density.Vikhlinin06() + temperature.Vikhlinin06()
    with pytest.raises(TypeError, match="temperature profile"):
        pf.models.Cluster(z=0.5, density=temperature.Vikhlinin06() + 1.0,
                          temperature=Constant(5.0))
    with pytest.raises(ValueError, match="twice"):
        a2 = Beta()
        Sum(a2, a2)
    with pytest.raises(TypeError, match="combine"):
        Beta() + "x"


# --- Spline
def test_spline():
    nodes = np.geomspace(10.0, 1000.0, 6)
    sp = Spline(nodes)
    # a power law is reproduced exactly, also beyond the nodes
    vals = 3.0 * (nodes / 100.0) ** -1.7
    np.testing.assert_allclose(sp.profile(R, jp.asarray(vals)),
                               3.0 * (R / 100.0) ** -1.7, rtol=1e-10)
    # through the nodes; smooth slope
    vals = jp.asarray([5.0, 4.0, 4.5, 3.0, 1.0, 0.2])
    np.testing.assert_allclose(sp.profile(jp.asarray(nodes), vals), vals,
                               rtol=1e-10)

    def slope(t):
        return jax.grad(lambda u: jp.log(sp.profile(jp.exp(u), vals)))(t)

    for x in np.log(nodes[1:-1]):
        assert float(slope(x - 1e-7)) == pytest.approx(
            float(slope(x + 1e-7)), abs=1e-4)
    flat = Spline(nodes, extrapolate="flat")
    out = flat.profile(jp.asarray([1.0, 5000.0]), vals)
    np.testing.assert_allclose(out, [5.0, 0.2])
    with pytest.raises(ValueError):
        Spline([10.0, 5.0])


# --- Gaussian process
def test_gaussian_process():
    mean = Beta(norm=1e-2, rc=150.0, beta=0.7)
    nodes = np.geomspace(20.0, 1500.0, 7)
    gp = GaussianProcess(mean, nodes, sigma=0.3, length=1.0)
    assert repr(gp.kernel) == "Matern(nu=1.5)"
    cl = pf.models.Cluster(z=0.5, density=gp, temperature=Constant(5.0))
    fit = in_model(cl)
    assert fit.free == ["density_weights"]
    assert "density_mean_rc" in fit.priors and "density_sigma" in fit.priors
    base = np.asarray(mean.profile(R, 1e-2, 150.0, 0.7))
    out = cl.thermo(R, fit.extract(np.zeros(7)))
    np.testing.assert_allclose(out["ne"], base)  # weights 0: the mean
    w = np.random.default_rng(3).normal(size=7)
    pars = fit.extract(w)
    # at the nodes: ln(f / mean) = sigma L w
    at = cl.thermo(jp.asarray(nodes), pars)["ne"]
    x = np.log(nodes)
    d = np.abs(x[:, None] - x[None]) * np.sqrt(3)
    chol = np.linalg.cholesky((1 + d) * np.exp(-d) + 1e-8 * np.eye(7))
    np.testing.assert_allclose(
        np.log(at / mean.profile(jp.asarray(nodes), 1e-2, 150.0, 0.7)),
        0.3 * chol @ w, rtol=1e-6, atol=1e-9)
    # far beyond the nodes: back to the mean
    far = cl.thermo(jp.asarray([1e7]), pars)["ne"]
    assert float(far[0]) == pytest.approx(
        float(mean.profile(jp.asarray([1e7]), 1e-2, 150.0, 0.7)[0]),
        rel=1e-4)
    grad = jax.grad(lambda v: jp.sum(cl.thermo(R, fit.extract(v))["ne"]))
    assert np.all(np.isfinite(np.asarray(grad(jp.asarray(w)))))


@pytest.mark.parametrize("name, func", [
    ("matern12", lambda d: np.exp(-d)),
    ("matern32", lambda d: (1 + np.sqrt(3) * d) * np.exp(-np.sqrt(3) * d)),
    ("matern52", lambda d: (1 + np.sqrt(5) * d + 5 * d**2 / 3)
     * np.exp(-np.sqrt(5) * d)),
    ("se", lambda d: np.exp(-d**2 / 2)),
    ("rq", lambda d: (1 + d**2 / 2) ** -1.0),
])
def test_kernels(name, func):
    d = np.linspace(0.0, 4.0, 9)
    kern = kernels.get(name)
    np.testing.assert_allclose(kern(jp.asarray(d), **{
        k: v[0] for k, v in kern.parameters.items()}), func(d), rtol=1e-12)
    nodes = np.geomspace(20.0, 1500.0, 6)
    gp = GaussianProcess(Beta(norm=1e-2, rc=150.0, beta=0.7), nodes,
                         sigma=0.2, length=0.8, kernel=name)
    cl = pf.models.Cluster(z=0.5, density=gp, temperature=Constant(5.0))
    fit = in_model(cl)
    w = np.random.default_rng(5).normal(size=6)
    ne = np.asarray(cl.thermo(R, fit.extract(w))["ne"])
    assert np.all(np.isfinite(ne)) and np.all(ne > 0)


def test_kernel_parameters():
    nodes = np.geomspace(20.0, 1500.0, 6)
    gp = GaussianProcess(Beta(norm=1e-2, rc=150.0, beta=0.7), nodes,
                         sigma=0.2, length=0.8, kernel="rq",
                         alpha=priors.loguniform(0.1, 10.0))
    cl = pf.models.Cluster(z=0.5, density=gp, temperature=Constant(5.0))
    assert in_model(cl).free == ["density_weights", "density_alpha"]
    with pytest.raises(ValueError, match="no parameter alpha"):
        GaussianProcess(Beta(), nodes, kernel="matern32", alpha=2.0)
    with pytest.raises(ValueError, match="Unknown kernel"):
        GaussianProcess(Beta(), nodes, kernel="cosine")
    with pytest.raises(ValueError, match="nu"):
        kernels.Matern(1.0)
    # rq tends to se for large alpha
    d = jp.linspace(0.0, 3.0, 7)
    np.testing.assert_allclose(kernels.RationalQuadratic()(d, alpha=1e6),
                               kernels.SquaredExponential()(d), rtol=1e-4)


# --- polytropic
def test_polytropic():
    ne = Beta(norm=1e-2, rc=150.0, beta=0.7)
    cl = pf.models.Cluster(z=0.5, density=ne,
                           temperature=temperature.Polytropic(T0=6.0,
                                                              gamma=1.2))
    out = thermo(cl)
    np.testing.assert_allclose(out["Te"], 6.0 * (out["ne"] / 1e-3) ** 0.2)
    cl = pf.models.Cluster(z=0.5, density=Beta(norm=1e-2, rc=150.0),
                           pressure=pressure.Polytropic(P0=6e-3, gamma=1.2))
    out = thermo(cl)
    np.testing.assert_allclose(out["Pe"], 6e-3 * (out["ne"] / 1e-3) ** 1.2)
    np.testing.assert_allclose(out["Te"], out["Pe"] / out["ne"])
    with pytest.raises(ValueError, match="function of ne"):
        pf.models.Cluster(z=0.5, pressure=gNFW(norm=1e-2, rs=300.0),
                          temperature=temperature.Polytropic(T0=6.0,
                                                             gamma=1.2))
    # a polytrope inside a composite still gets the density
    cl = pf.models.Cluster(
        z=0.5, density=Beta(norm=1e-2, rc=150.0),
        temperature=temperature.Polytropic(T0=6.0, gamma=1.0) * 1.5)
    np.testing.assert_allclose(thermo(cl)["Te"], 9.0)
