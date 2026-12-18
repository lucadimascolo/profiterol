import numpy as np
import pytest
from scipy.special import gamma as G

from profiterol.geometry import Shells, projection_matrix

# annuli like a typical radial profile: a few kpc to ~1.5 Mpc
ANNULI = np.concatenate([[0.0], np.geomspace(5.0, 1500.0, 25)])


def beta_annuli(annuli, rc, beta):
    """Exact projection of (1 + r^2/rc^2)^(-3 beta) into annuli."""
    a = 3.0 * beta - 0.5
    x2 = (annuli / rc) ** 2
    los = np.sqrt(np.pi) * rc * G(a) / G(3.0 * beta)
    cyl = np.pi * rc**2 * (1.0 + x2) ** (1.0 - a) / (a - 1.0)
    return los * (cyl[:-1] - cyl[1:])


def beta_shells(shells, rc, beta):
    return (1.0 + (shells.radii / rc) ** 2) ** (-3.0 * beta)


def test_columns_sum_to_shell_volumes():
    shells = Shells(np.geomspace(1.0, 100.0, 20))
    V = shells.projection(np.linspace(0.0, 150.0, 31))
    np.testing.assert_allclose(V.sum(axis=0), shells.volumes, rtol=1e-12)


def test_single_sphere_in_cylinder():
    r, R = 3.0, 2.0
    V = projection_matrix([0.0, r], [0.0, R])
    expected = 4 * np.pi / 3 * (r**3 - (r**2 - R**2) ** 1.5)
    np.testing.assert_allclose(V[0, 0], expected)


def test_no_emission_outside_shell():
    V = projection_matrix([0.0, 1.0], [1.0, 2.0])
    assert V[0, 0] == 0.0


def test_from_annuli_contains_annulus_edges():
    shells = Shells.from_annuli(ANNULI, nsub=3, extend=4.0)
    assert np.all(np.isin(ANNULI, shells.edges))
    np.testing.assert_allclose(shells.edges[-1], 4.0 * ANNULI[-1])
    # outer shells continue with (about) the step of the last inner one
    steps = shells.edges[2:] / shells.edges[1:-1]
    nin = 3 * (ANNULI.size - 1) - 1
    np.testing.assert_allclose(steps[nin:], steps[nin - 1], rtol=0.05)
    assert len(Shells.from_annuli(ANNULI, nsub=3, extend=1.0)) == nin + 1
    assert np.all(shells.radii > shells.edges[:-1])
    assert np.all(shells.radii < shells.edges[1:])
    np.testing.assert_allclose(shells.radii[0], 0.75 * shells.edges[1])


@pytest.mark.parametrize(
    "rc, beta", [(50.0, 2.0 / 3.0), (200.0, 0.9), (20.0, 0.55)]
)
def test_beta_model_projection(rc, beta):
    shells = Shells.from_annuli(ANNULI)
    model = shells.projection(ANNULI) @ beta_shells(shells, rc, beta)
    exact = beta_annuli(ANNULI, rc, beta)
    np.testing.assert_allclose(model, exact, rtol=5e-3)


def test_beta_model_converges():
    rc, beta = 50.0, 2.0 / 3.0
    exact = beta_annuli(ANNULI, rc, beta)
    errors = []
    for nsub in (1, 4, 16):
        shells = Shells.from_annuli(ANNULI, nsub=nsub, extend=50.0)
        model = shells.projection(ANNULI) @ beta_shells(shells, rc, beta)
        errors.append(np.max(np.abs(model / exact - 1.0)))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 2e-4


@pytest.mark.parametrize(
    "edges", [[1.0], [[0.0, 1.0]], [-1.0, 1.0], [0.0, 2.0, 1.0]]
)
def test_bad_edges(edges):
    with pytest.raises(ValueError):
        Shells(edges)


def test_bad_from_annuli_options():
    with pytest.raises(ValueError):
        Shells.from_annuli(ANNULI, nsub=0)
    with pytest.raises(ValueError):
        Shells.from_annuli(ANNULI, extend=0.5)
