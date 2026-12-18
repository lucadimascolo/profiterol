import json
import pickle
import shutil
import subprocess
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from profiterol.emission import EmissionTable
from profiterol.emission import table as tablemod

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "SPT2106" / "analysis"
LEGACY = ROOT / "legacy" / "v0.1.1" / "mbproj2d_cache"
EDGES = [0.30, 0.75, 1.00, 1.25, 1.50, 2.00, 3.00, 4.00, 5.00, 6.00, 7.00]


def toy():
    temps = np.geomspace(0.1, 50.0, 30)
    logt = np.log(temps)
    rates = np.stack(
        [
            np.stack([1.0 + logt, 2.0 + 3.0 * logt]),
            np.stack([np.exp(-temps / 5.0), 2.0 * np.exp(-temps / 5.0)]),
        ]
    )
    return EmissionTable(rates, temps, [(0.5, 2.0), (2.0, 7.0)], z=0.5)


def test_nodes_and_metallicity():
    tab = toy()
    t = tab.temperatures[[3, 10, 20]]
    out = tab(t, 0.0)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out, tab.rates[:, 0, [3, 10, 20]])
    np.testing.assert_allclose(tab(t, 1.0), tab.rates[:, 1, [3, 10, 20]])
    half = tab(t, 0.3)
    np.testing.assert_allclose(half, 0.7 * out + 0.3 * tab(t, 1.0))


def test_log_interpolation_is_exact_for_linear_in_log():
    tab = toy()
    t = np.array([0.37, 2.2, 13.1])
    np.testing.assert_allclose(tab(t, 0.0)[0], 1.0 + np.log(t))


def test_broadcast_and_clamp():
    tab = toy()
    out = tab(np.full((4, 5), 3.0), np.linspace(0, 1, 5))
    assert out.shape == (2, 4, 5)
    lo = tab(1e-3, 0.0)
    np.testing.assert_allclose(lo, tab.rates[:, 0, 0])


def test_jit_and_grad():
    tab = toy()

    def f(t):
        return tab(t, 0.3).sum()

    g = jax.grad(f)(4.0)
    assert np.isfinite(g)
    np.testing.assert_allclose(jax.jit(f)(4.0), f(4.0))


def test_bad_shapes():
    temps = np.geomspace(1, 10, 5)
    with pytest.raises(ValueError, match="shape"):
        EmissionTable(np.zeros((2, 2, 4)), temps, [(1, 2), (2, 3)])
    with pytest.raises(ValueError, match="increasing"):
        EmissionTable(np.zeros((1, 2, 5)), temps[::-1], [(1, 2)])


def test_save_load(tmp_path):
    tab = toy()
    tab.save(tmp_path / "t.npz")
    back = EmissionTable.load(tmp_path / "t.npz")
    np.testing.assert_array_equal(back.rates, tab.rates)
    assert back.meta["z"] == 0.5
    assert "z=0.5" in repr(back)


def test_cache_key(tmp_path):
    rmf, arf = tmp_path / "a.rmf", tmp_path / "a.arf"
    rmf.write_bytes(b"rmf")
    arf.write_bytes(b"arf")
    base = dict(rmf=str(rmf), arf=str(arf), bands=[[0.5, 2.0]], z=1, nh=0.1)
    key = tablemod._key(base)
    assert key == tablemod._key(dict(base))
    assert key != tablemod._key({**base, "abund": "angr"})
    arf.write_bytes(b"arf2")
    assert key != tablemod._key(base)


def test_missing_response(tmp_path):
    with pytest.raises(FileNotFoundError):
        EmissionTable.build(tmp_path / "x.rmf", tmp_path / "x.arf", [(1, 2)],
                            z=1, nh=0.1)


def _has_ciao():
    conda = shutil.which("conda")
    if conda is None:
        return False
    out = subprocess.run([conda, "env", "list", "--json"],
                         capture_output=True, text=True)
    try:
        envs = json.loads(out.stdout)["envs"]
    except (ValueError, KeyError):
        return False
    return any(Path(e).name == "ciao" for e in envs)


def _legacy(obsid):
    rates = {}
    for f in LEGACY.glob("*/*.pickle"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            key, val = pickle.load(open(f, "rb"))
        k = key.split("\n")
        if f"_{obsid}_" in k[2]:
            rates[(float(k[6]), float(k[7]))] = np.asarray(val)
            logt = np.array(eval(k[9]))
    bands = zip(EDGES[:-1], EDGES[1:])
    return np.exp(logt), np.array([rates[b] for b in bands])


@pytest.mark.skipif(
    not (DATA.is_dir() and LEGACY.is_dir() and _has_ciao()),
    reason="needs the SPT2106 responses, the legacy cache and a ciao env",
)
def test_matches_legacy_mbproj2d(tmp_path):
    temps, ref = _legacy("12180")
    sel = np.arange(30, 100, 7)
    root = DATA / "12180" / "SPT2106_12180_clean_crop"
    tab = EmissionTable.build(
        f"{root}.rmf", f"{root}.arf", list(zip(EDGES[:-1], EDGES[1:])),
        z=1.132, nh=0.0431, temperatures=temps[sel], store_path=tmp_path,
    )
    # 1e-4 relative, except for rates many decades below a band's peak
    floor = 1e-6 * ref.max(axis=(1, 2), keepdims=True)
    assert np.all(np.abs(tab.rates - ref[..., sel])
                  <= 1e-4 * np.abs(ref[..., sel]) + floor)
    assert tab.meta["absorption"] == "tbabs"
    assert tab.meta["abund"] == "lodd"
    again = EmissionTable.build(
        f"{root}.rmf", f"{root}.arf", list(zip(EDGES[:-1], EDGES[1:])),
        z=1.132, nh=0.0431, temperatures=temps[sel], store_path=tmp_path,
    )
    np.testing.assert_array_equal(again.rates, tab.rates)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    t = jnp.asarray(temps[sel][3])
    np.testing.assert_allclose(tab(t, 0.3), 0.7 * ref[:, 0, sel[3]]
                               + 0.3 * ref[:, 1, sel[3]], rtol=1e-4)
