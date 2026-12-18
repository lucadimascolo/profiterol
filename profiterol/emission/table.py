"""Emissivity tables: building (through Sherpa), caching and interpolation."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from . import build as _build

BUILDER = Path(_build.__file__)

_SETTINGS = ("z", "nh", "absorption", "abund", "xsect", "channels", "trace",
             "spectrum")


class EmissionTable:
    """Count rates per unit APEC normalisation, for a set of bands.

    ``rates[b, 0]`` and ``rates[b, 1]`` are the rates in band ``b`` at
    metallicity 0 and 1, on the grid ``temperatures``. Values in between
    are interpolated linearly in log T, and linearly in metallicity (which
    is exact).
    """

    def __init__(self, rates, temperatures, bands, **meta):
        rates = np.asarray(rates, dtype=float)
        temperatures = np.asarray(temperatures, dtype=float)
        bands = np.atleast_2d(np.asarray(bands, dtype=float))
        if rates.shape != (len(bands), 2, temperatures.size):
            raise ValueError(
                f"rates has shape {rates.shape}, expected "
                f"{(len(bands), 2, temperatures.size)}"
            )
        if np.any(np.diff(temperatures) <= 0) or temperatures[0] <= 0:
            raise ValueError("temperatures must be positive and increasing")
        self.rates = rates
        self.temperatures = temperatures
        self.bands = bands
        self.meta = meta
        self._logt = jnp.asarray(np.log(temperatures))
        self._r0 = jnp.asarray(rates[:, 0])
        self._dr = jnp.asarray(rates[:, 1] - rates[:, 0])

    def __len__(self):
        """Return the number of bands."""
        return len(self.bands)

    def __repr__(self):
        bands = ", ".join(f"{lo:g}-{hi:g}" for lo, hi in self.bands)
        info = ", ".join(
            f"{k}={self.meta[k]}" for k in _SETTINGS if k in self.meta
        )
        return f"EmissionTable(bands=[{bands}] keV, {info})"

    def __call__(self, temperature, metallicity):
        """Interpolate the rates.

        Parameters
        ----------
        temperature, metallicity : array_like
            Temperature (keV) and metallicity (solar units), broadcastable.

        Returns
        -------
        jax.Array
            Rates with shape ``(n_bands,) + broadcast shape``. Temperatures
            outside the grid are clamped to its ends.

        """
        temperature, metallicity = jnp.broadcast_arrays(
            jnp.asarray(temperature, dtype=float),
            jnp.asarray(metallicity, dtype=float),
        )
        logt = jnp.log(temperature).ravel()

        def interp(row):
            return jnp.interp(logt, self._logt, row)

        r0 = jnp.stack([interp(row) for row in self._r0])
        dr = jnp.stack([interp(row) for row in self._dr])
        out = r0 + metallicity.ravel()[None] * dr
        return out.reshape((len(self),) + temperature.shape)

    def save(self, path):
        """Save the table as .npz."""
        meta = {
            k: v if isinstance(v, (str, float, int)) else str(v)
            for k, v in self.meta.items()
        }
        np.savez(
            path,
            rates=self.rates,
            temperatures=self.temperatures,
            bands=self.bands,
            **meta,
        )

    @classmethod
    def load(cls, path):
        """Load a table saved by :meth:`save` or by the builder."""
        with np.load(path) as data:
            arrays = {k: data[k] for k in data.files}
        meta = {
            k: v.item() if v.ndim == 0 else v
            for k, v in arrays.items()
            if k not in ("rates", "temperatures", "bands")
        }
        return cls(
            arrays["rates"], arrays["temperatures"], arrays["bands"], **meta
        )

    @classmethod
    def build(
        cls,
        rmf,
        arf,
        bands,
        z,
        nh,
        temperatures=None,
        env="ciao",
        store_path=None,
        **options,
    ):
        """Build a table with Sherpa, or load it from `store_path`.

        Parameters
        ----------
        rmf, arf : str or Path
            Response files.
        bands : sequence of (float, float)
            Energy bands, in keV.
        z : float
            Redshift.
        nh : float
            Absorbing column, in 1e22 cm^-2.
        temperatures : array_like, optional
            Temperature grid in keV; the builder's default if omitted.
        env : str or None
            Conda environment with Sherpa and the XSPEC models, where the
            builder is run with ``conda run``. None runs it in this
            process, which then needs Sherpa.
        store_path : str or Path, optional
            Folder where the table is kept, named after the hash of the
            responses, the settings and the builder; an existing one is
            loaded instead of built. None: build and keep nothing.
        **options
            ``absorption``, ``abund``, ``xsect``, ``channels``, ``trace``,
            ``spectrum``: see :func:`profiterol.emission.build.build`.

        """
        rmf, arf = Path(rmf).resolve(), Path(arf).resolve()
        for path in (rmf, arf):
            if not path.is_file():
                raise FileNotFoundError(path)
        config = dict(
            rmf=str(rmf),
            arf=str(arf),
            bands=np.atleast_2d(np.asarray(bands, dtype=float)).tolist(),
            z=float(z),
            nh=float(nh),
            **options,
        )
        if temperatures is not None:
            config["temperatures"] = np.asarray(
                temperatures, dtype=float
            ).tolist()

        target = None
        if store_path is not None:
            target = Path(store_path) / f"{_key(config)}.npz"
            if target.is_file():
                return cls.load(target)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "table.npz"
            if env is None:
                np.savez(out, **_build.build(**config))
            else:
                _run(env, config, Path(tmp), out)
            table = cls.load(out)
            if target is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(out, target)
        return table


def _digest(path):
    """Return the SHA-256 of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _key(config):
    """Return the store key: response contents, settings and builder."""
    payload = {k: v for k, v in config.items() if k not in ("rmf", "arf")}
    payload["rmf"] = _digest(config["rmf"])
    payload["arf"] = _digest(config["arf"])
    payload["builder"] = _digest(BUILDER)
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def _run(env, config, tmp, out):
    """Run the builder as a script in another conda environment."""
    conda = shutil.which("conda") or os.environ.get("CONDA_EXE")
    if conda is None:
        raise RuntimeError("conda not found: cannot run the builder")
    cfg = tmp / "config.json"
    cfg.write_text(json.dumps(config))
    cmd = [conda, "run", "-n", env, "python", "-I", str(BUILDER)]
    proc = subprocess.run(
        cmd + [str(cfg), str(out)], capture_output=True, text=True
    )
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(
            f"emission builder failed in conda env {env!r}:\n"
            f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )
