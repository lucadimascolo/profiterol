"""Build count-rate tables for absorbed APEC (or power-law) emission.

This module runs in an environment with Sherpa and its XSPEC models (e.g.
CIAO), which need not have jax. It imports only numpy and sherpa, and never
the rest of profiterol, so it can be run there as a script::

    conda run -n ciao python build.py config.json table.npz

where ``config.json`` holds the keyword arguments of :func:`build`.

Each table gives, for every band, the count rate (counts/s) per unit APEC
normalisation, i.e. for ``norm = 1e-14 / (4 pi [D_A (1+z)]^2) * int ne nH dV
= 1``, on a grid of temperatures, at metallicity 0 and 1 (solar, in the
chosen abundance table). Rates are linear in metallicity, so the two rows
are enough for any value.

With ``spectrum="powerlaw"`` (the cosmic X-ray background) the grid is
one of photon indices instead of temperatures, the rates are per unit
power-law normalisation (photons/keV/cm^2/s at 1 keV), and the two rows
are the same.
"""

import json
import sys

import numpy as np

ABSORPTION = {
    "phabs": "XSphabs",
    "wabs": "XSwabs",
    "tbabs": "XSTBabs",
}

CHANNELS = ("midpoint", "overlap", "inside")
SPECTRA = ("apec", "powerlaw")


def default_temperatures():
    """Return the default temperature grid, in keV."""
    return np.exp(np.linspace(np.log(0.01), np.log(60.00), 100))


def _select(emin, emax, lo, hi, channels):
    """Return the mask of the channels belonging to the band [lo, hi)."""
    if channels == "midpoint":
        mid = 0.50 * (emin + emax)
        return (mid >= lo) & (mid < hi)
    if channels == "overlap":
        return (emax > lo) & (emin < hi)
    return (emin >= lo) & (emax <= hi)


def build(
    rmf,
    arf,
    bands,
    z,
    nh,
    temperatures=None,
    absorption="tbabs",
    abund="lodd",
    xsect="vern",
    channels="inside",
    trace="metallicity",
    spectrum="apec",
):
    """Fold absorbed APEC through a response and integrate over bands.

    Parameters
    ----------
    rmf, arf : str
        Paths of the response files.
    bands : sequence of (float, float)
        Energy bands, in keV.
    z : float
        Redshift.
    nh : float
        Absorbing column, in 1e22 cm^-2.
    temperatures : array_like, optional
        Temperature grid, in keV. Defaults to :func:`default_temperatures`.
    absorption : {"phabs", "wabs", "tbabs"}
        Absorption model.
    abund : str
        XSPEC abundance table (e.g. "lodd", "angr", "aspl", "wilm").
    xsect : str
        XSPEC photoelectric cross-sections (e.g. "vern", "bcmc").
    channels : {"midpoint", "overlap", "inside"}
        Which channels count towards a band: those whose energy midpoint is
        in the band, that overlap it, or that lie fully inside it.
        "inside" matches mbproj2/XSPEC ``ignore`` by energy.
    trace : "metallicity" or float
        Abundance of the APEC trace elements (``APEC_TRACE_ABUND``).
        "metallicity" scales them with the metallicity like every other
        metal (0 in the Z = 0 row, 1 in the Z = 1 row), as mbproj2 does;
        a number holds them fixed, XSPEC's own default being 1.
    spectrum : {"apec", "powerlaw"}
        "powerlaw": an absorbed power law instead, `temperatures` being
        the grid of photon indices (required) and `z` ignored.

    Returns
    -------
    dict
        ``rates`` with shape (n_bands, 2, n_temperatures), for metallicity
        0 and 1, plus every setting needed to reproduce the table.

    """
    from sherpa.astro import xspec
    from sherpa.astro.data import DataPHA
    from sherpa.astro.instrument import Response1D
    from sherpa.astro.io import read_arf, read_rmf

    if absorption not in ABSORPTION:
        raise ValueError(f"absorption must be one of {sorted(ABSORPTION)}")
    if channels not in CHANNELS:
        raise ValueError(f"channels must be one of {CHANNELS}")
    bands = np.atleast_2d(np.asarray(bands, dtype=float))
    if bands.shape[1] != 2 or np.any(bands[:, 1] <= bands[:, 0]):
        raise ValueError("bands must be (low, high) pairs with low < high")
    if spectrum not in SPECTRA:
        raise ValueError(f"spectrum must be one of {SPECTRA}")
    if trace != "metallicity":
        trace = float(trace)
    if temperatures is None and spectrum == "powerlaw":
        raise ValueError("a power-law table needs its grid of indices")
    if temperatures is None:
        temperatures = default_temperatures()
    temperatures = np.asarray(temperatures, dtype=float)
    if temperatures.ndim != 1 or np.any(temperatures <= 0):
        raise ValueError("temperatures must be a 1D array of positive values")

    xspec.set_xsabund(abund)
    xspec.set_xsxsect(xsect)

    rmfdata = read_rmf(rmf)
    arfdata = read_arf(arf)
    chan = np.arange(1, rmfdata.detchans + 1, dtype=float)
    pha = DataPHA("table", chan, np.zeros_like(chan), exposure=1.00)
    pha.set_rmf(rmfdata)
    pha.set_arf(arfdata)

    absmodel = getattr(xspec, ABSORPTION[absorption])("abs")
    absmodel.nH = nh
    emin = np.asarray(rmfdata.e_min)
    emax = np.asarray(rmfdata.e_max)
    masks = [_select(emin, emax, lo, hi, channels) for lo, hi in bands]
    rates = np.zeros((len(bands), 2, temperatures.size))

    if spectrum == "powerlaw":
        power = xspec.XSpowerlaw("power")
        power.norm = 1.00
        model = Response1D(pha)(absmodel * power)
        for ti, index in enumerate(temperatures):
            power.PhoIndex = index
            spec = np.asarray(model(chan))
            for bi, mask in enumerate(masks):
                rates[bi, :, ti] = spec[mask].sum()
    else:
        apec = xspec.XSapec("apec")
        apec.redshift = z
        apec.norm = 1.00
        model = Response1D(pha)(absmodel * apec)
        for zi, metal in enumerate((0.00, 1.00)):
            apec.Abundanc = metal
            level = metal if trace == "metallicity" else float(trace)
            xspec.set_xsxset("APEC_TRACE_ABUND", f"{level:.6g}")
            for ti, temp in enumerate(temperatures):
                apec.kT = temp
                spec = np.asarray(model(chan))
                for bi, mask in enumerate(masks):
                    rates[bi, zi, ti] = spec[mask].sum()

    return dict(
        rates=rates,
        temperatures=temperatures,
        bands=bands,
        z=float(z),
        nh=float(nh),
        rmf=str(rmf),
        arf=str(arf),
        absorption=absorption,
        abund=abund,
        xsect=xsect,
        channels=channels,
        trace=str(trace),
        spectrum=spectrum,
        backend="sherpa",
        versions=json.dumps(_versions()),
    )


def _versions():
    """Return the versions of the software used to build the table."""
    import sherpa
    from sherpa.astro import xspec

    out = dict(sherpa=sherpa.__version__, xspec=xspec.get_xsversion())
    try:
        out["apec"] = xspec.get_xsxset("APECROOT") or "default"
    except Exception:  # noqa: BLE001
        out["apec"] = "unknown"
    return out


def main(argv=None):
    """Read the keyword arguments from JSON and save the table as .npz."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit("usage: python build.py config.json table.npz")
    with open(argv[0]) as f:
        config = json.load(f)
    np.savez(argv[1], **build(**config))


if __name__ == "__main__":
    main()
