"""The cosmology profiterol works in: one default, set per model.

`DEFAULT` is a flat LambdaCDM with H0 = 70, Om0 = 0.3 (as eszee);
`Cluster(cosmology=...)` replaces it by any astropy cosmology or the name of
a built-in one ("Planck15", "Planck18", ...).
"""

from astropy import cosmology

__all__ = ["DEFAULT", "get"]

DEFAULT = cosmology.FlatLambdaCDM(
    H0=70.00, Om0=0.30, Tcmb0=2.7255, name="flat LambdaCDM 70/0.3"
)


def get(cosmo):
    """Return an astropy cosmology: itself, a built-in name or the default."""
    if cosmo is None:
        return DEFAULT
    if isinstance(cosmo, str):
        if cosmo not in cosmology.realizations.available:
            raise KeyError(
                f"Unknown cosmology {cosmo!r}; astropy has "
                f"{cosmology.realizations.available}."
            )
        return getattr(cosmology, cosmo)
    if not isinstance(cosmo, cosmology.Cosmology):
        raise TypeError("cosmology must be an astropy Cosmology or a name.")
    return cosmo
