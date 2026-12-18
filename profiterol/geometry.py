"""Spherical shells and their projection onto annuli; lengths in kpc.

The 3D model is evaluated on a set of spherical shells, each taken as
uniform. The volume of shell i inside the cylindrical annulus j (along the
whole line of sight) is

    V_ji = 4pi/3 [f(ro, Ri) - f(ro, Ro) - f(ri, Ri) + f(ri, Ro)],

with f(r, R) = max(r^2 - R^2, 0)^(3/2): 4pi/3 f(r, R) is the volume of the
sphere of radius r outside the cylinder of radius R. The emission of a
uniform shell into an annulus is then its emissivity times V_ji, and the
model of the annuli is the matrix product V @ emissivity.
"""

import numpy as np


def _outside(r, R):
    """f(r, R) = max(r^2 - R^2, 0)^(3/2), broadcasting r against R."""
    return np.power(np.clip(r**2 - R**2, 0.00, None), 1.50)


def projection_matrix(shells, annuli):
    """Volume of each shell inside each annulus [kpc^3].

    `shells` and `annuli` are edges (increasing, in kpc). Returns an array
    of shape (n_annuli, n_shells).
    """
    shells = _check_edges(shells, "shell")
    annuli = _check_edges(annuli, "annulus")
    ri, ro = shells[None, :-1], shells[None, 1:]
    Ri, Ro = annuli[:-1, None], annuli[1:, None]
    return (4.00 * np.pi / 3.00) * (
        _outside(ro, Ri)
        - _outside(ro, Ro)
        - _outside(ri, Ri)
        + _outside(ri, Ro)
    )


def _check_edges(edges, what):
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError(f"The {what} edges must be a 1D array of >= 2.")
    if edges[0] < 0.00 or np.any(np.diff(edges) <= 0.00):
        raise ValueError(
            f"The {what} edges must be non-negative and increasing."
        )
    return edges


class Shells:
    """Spherical shells on which the 3D model is evaluated.

    Each shell is treated as uniform, at its volume-weighted mean radius
    `radii` = 3/4 (ro^4 - ri^4) / (ro^3 - ri^3), which is finite also for
    the innermost shell (3/4 of its outer radius when it starts at 0).
    """

    def __init__(self, edges):
        self.edges = _check_edges(edges, "shell")
        ri, ro = self.edges[:-1], self.edges[1:]
        self.radii = 0.75 * (ro**4 - ri**4) / (ro**3 - ri**3)
        self.volumes = (4.00 * np.pi / 3.00) * (ro**3 - ri**3)

    def __len__(self):
        """Return the number of shells."""
        return self.radii.size

    def __repr__(self):
        """Summary of the grid."""
        return (
            f"Shells: {len(self)} from {self.edges[0]:.4g} to "
            f"{self.edges[-1]:.4g} kpc"
        )

    @classmethod
    def from_annuli(cls, annuli, nsub=4, extend=10.00):
        """Shells for the annuli of a radial profile.

        Each annulus is split linearly into `nsub` shells, so that the
        shell edges include the annulus edges. Beyond the outer annulus,
        shells continue geometrically, with the ratio of the last inner
        shell, up to `extend` times the outer radius: they carry the
        emission along the line of sight from beyond the data. Emission
        from farther out is neglected.

        Against the exact projection of beta models (beta = 0.55-0.9)
        into 25 annuli out to 1.5 Mpc, the defaults are accurate to a few
        0.1% in every annulus. A shallow profile needs a large `extend`:
        for beta = 0.55, extend = 5 loses ~1% in the outer annulus.
        """
        annuli = _check_edges(annuli, "annulus")
        if nsub < 1:
            raise ValueError("nsub must be >= 1.")
        if extend < 1.00:
            raise ValueError("extend must be >= 1.")
        inner = np.concatenate(
            [
                np.linspace(lo, hi, nsub + 1)[:-1]
                for lo, hi in zip(annuli[:-1], annuli[1:])
            ]
            + [annuli[-1:]]
        )
        if extend == 1.00:
            return cls(inner)
        ratio = inner[-1] / inner[-2] if inner[-2] > 0.00 else 2.00
        nout = int(np.ceil(np.log(extend) / np.log(ratio)))
        outer = np.geomspace(inner[-1], extend * inner[-1], nout + 1)[1:]
        return cls(np.concatenate([inner, outer]))

    def projection(self, annuli):
        """Volume of each shell inside each annulus, (n_annuli, n_shells)."""
        return projection_matrix(self.edges, annuli)
