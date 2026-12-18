"""Observations and the data container."""

from abc import ABC, abstractmethod

from astropy.coordinates import SkyCoord

from ..profiles.base import _describe
from .regions import read_regions

AUTO = "auto"  # a default set from the data when the observation is added


class Observation(ABC):
    """An observation: data plus the forward model of what it measures.

    An observation may have nuisance parameters (a background level, a
    calibration), declared with `_parameter` like the parameters of a
    profile: a number (fixed), a prior (free) or a `priors.Function`
    (tied). `Data` names them `OBS<nn>_<name>`.

    Its life has two steps. `Data.add_observation` calls `setup(data)`:
    the data are read and reduced (e.g. binned around the centre of the
    data, without the shared masks of the data, `data.masks`, if the
    observation has masks); the settings are fixed from then on. `Fitter` calls
    `prepare(model)`, which returns the forward model of the observation
    for that model.
    """

    def __init__(self, name=None):
        self.name = name or type(self).__name__
        self.id = None
        self.data = None
        self.units = {}
        self.description = {}

    def _parameter(self, name, value, units, description):
        self.units[name] = units
        self.description[name] = description
        setattr(self, name, value)

    def _open(self):
        """Refuse a change of settings once the data are reduced."""
        if self.data is not None:
            raise RuntimeError(
                f"{self.name} is already in a Data collection: its "
                "settings are fixed. Build a new observation to change them."
            )

    @property
    def parameters(self):
        """The nuisance parameters and their current values or priors."""
        return {name: getattr(self, name) for name in self.units}

    def _sub_owners(self):
        """Other holders of this observation's parameters, with a suffix.

        E.g. an X-ray background model: `[(background, "background_")]`,
        whose parameters are named `<id>_background_<name>`.
        """
        return []

    def _describe(self):
        return ", ".join(
            f"{n}={'from the data' if v is AUTO else _describe(v)}"
            for n, v in self.parameters.items()
        )

    @abstractmethod
    def setup(self, data):
        """Read and reduce the data; resolve the `AUTO` defaults."""

    @abstractmethod
    def prepare(self, model):
        """Return the forward model for `model`, with `log_likelihood`."""


class Data:
    """The observations of one cluster, fitted jointly.

    Parameters
    ----------
    center : SkyCoord or (float, float)
        Centre of the cluster (RA, Dec in degrees), shared by every
        observation: radial profiles are extracted around it.
    *observations : Observation
        Added in order, as with `add_observation`.
    sky : Sky, optional
        The astrophysical background of the field, shared by the
        observations with a physical background model; its parameters
        are named `SKY_<name>`. Can be set later, before the fitter.
    masks : sequence, optional
        Regions of the sky to exclude from every observation (ds9 region
        files and/or shapes, see `add_mask`), on top of the masks of each
        observation: e.g. a foreground object or a substructure, while
        the point sources or detector artefacts of one instrument stay
        with its observation.

    """

    def __init__(self, center, *observations, sky=None, masks=()):
        if not isinstance(center, SkyCoord):
            center = SkyCoord(*center, unit="deg")
        self.center = center
        self.sky = sky
        self.masks = []
        self.observations = ()
        self.add_mask(*masks)
        for obs in observations:
            self.add_observation(obs)

    def add_mask(self, *masks):
        """Add regions to exclude from every observation.

        Each is a ds9 region file (read now) or a shape: a `regions` sky
        region or a `Sector`. Shared masks must be set before the first
        observation is added, so that all observations see the same.
        """
        if masks and self.observations:
            raise RuntimeError(
                "Shared masks must be set before the observations are "
                "added: build a new Data collection to change them."
            )
        for m in masks:
            if isinstance(m, (str, bytes)) or hasattr(m, "__fspath__"):
                self.masks += read_regions(m)
            else:
                self.masks.append(m)

    def add_observation(self, obs):
        """Add an observation: name its parameters and reduce its data."""
        if not isinstance(obs, Observation):
            raise TypeError(f"{type(obs).__name__} is not an Observation.")
        if any(obs is o for o in self.observations):
            raise ValueError(f"{obs.name} is already in the data.")
        if obs.data is not None:
            raise ValueError(
                f"{obs.name} is already in another Data collection: build "
                "a new one."
            )
        obs.id = f"OBS{len(self.observations):02d}"
        try:
            obs.setup(self)
        except Exception:
            obs.id = None
            raise
        obs.data = self
        self.observations = self.observations + (obs,)

    @property
    def owners(self):
        """(owner, prefix) pairs, to name the parameters."""
        owners = []
        for obs in self.observations:
            owners.append((obs, f"{obs.id}_"))
            owners += [(sub, f"{obs.id}_{suffix}")
                       for sub, suffix in obs._sub_owners()]
        if self.sky is not None:
            owners.append((self.sky, f"{self.sky.id}_"))
        return owners

    @property
    def priors(self):
        """Every nuisance parameter: value, prior or tie, by name."""
        return {
            prefix + name: value
            for owner, prefix in self.owners
            for name, value in owner.parameters.items()
        }

    def __len__(self):
        """Return the number of observations."""
        return len(self.observations)

    def __iter__(self):
        """Iterate over the observations."""
        return iter(self.observations)

    def __repr__(self):
        lines = [
            f"Data at RA {self.center.ra.deg:.5f}, Dec "
            f"{self.center.dec.deg:.5f}: {len(self)} observation(s)"
        ]
        if self.masks:
            lines[0] += f", {len(self.masks)} shared mask(s)"
        lines += [f"  {o.id}: {o!r}" for o in self.observations]
        if self.sky is not None:
            lines.append(f"  {self.sky.id}: {self.sky!r}")
        return "\n".join(lines)
