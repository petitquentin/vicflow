"""vicflow: 2D vortex-in-cell fluid simulation for generative art."""

from importlib.metadata import PackageNotFoundError, version

from . import image, palettes, particles, recipes, scenes, sources
from ._types import Array, ArrayLike, DTypeLike
from .backends import BackendName
from .grid import Boundary, Grid
from .poisson import Scheme as PoissonScheme
from .solver import Limiter, Simulation, SimulationDiverged, Source

__all__ = [
    "Array",
    "ArrayLike",
    "BackendName",
    "Boundary",
    "DTypeLike",
    "Grid",
    "Limiter",
    "PoissonScheme",
    "Simulation",
    "SimulationDiverged",
    "Source",
    "image",
    "palettes",
    "particles",
    "recipes",
    "scenes",
    "sources",
]
try:
    __version__ = version("vicflow")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"
