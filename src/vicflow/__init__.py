"""vicflow: 2D vortex-in-cell fluid simulation for generative art."""

from importlib.metadata import PackageNotFoundError, version

from . import image, palettes, recipes, scenes, sources
from .grid import Grid
from .solver import Simulation, SimulationDiverged

__all__ = [
    "Grid",
    "Simulation",
    "SimulationDiverged",
    "image",
    "palettes",
    "recipes",
    "scenes",
    "sources",
]
try:
    __version__ = version("vicflow")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"
