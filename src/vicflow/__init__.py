"""vicflow: 2D vortex-in-cell fluid simulation for generative art."""

from importlib.metadata import PackageNotFoundError, version

from . import image
from .grid import Grid
from .poisson import Poisson
from .solver import Simulation

__all__ = ["Grid", "Poisson", "Simulation", "image"]
try:
    __version__ = version("vicflow")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"
