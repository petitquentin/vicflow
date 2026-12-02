"""vicflow: 2D vortex-in-cell fluid simulation for generative art."""

from . import image
from .grid import Grid
from .poisson import Poisson
from .solver import Simulation

__all__ = ["Grid", "Poisson", "Simulation", "image"]
__version__ = "0.1.0"
