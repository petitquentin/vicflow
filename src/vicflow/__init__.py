"""vicflow: 2D vortex-in-cell fluid simulation for generative art."""

from .grid import Grid
from .poisson import PeriodicPoisson
from .solver import Simulation

__all__ = ["Grid", "PeriodicPoisson", "Simulation"]
__version__ = "0.1.0"
