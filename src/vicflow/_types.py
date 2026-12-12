"""Type aliases of the public API (for annotations; they do not check anything)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Union

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:  # torch is optional
    import torch

#: An array of a simulation: a NumPy array, or a torch tensor on the simulation's device.
Array = Union[np.ndarray, "torch.Tensor"]
#: Anything that converts to an array: NumPy arrays, torch tensors (on any device), nested lists.
ArrayLike = Union[npt.ArrayLike, "torch.Tensor"]
#: A dtype given to a simulation: ``np.float32``, ``"float32"``, ``torch.float32``...
DTypeLike = Union[npt.DTypeLike, "torch.dtype"]
