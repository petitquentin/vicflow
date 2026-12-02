"""Inputs for the benchmark: the initial condition of stripes.py, written the way vic2d reads it.

Usage: python gen_inputs.py N stripes.py  (writes temp.png and color.png)
"""

# ruff: noqa: E402, F821  (grid, color and density come from exec)

import sys

import numpy as np
import png

n = int(sys.argv[1])
src = open(sys.argv[2]).read().split("sim = Simulation(")[0]
sys.argv = ["stripes.py", str(n)]
exec(src)  # defines grid, color (3, n+1, n+1), density
# -tf: 16-bit grayscale, rho = -1 + 2 p / 65534
p = np.clip(np.rint((density + 1) / 2 * 65534), 0, 65535).astype(np.uint16)
with open("temp.png", "wb") as f:
    png.Writer(p.shape[0], p.shape[1], greyscale=True, bitdepth=16).write_array(
        f, np.flipud(p.T).ravel()
    )
# -cf: 16-bit RGB, c = p / 65535
from vicflow.image import write_image

write_image("color.png", color, bits=16)
print("inputs", grid.shape, "density", density.min(), density.max())
