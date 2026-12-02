"""PNG images to and from fields.

Fields are indexed ``[ix, iy]`` with y upwards; images are stored row by row
from the top. Pixel column ``i``, row ``r`` of an image of height ``ny`` is
node ``(i, ny - 1 - r)``: the image looks like the field plotted with y up,
as in vic2d. A color field has shape ``(channels, nx, ny)``.

Pixel values ``0 .. 2^bits - 1`` map linearly to ``[vmin, vmax]``, by default
``[0, 1]``. This is vic2d's convention for color images (``-cf``, and the
``out_*.png`` it writes), except that vic2d writes 8-bit images with a
factor 256 instead of 255: its 8-bit outputs read back about 0.4 % too
bright. Its grayscale images (vorticity, density) use other scales.

The image must have one pixel per node; vic2d grids have an extra node on
periodic axes (a copy of the first), so a vic2d image of an ``n``-cell
periodic axis has ``n + 1`` pixels: drop the last one (``f[:, :-1]``).
"""

from __future__ import annotations

from os import PathLike

import numpy as np
import png

PLANES = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}


def read_image(path: str | PathLike, vmin: float = 0.0, vmax: float = 1.0) -> np.ndarray:
    """All the channels of a PNG, as a float64 array ``(channels, nx, ny)``.

    The channels are those of the file: 1 (grayscale), 2 (grayscale and
    alpha), 3 (RGB) or 4 (RGBA); palette images are expanded to RGB(A).
    Values are mapped from ``0 .. 2^bits - 1`` to ``[vmin, vmax]``.
    """
    width, height, rows, info = png.Reader(filename=str(path)).asDirect()
    planes, bits = info["planes"], info["bitdepth"]
    img = np.vstack([np.asarray(r, dtype=np.float64) for r in rows])
    img = img.reshape(height, width, planes)
    fields = np.flip(img, 0).transpose(2, 1, 0)  # (channels, x, y), y up
    return vmin + (vmax - vmin) * fields / (2**bits - 1)


def read_color(path: str | PathLike, vmin: float = 0.0, vmax: float = 1.0) -> np.ndarray:
    """An RGB color field ``(3, nx, ny)`` from a PNG, values in ``[vmin, vmax]``.

    Grayscale images give three equal channels; an alpha channel is ignored.
    """
    f = read_image(path, vmin, vmax)
    if len(f) in (2, 4):
        f = f[:-1]  # drop alpha
    return np.repeat(f, 3, axis=0) if len(f) == 1 else f


def write_image(
    path: str | PathLike,
    field,
    bits: int = 8,
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> None:
    """Write a field to a PNG of 8 or 16 bits per channel.

    ``field`` is ``(nx, ny)`` (grayscale) or ``(channels, nx, ny)`` with 1 to
    4 channels (gray, gray and alpha, RGB, RGBA). NumPy arrays and torch
    tensors (on any device) are accepted. ``[vmin, vmax]`` maps to
    ``0 .. 2^bits - 1``; values outside are clipped, NaNs raise an error.
    """
    if bits not in (8, 16):
        raise ValueError(f"bits must be 8 or 16, got {bits}")
    if vmax == vmin:
        raise ValueError("vmin and vmax must differ")
    if hasattr(field, "detach"):  # a torch tensor
        field = field.detach().cpu().float().numpy()  # float: numpy has no bfloat16
    f = np.asarray(field, dtype=np.float64)
    if f.ndim == 2:
        f = f[None]
    if f.ndim != 3 or len(f) not in PLANES:
        raise ValueError(f"expected (nx, ny) or (1 to 4, nx, ny), got shape {np.shape(field)}")
    if np.isnan(f).any():
        raise ValueError("the field has NaNs")
    top = 2**bits - 1
    p = np.rint(np.clip((f - vmin) / (vmax - vmin), 0, 1) * top)
    channels, nx, ny = p.shape
    rows = np.flip(p.transpose(2, 1, 0), 0)  # (y from the top, x, channels)
    rows = rows.astype(np.uint16 if bits == 16 else np.uint8).reshape(ny, nx * channels)
    writer = png.Writer(nx, ny, greyscale=channels < 3, alpha=channels in (2, 4), bitdepth=bits)
    with open(path, "wb") as out:
        writer.write_array(out, rows.ravel())
