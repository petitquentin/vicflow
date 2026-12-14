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

Without a ``grid``, the readers return one node per pixel. With
``grid=...`` they resample the image to the grid's nodes (:func:`resample`),
so a photo or a painting of any size can start a run; vic2d instead
requires the image to match its grid. vic2d grids have an extra node on
periodic axes (a copy of the first), so a vic2d image of an ``n``-cell
periodic axis has ``n + 1`` pixels: drop the last one (``f[:, :-1]``)
before using it on that axis.
"""

from __future__ import annotations

import sys
import warnings
from os import PathLike

import numpy as np
import png

from vicflow._types import ArrayLike
from vicflow.grid import Grid

__all__ = ["read_color", "read_image", "resample", "write_image"]

_PLANES = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}


def _as_numpy(field, float64: bool = True) -> np.ndarray:
    """A NumPy array of a field given as an array or a torch tensor on any device.

    With ``float64``, as float64 (copied only if needed); otherwise in its
    own type, except low-precision float tensors (bfloat16, which NumPy
    lacks, and float16), widened to float32.
    """
    if hasattr(field, "detach"):  # a torch tensor
        t = field.detach().cpu()
        if t.dtype.is_floating_point and t.element_size() < 4:
            t = t.float()
        field = t.numpy()
    return np.asarray(field, dtype=np.float64) if float64 else np.asarray(field)


def read_image(
    path: str | PathLike, *, vmin: float = 0.0, vmax: float = 1.0, grid: Grid | None = None
) -> np.ndarray:
    """All the channels of a PNG, as a float64 array ``(channels, nx, ny)``.

    The channels are those of the file: 1 (grayscale), 2 (grayscale and
    alpha), 3 (RGB) or 4 (RGBA); palette images are expanded to RGB(A). A
    grayscale image gives ``(1, nx, ny)``: take ``[0]`` for a scalar field.
    Values are mapped from ``0 .. 2^bits - 1`` to ``[vmin, vmax]``.
    With a ``grid``, the image is resampled to its nodes (:func:`resample`);
    otherwise there is one node per pixel.
    """
    with open(path, "rb") as file:  # pypng's Reader(filename=) never closes the file
        width, height, rows, info = png.Reader(file=file).asDirect()
        planes, bits = info["planes"], info["bitdepth"]
        # pixels kept in their integer type until the end: a float64 copy of a
        # 16000^2 RGB photo alone takes 6 GB
        img = np.empty((height, width * planes), dtype=np.uint16 if bits > 8 else np.uint8)
        for r, row in enumerate(rows):
            img[r] = row
    fields = np.flip(img.reshape(height, width, planes), 0).transpose(2, 1, 0)  # (c, x, y), y up
    # the mapping to [vmin, vmax] is affine and the resampling weights sum to 1:
    # resample first, on the smaller array when shrinking
    fields = np.array(fields, dtype=np.float64) if grid is None else resample(fields, grid)
    fields *= (vmax - vmin) / (2**bits - 1)
    fields += vmin
    return fields


def read_color(
    path: str | PathLike, *, vmin: float = 0.0, vmax: float = 1.0, grid: Grid | None = None
) -> np.ndarray:
    """An RGB color field ``(3, nx, ny)`` from a PNG, values in ``[vmin, vmax]``.

    Grayscale images give three equal channels; an alpha channel is ignored.
    With a ``grid``, the image is resampled to its nodes (:func:`resample`).
    """
    f = read_image(path, vmin=vmin, vmax=vmax, grid=grid)
    if len(f) in (2, 4):
        f = f[:-1]  # drop alpha
    return np.repeat(f, 3, axis=0) if len(f) == 1 else f


def resample(field: ArrayLike, grid: Grid) -> np.ndarray:
    """A field or an image resampled to the nodes of ``grid``.

    ``field`` is ``(sx, sy)`` or ``(channels, sx, sy)``, of any size; the
    result is ``grid.shape``, or ``(channels, *grid.shape)``. The field is
    taken to cover the whole domain with the grid's boundaries, and is
    stretched if its aspect ratio differs from the grid's (crop it first to
    keep its proportions):

    - on a periodic axis, the ``s`` samples are evenly spaced over one
      period, like the nodes: sample ``k`` sits at ``k / s`` of the
      period, and the field wraps around;
    - on a walled or open axis, the first and last samples sit on its ends.

    So a field already on the grid comes back unchanged (as a float64
    copy). vic2d images of a periodic axis repeat its first sample at the
    end: drop it before resampling (a warning says so when the field has one
    sample more than the nodes of a periodic axis). Each node takes a
    weighted mean of the samples around it, with tent-shaped weights as
    wide as the larger of the two spacings: linear interpolation when
    enlarging, and an average that smooths out details finer than the grid
    when shrinking, instead of aliasing them into moiré. The weights are
    positive, so the result stays within the range of the field (no
    ripples at sharp edges for the limiter to remove).
    """
    f = _as_numpy(field, float64=False)
    if f.ndim not in (2, 3) or 0 in f.shape:
        raise ValueError(f"expected (sx, sy) or (channels, sx, sy), got shape {f.shape}")
    if f.dtype.kind not in "biuf":
        raise ValueError(f"expected a numeric field, got dtype {f.dtype}")
    if f.dtype.kind == "f" and not np.isfinite(f).all():
        raise ValueError("the field has NaNs or infinities")
    resampled = False
    for axis, (n, wall) in enumerate(zip(grid.shape, grid.bounded, strict=True)):
        m = f.shape[f.ndim - 2 + axis]
        if not wall and m == n + 1:
            _warn_caller(
                f"resampling {m} samples to the {n} nodes of a periodic axis: if this is a "
                "vic2d image, its last sample repeats the first and should be dropped "
                "(read it without grid=, then resample(field[..., :-1, :], grid) along x, "
                "field[..., :-1] along y)"
            )
        if m != n:
            f = _resample_axis(f, f.ndim - 2 + axis, n, wall)
            resampled = True
    # always a new float64 array, even when the field was already on the grid
    return f if resampled else f.astype(np.float64)


def _warn_caller(message: str) -> None:
    """Warn, pointing at the first caller outside this module (the user's code)."""
    frame, level = sys._getframe(0), 1
    while frame is not None and frame.f_code.co_filename == __file__:
        frame, level = frame.f_back, level + 1
    warnings.warn(message, stacklevel=level)


def _resample_axis(f: np.ndarray, axis: int, n: int, wall: bool) -> np.ndarray:
    """Resample axis ``axis`` of ``f`` to ``n`` nodes (see :func:`resample`)."""
    m = f.shape[axis]
    # spacing of the samples, in samples per node
    ratio = (m - 1) / (n - 1) if wall else m / n
    width = max(ratio, 1.0)  # half-width of the tent, in samples
    pos = np.arange(n) * ratio  # node positions, in sample index units
    taps = int(np.ceil(2 * width)) + 1
    idx = np.floor(pos - width).astype(np.int64)[:, None] + 1 + np.arange(taps)
    w = np.maximum(0.0, 1.0 - np.abs(idx - pos[:, None]) / width)
    w /= w.sum(axis=1, keepdims=True)
    idx = np.clip(idx, 0, m - 1) if wall else idx % m
    shape = [1] * f.ndim
    shape[axis] = n
    out = np.zeros(f.shape[:axis] + (n,) + f.shape[axis + 1 :])
    tmp = np.empty_like(out)
    for k in range(taps):
        np.multiply(np.take(f, idx[:, k], axis=axis), w[:, k].reshape(shape), out=tmp)
        out += tmp
    return out


def write_image(
    path: str | PathLike,
    field: ArrayLike,
    *,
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
    f = _as_numpy(field)
    if f.ndim == 2:
        f = f[None]
    if f.ndim != 3 or len(f) not in _PLANES:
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
