"""Color palettes: ordered lists of colors to paint initial color fields.

A :class:`Palette` is a list of colors, given as hex strings (``"#1f2a5a"``)
or RGB triples in ``[0, 1]``. Calling it with positions ``t`` in ``[0, 1]``
interpolates between them, by default in Oklab (Björn Ottosson, 2020), where
equal steps look like equal changes of color and a gradient between two
saturated colors does not go through gray. Colors are sRGB values, the
values ``vicflow.image`` reads from and writes to PNG files.

Painting functions (``vicflow.scenes``) take a palette or the name of one of
the palettes listed by :func:`names`. Their colors go from the bottom (or the
left) of the domain, ``t = 0``, to the top (or the right), ``t = 1``.

:func:`colorize` paints a scalar field (density, vorticity, one color
channel) with a palette, to render a run that carries a single scalar
instead of three color channels.

This module is experimental: named palettes may still be adjusted between
minor versions, which changes the images made with them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, TypeAlias

import numpy as np

from vicflow.image import _as_numpy

Color: TypeAlias = str | Sequence[float]
Space = Literal["oklab", "srgb"]

# sRGB colors, from t = 0 (bottom) to t = 1 (top)
PALETTES: dict[str, tuple[Color, ...]] = {
    # dark and bright reds of thin buoyant stripes (Mark Stock's run19/run27 images)
    "ember": (
        (0.45, 0.30, 0.32),
        (0.16, 0.08, 0.08),
        (0.60, 0.06, 0.10),
        (0.85, 0.15, 0.18),
        (0.30, 0.08, 0.10),
        (0.55, 0.42, 0.36),
    ),
    # night blue, teal, cream, orange and crimson
    "dusk": (
        (0.06, 0.09, 0.25),
        (0.10, 0.35, 0.55),
        (0.35, 0.70, 0.75),
        (0.98, 0.85, 0.55),
        (0.95, 0.55, 0.30),
        (0.70, 0.20, 0.25),
    ),
    # deep reds, rust and sand, for thick strata
    "garnet": (
        (0.45, 0.30, 0.32),
        (0.20, 0.08, 0.08),
        (0.55, 0.05, 0.10),
        (0.90, 0.15, 0.20),
        (0.85, 0.30, 0.12),
        (0.40, 0.08, 0.14),
        (0.72, 0.45, 0.32),
    ),
    # marbling inks on paper: black, indigo, blue, paper, ochre, rust
    "ink": ("#15161d", "#23356b", "#5b7fa8", "#efe6d2", "#c99a3e", "#8e3b24"),
    # gray ink washes, from black to paper
    "sumi": ("#0e0e10", "#38383c", "#76736d", "#bdb7aa", "#f3efe4"),
    # abyss to foam
    "ocean": ("#03122b", "#0b3a5c", "#14708a", "#3fb0b0", "#a6e3d4", "#f2f7f2"),
    # soil, clay, sand and moss
    "earth": ("#2b1d14", "#5c3a21", "#8f6436", "#c49a5a", "#e3cf9f", "#6b7a4b"),
    # light, soft tints
    "pastel": ("#f7cfc8", "#f2a593", "#f1d58e", "#a9d8b8", "#93bfe3", "#bba3dd"),
    # bright colors separated by near-black, so that filaments glow
    "neon": ("#07060d", "#ff2d95", "#120a24", "#16f2d0", "#0b0a12", "#f9f871"),
}


def _parse(color: Color) -> np.ndarray:
    if isinstance(color, str):
        h = color.removeprefix("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) != 6:
            raise ValueError(f"expected a color like '#1f2a5a' or '#fa0', got {color!r}")
        try:
            return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)]) / 255.0
        except ValueError:
            raise ValueError(f"not a hex color: {color!r}") from None
    rgb = np.asarray(color, dtype=np.float64)
    if rgb.shape != (3,):
        raise ValueError(f"expected an RGB triple, got {color!r}")
    if not np.all((rgb >= 0) & (rgb <= 1)):
        raise ValueError(f"RGB values must be in [0, 1], got {color!r}")
    return rgb


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


_RGB_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_LMS_TO_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_LAB_TO_LMS = np.linalg.inv(_LMS_TO_LAB)
_LMS_TO_RGB = np.linalg.inv(_RGB_TO_LMS)


def srgb_to_oklab(rgb) -> np.ndarray:
    """Oklab ``(L, a, b)`` of sRGB colors; the last axis holds the 3 components."""
    lms = _srgb_to_linear(np.asarray(rgb, dtype=np.float64)) @ _RGB_TO_LMS.T
    return np.cbrt(lms) @ _LMS_TO_LAB.T


def oklab_to_srgb(lab) -> np.ndarray:
    """sRGB colors of Oklab ``(L, a, b)`` values, clipped to ``[0, 1]``."""
    lms = (np.asarray(lab, dtype=np.float64) @ _LAB_TO_LMS.T) ** 3
    return _linear_to_srgb(lms @ _LMS_TO_RGB.T)


class Palette:
    """An ordered list of colors, interpolated between them.

    ``colors`` are hex strings or RGB triples in ``[0, 1]``; ``space`` is
    where the interpolation happens: ``"oklab"`` (perceptually even) or
    ``"srgb"`` (straight lines between the sRGB values).

    ``palette(t)`` gives the color at positions ``t`` (clipped to
    ``[0, 1]``, the colors evenly spaced along it) as a color field of
    shape ``(3, *t.shape)``, the layout of ``Simulation.color``.
    """

    def __init__(
        self, colors: Sequence[Color], *, space: Space = "oklab", name: str | None = None
    ) -> None:
        if isinstance(colors, str) or len(colors) == 0:
            raise ValueError("a palette needs a list of at least one color")
        if space not in ("oklab", "srgb"):
            raise ValueError(f"space must be 'oklab' or 'srgb', got {space!r}")
        self._colors = np.array([_parse(c) for c in colors])
        self._colors.flags.writeable = False
        self.space = space
        self.name = name

    @property
    def colors(self) -> np.ndarray:
        """The colors, an array ``(len(self), 3)`` of RGB values in ``[0, 1]``."""
        return self._colors

    def __len__(self) -> int:
        return len(self._colors)

    def __repr__(self) -> str:
        label = repr(self.name) if self.name else "unnamed"
        return f"<Palette {label}, {len(self)} colors, {self.space}>"

    def __call__(self, t) -> np.ndarray:
        t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
        k = len(self._colors)
        if k == 1:
            rgb = np.broadcast_to(self._colors[0], (*t.shape, 3))
        else:
            s = t * (k - 1)
            i = np.minimum(s.astype(np.int64), k - 2)
            f = (s - i)[..., None]
            anchors = srgb_to_oklab(self._colors) if self.space == "oklab" else self._colors
            mixed = anchors[i] + f * (anchors[i + 1] - anchors[i])
            rgb = oklab_to_srgb(mixed) if self.space == "oklab" else mixed
        return np.ascontiguousarray(np.moveaxis(rgb, -1, 0))

    def sample(self, count: int) -> np.ndarray:
        """``count`` colors evenly spaced from the first to the last, ``(count, 3)``."""
        if count < 1:
            raise ValueError(f"count must be at least 1, got {count}")
        return self(np.linspace(0.0, 1.0, count)).T.copy()

    def reversed(self) -> Palette:
        """The same colors in the opposite order."""
        name = None if self.name is None else f"{self.name}_r"
        return Palette(self._colors[::-1], space=self.space, name=name)

    @classmethod
    def from_matplotlib(cls, cmap, count: int = 16) -> Palette:
        """``count`` colors sampled from a matplotlib colormap or its name.

        Needs matplotlib. The colors are interpolated in sRGB, like the
        colormap itself.
        """
        try:
            from matplotlib import colormaps
        except ImportError:
            raise ImportError("Palette.from_matplotlib needs matplotlib") from None
        cm = colormaps[cmap] if isinstance(cmap, str) else cmap
        rgb = np.asarray(cm(np.linspace(0.0, 1.0, count)))[:, :3]
        return cls(np.clip(rgb, 0.0, 1.0), space="srgb", name=getattr(cm, "name", None))


def names() -> list[str]:
    """The names of the built-in palettes."""
    return list(PALETTES)


def get(palette: str | Palette | Sequence[Color]) -> Palette:
    """A palette from its name, a list of colors, or a palette (returned as is).

    A name ending in ``_r`` gives the reversed palette.
    """
    if isinstance(palette, Palette):
        return palette
    if isinstance(palette, str):
        base = palette.removesuffix("_r")
        if base not in PALETTES:
            raise ValueError(f"unknown palette {palette!r}; built-in palettes: {names()}")
        p = Palette(PALETTES[base], name=base)
        return p.reversed() if palette.endswith("_r") else p
    return Palette(palette)


# colorize maps values through a table of at least this many colors, linearly
# interpolated: 8x faster than the exact Oklab blend at 4096^2, within 3e-6 of it
# on the built-in palettes (the largest error, near black, where sRGB is steepest)
_TABLE_SIZE = 4096


def colorize(
    field,
    palette: str | Palette | Sequence[Color],
    vmin: float | None = None,
    vmax: float | None = None,
) -> np.ndarray:
    """Paint a scalar field with a palette: an RGB color field ``(3, nx, ny)``.

    ``[vmin, vmax]`` maps to the palette's first and last colors; values
    outside are clipped. A bound left out is the field's minimum (or
    maximum), which changes from frame to frame: pass both to render a
    sequence (e.g. ``vmin=-1, vmax=1`` for a density, ``-w, w`` for a
    vorticity with a diverging palette). A constant field without bounds
    gets the middle color. Passing ``vmin > vmax`` reverses the palette.

    ``field`` is a NumPy array or a torch tensor (on any device), of any
    shape; the result has a leading axis of 3 channels, the layout of
    ``Simulation.color`` and of ``vicflow.image.write_image``. ``palette``
    is a palette, the name of a built-in one or a list of colors.

    The colors come from a table of the palette (at least 4096 entries,
    one on each of its colors) interpolated linearly, about 8 times faster
    than ``palette(t)`` on large fields. On the built-in palettes they are
    within 1e-5 of it, less than one level of a 16-bit image. A palette
    whose Oklab blend leaves the sRGB gamut is clipped there, with kinks
    the table rounds off: up to a few 1e-4, a tenth of an 8-bit level.
    """
    f = _as_numpy(field)
    if np.isnan(f).any():
        raise ValueError("the field has NaNs")
    lo = None if vmin is None else float(vmin)
    hi = None if vmax is None else float(vmax)
    # a bound left out comes from the field, on the right side of the other
    # one: a field entirely beyond the given bound gets the end color
    if lo is None:
        lo = float(f.min()) if hi is None else min(float(f.min()), hi)
    if hi is None:
        hi = float(f.max()) if vmin is None else max(float(f.max()), lo)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"the color range must be finite, got [{lo}, {hi}]")

    pal = get(palette)
    k = len(pal)
    if hi == lo:
        if vmin is not None and vmax is not None:
            raise ValueError("vmin and vmax must differ")
        # constant field, or entirely at or beyond the one bound given
        end = 0.5 if vmin is None and vmax is None else (0.0 if vmin is not None else 1.0)
        return np.ascontiguousarray(
            np.broadcast_to(pal(end)[:, None], (3, f.size)).reshape(3, *f.shape)
        )
    if k == 1:
        return np.ascontiguousarray(
            np.broadcast_to(pal.colors[0][:, None], (3, f.size)).reshape(3, *f.shape)
        )
    # table entries fall on every color of the palette, where its blend has kinks
    per_color = math.ceil(_TABLE_SIZE / (k - 1))
    size = (k - 1) * per_color + 1
    table = pal(np.linspace(0.0, 1.0, size))
    # in place where possible: the peak is about 7 times the field in float64
    # (t, i, a temporary, the 3 channels of the result), 9+ before
    t = np.empty(f.shape)  # an array even for a 0-d field, where subtract gives a scalar
    np.subtract(f, lo, out=t)
    t *= (size - 1) / (hi - lo)
    np.clip(t, 0.0, size - 1, out=t)
    i = t.astype(np.int64)
    np.minimum(i, size - 2, out=i)
    t -= i  # weight of the next table entry
    out = np.empty((3, *f.shape))
    tmp = np.empty(f.shape)
    for c in range(3):
        np.take(table[c], i, out=out[c, ...])  # [c, ...]: an array even when 0-d
        np.take(np.diff(table[c]), i, out=tmp)
        tmp *= t
        out[c, ...] += tmp
    return out
