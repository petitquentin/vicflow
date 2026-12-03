"""Generate the initial-condition PNGs for the vic2d reference cases.

Usage:  uv run --no-project --with numpy --with pypng python gen_inputs.py OUTDIR

Values are encoded so that vic2d's read_png (src/inout.c) decodes them as:
  16-bit grayscale:  v = vmin + vrange * p / 65534
  16-bit RGB (-cf):  v = p / 65535 per channel
with (vmin, vrange) = (-vscale, 2*vscale) for -vf and (-1, 2) for -tf.
Arrays are indexed [ix, iy] like the C code, with x = ix/(n-1), y = iy/(n-1)
and iy = 0 at the bottom of the image.
"""

import sys
from pathlib import Path

import numpy as np
import png

N = 257  # "-x 256 -y 256" means 257 nodes per side
VSCALE = 100.0  # every vorticity input is read with "-vscale 100"


def write_gray16(path, field, vmin, vrange):
    p = np.clip(np.rint((field - vmin) / vrange * 65534), 0, 65535).astype(np.uint16)
    rows = np.flipud(p.T)  # PNG rows go top-down
    with open(path, "wb") as f:
        png.Writer(rows.shape[1], rows.shape[0], greyscale=True, bitdepth=16).write(
            f, rows.tolist()
        )


def write_rgb16(path, rgb):
    p = np.clip(np.rint(rgb * 65535), 0, 65535).astype(np.uint16)  # (3, nx, ny)
    rows = np.flipud(p.transpose(2, 1, 0)).reshape(p.shape[2], -1)  # top-down, RGBRGB...
    with open(path, "wb") as f:
        png.Writer(p.shape[1], p.shape[2], greyscale=False, bitdepth=16).write(f, rows.tolist())


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    s = np.arange(N) / (N - 1)
    x, y = np.meshgrid(s, s, indexing="ij")

    # 1. Double shear layer, Minion & Brown (JCP 138, 1997), thick-layer variant
    #    (rho = 30; the disabled block in src/vic2d.c uses the thin rho = 80
    #    variant, which is under-resolved at 256^2)
    rho = 30.0
    w = 2 * np.pi * 0.05 * np.cos(2 * np.pi * (x + 0.25))
    top = rho / (0.5 * (np.exp(rho * (0.75 - y)) + np.exp(rho * (y - 0.75)))) ** 2
    bot = rho / (0.5 * (np.exp(rho * (0.25 - y)) + np.exp(rho * (y - 0.25)))) ** 2
    write_gray16(out / "shear_vort.png", np.where(y > 0.5, w + top, w - bot), -VSCALE, 2 * VSCALE)

    # 2. Elliptical vortex, Koumoutsakos (JCP 1997) type I
    #    (same formula as the disabled block in src/vic2d.c)
    r = np.sqrt((x - 0.5) ** 2 + 0.25 * (y - 0.5) ** 2) / 0.1
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        w = 20.0 * (1.0 - np.exp(-np.exp(1.0 / (r - 1.0)) * 2.56085 / r))
    w = np.where(r < 1.0, np.clip(np.nan_to_num(w, nan=20.0), 0.0, 20.0), 0.0)
    write_gray16(out / "ellipse_vort.png", w, -VSCALE, 2 * VSCALE)

    # 3. Rayleigh-Taylor: smooth density interface with a 4-wavelength perturbation;
    #    with vic2d's default gravity, the -1 fluid must sit on top to be unstable
    t = -np.tanh((y - 0.5 - 0.01 * np.cos(2 * np.pi * 4 * x)) / 0.01)
    write_gray16(out / "rti_temp.png", t, -1.0, 2.0)

    # 4. Color for the Rayleigh-Taylor case, smooth and within [0.1, 0.9] so that
    #    M4' overshoots are not clipped by the 16-bit output: red marks the two
    #    fluids, green is a periodic pattern, blue a blob on the interface
    red = 0.5 + 0.4 * np.tanh((y - 0.5) / 0.02)
    green = 0.5 + 0.35 * np.cos(2 * np.pi * 4 * x) * np.cos(2 * np.pi * 2 * y)
    blue = 0.1 + 0.8 * np.exp(-((x - 0.4) ** 2 + (y - 0.5) ** 2) / 0.01)
    write_rgb16(out / "rti_color.png", np.stack([red, green, blue]))

    print("wrote", ", ".join(sorted(p.name for p in out.glob("*.png"))))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
