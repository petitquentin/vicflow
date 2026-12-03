"""Compare the final fields of vic2d, vicflow CPU and vicflow GPU after the benchmark.

Run in the benchmark directory after ``SAVE=1 EVERY=<steps> VIC2D_EXTRA="-vprint -vscale 3
-tprint -16" ./run.sh <steps>``. Prints the differences as JSON (``fields.json``), writes
the vicflow fields as PNGs next to vic2d's (``vicflow_{cpu,gpu}/``) and a small
``figure_data.npz`` for ``make_figure.py``.

Usage: python compare.py STEP [VSCALE]
"""

import json
import sys
from pathlib import Path

import numpy as np
import png

from vicflow.image import read_color, write_image

step = int(sys.argv[1])
vscale = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
here = Path.cwd()


def read_vic2d_gray(path, vmin, vrange):
    """vic2d maps [vmin, vmin + vrange] to 0 .. 65534 (16 bit) or 0 .. 254 (8 bit)."""
    width, height, rows, info = png.Reader(filename=str(path)).read()
    top = 65534 if info["bitdepth"] == 16 else 254
    img = np.vstack([np.asarray(r, dtype=np.float64) for r in rows]).reshape(height, width)
    return vmin + vrange * np.flipud(img).T / top


tag = f"{step:06d}"
fields = {
    "vic2d": {
        "vorticity": read_vic2d_gray(here / "vic2d" / f"vort_{tag}.png", -vscale, 2 * vscale),
        "density": read_vic2d_gray(here / "vic2d" / f"temp_{tag}.png", -1.0, 2.0),
        "color": read_color(here / "vic2d" / f"out_{tag}.png"),
    }
}
for name in ("cpu", "gpu"):
    with np.load(here / f"final_{name}.npz") as f:
        fields[f"vicflow_{name}"] = {k: f[k].astype(np.float64) for k in f.files}
    out = here / f"vicflow_{name}"
    out.mkdir(exist_ok=True)
    g = fields[f"vicflow_{name}"]
    write_image(out / f"vort_{tag}.png", g["vorticity"], bits=16, vmin=-vscale, vmax=vscale)
    write_image(out / f"temp_{tag}.png", g["density"], bits=8, vmin=-1, vmax=1)
    write_image(out / f"out_{tag}.png", g["color"], bits=16)

# quantization of vic2d's images: half a level
quantum = {"vorticity": vscale / 65534, "density": 1 / 254, "color": 0.5 / 65535}
report = {"step": step, "vic2d_png_half_level": quantum}
for a, b in (("vicflow_cpu", "vic2d"), ("vicflow_gpu", "vic2d"), ("vicflow_gpu", "vicflow_cpu")):
    for k in ("vorticity", "density", "color"):
        d = fields[a][k] - fields[b][k]
        report[f"{a}-{b}:{k}"] = {
            "max_abs": float(np.abs(d).max()),
            "rms": float(np.sqrt(np.mean(d**2))),
            "max_abs_ref": float(np.abs(fields[b][k]).max()),
        }
for name, f in fields.items():
    report[f"{name}:max_abs_vorticity"] = float(np.abs(f["vorticity"]).max())
(here / "fields.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

# figure data: a full-resolution crop around vic2d's vorticity peak, and the whole field
# reduced 4x by max-abs pooling (keeps the thin vortex sheets visible)
w = fields["vic2d"]["vorticity"]
ix, iy = np.unravel_index(np.argmax(np.abs(w)), w.shape)
c = 384
x0 = int(np.clip(ix - c, 0, w.shape[0] - 2 * c))
y0 = int(np.clip(iy - c, 0, w.shape[1] - 2 * c))


def pool(f, k=4):
    n = (f.shape[-1] // k) * k
    f = f[..., :n, :n].reshape(*f.shape[:-2], n // k, k, n // k, k)
    i = np.abs(f).max(axis=(-3, -1), keepdims=True) == np.abs(f)
    return np.where(i, f, 0).sum(axis=(-3, -1)) / i.sum(axis=(-3, -1))


data = {"crop_origin": np.array([x0, y0]), "step": step}
for name, f in fields.items():
    data[f"{name}_vort_crop"] = f["vorticity"][x0 : x0 + 2 * c, y0 : y0 + 2 * c].astype(np.float32)
    data[f"{name}_color_crop"] = f["color"][:, x0 : x0 + 2 * c, y0 : y0 + 2 * c].astype(np.float32)
    data[f"{name}_vort_pooled"] = pool(f["vorticity"]).astype(np.float32)
data["color_full"] = fields["vicflow_gpu"]["color"][:, ::4, ::4].astype(np.float32)
np.savez_compressed(here / "figure_data.npz", **data)
