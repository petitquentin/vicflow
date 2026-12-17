"""Compare the final fields of the scenario runs: every vicflow run against vic2d and against
vicflow's float64 NumPy run.

vic2d's fields come from its 16-bit images (run.py with SAVE_VIC2D=1 VSCALE=<v>), vicflow's
from final.npz (SAVE=1). Prints JSON and writes it to $BENCH/fields-<VIC2D_LABEL>.json.

Usage: python compare_fields.py VIC2D_LABEL STEP VSCALE REF_LABEL LABEL [LABEL ...]
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import png

from vicflow.image import read_color

bench = Path(os.environ.get("BENCH", Path.home() / "vic2d-bench-apple"))
vic2d_label, step, vscale, ref_label, *labels = sys.argv[1:]
step, vscale = int(step), float(vscale)


def read_vic2d_gray(path, vmin, vrange):
    """vic2d maps [vmin, vmin + vrange] to 0 .. 65534 (16 bit) or 0 .. 254 (8 bit)."""
    width, height, rows, info = png.Reader(filename=str(path)).read()
    top = 65534 if info["bitdepth"] == 16 else 254
    img = np.vstack([np.asarray(r, dtype=np.float64) for r in rows]).reshape(height, width)
    return vmin + vrange * np.flipud(img).T / top


tag = f"{step:06d}"
d = bench / "runs" / vic2d_label
fields = {
    "vic2d": {
        "vorticity": read_vic2d_gray(d / f"vort_{tag}.png", -vscale, 2 * vscale),
        "density": read_vic2d_gray(d / f"temp_{tag}.png", -1.0, 2.0),
        "color": read_color(d / f"out_{tag}.png"),
    }
}
for label in [ref_label, *labels]:
    with np.load(bench / "runs" / label / "final.npz") as f:
        fields[label] = {k: f[k].astype(np.float64) for k in f.files}
for k in ("vorticity", "density", "color"):  # vic2d's images clip to their range
    lo, hi = {"vorticity": (-vscale, vscale), "density": (-1, 1), "color": (0, 1)}[k]
    for name, f in fields.items():
        if name != "vic2d":
            f[f"{k}_clipped"] = np.clip(f[k], lo, hi)

quantum = {"vorticity": vscale / 65534, "density": 1 / 254, "color": 0.5 / 65535}
report = {"step": step, "vscale": vscale, "vic2d_png_half_level": quantum, "pairs": {}}
for a in [ref_label, *labels]:
    for b in ("vic2d", ref_label):
        if a == b:
            continue
        for k in ("vorticity", "density", "color"):
            x = fields[a][f"{k}_clipped" if b == "vic2d" else k]
            y = fields[b][k]
            e = x - y
            report["pairs"][f"{a} - {b}: {k}"] = {
                "max_abs": float(np.abs(e).max()),
                "rms": float(np.sqrt(np.mean(e**2))),
                "rms_ref": float(np.sqrt(np.mean(y**2))),
                "max_abs_ref": float(np.abs(y).max()),
                "correlation": float(np.corrcoef(x.ravel(), y.ravel())[0, 1]),
            }
report["max_abs_vorticity"] = {n: float(np.abs(f["vorticity"]).max()) for n, f in fields.items()}
report["vorticity_clipped_fraction_in_vic2d_image"] = {
    n: float(np.mean(np.abs(f["vorticity"]) > vscale)) for n, f in fields.items() if n != "vic2d"
}
(bench / f"fields-{vic2d_label}.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
