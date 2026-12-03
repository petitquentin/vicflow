"""Comparison figure: performance of the three runs, and their fields after the last step.

Usage: python make_figure.py RESULTS_DIR FIGURE_DATA OUT.png
RESULTS_DIR holds run*/ (the logs of run.sh); FIGURE_DATA is compare.py's figure_data.npz.
Needs matplotlib (not a vicflow dependency): uv run --with matplotlib python make_figure.py ...
"""

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

results, figure_data, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

PROGRAMS = ["vic2d", "vicflow_cpu", "vicflow_gpu"]
LABELS = {"vic2d": "vic2d (C, OpenMP)", "vicflow_cpu": "vicflow CPU", "vicflow_gpu": "vicflow GPU"}
SERIES = {"vic2d": "#2a78d6", "vicflow_cpu": "#eb6834", "vicflow_gpu": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# diverging: blue - neutral gray - orange
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#1c5cab", "#8fb4e3", "#e9e8e4", "#f2a27f", "#b8461b"]
)


def measure(run: Path) -> dict:
    """Seconds per step, peak host RSS and peak GPU memory (GiB) of each program."""
    m = {}
    stat = np.loadtxt(run / "stat.dat")
    for p in PROGRAMS:
        time_log = (run / f"time_{p}.log").read_text()
        rss_kb = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", time_log)[1])
        gpu = np.loadtxt(run / f"gpu_{p}.csv", delimiter=",", ndmin=2)[:, 0]
        if p == "vic2d":
            step = stat[2:, 6].mean()  # stat.dat line k: step k + 1; skip the first two
            gpu_mib = 0.0
        else:
            log = (run / f"out_{p}.log").read_text()
            r = json.loads(log.split("RESULT ", 1)[1])
            step = r["step_s_mean"]
            gpu_mib = gpu.max() if p == "vicflow_gpu" else 0.0
        m[p] = {"step": step, "rss": rss_kb / 2**20, "gpu": gpu_mib / 1024}
    return m


runs = [measure(r) for r in sorted(results.glob("run*"))]
d = np.load(figure_data)

plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
    }
)
fig = plt.figure(figsize=(12, 11.2), facecolor="white")
grid = fig.add_gridspec(
    3, 4, height_ratios=[0.5, 1, 1], width_ratios=[1, 1, 1, 0.04], hspace=0.22, wspace=0.08, top=0.9
)

# --- performance: one measure per panel, never a shared axis ---
panels = [
    (
        "step",
        "Time per step (s, log scale)",
        True,
        lambda v: f"{v:.3g} s" if v >= 1 else f"{v * 1e3:.0f} ms",
    ),
    ("rss", "Peak host memory (GiB, max RSS)", False, lambda v: f"{v:.1f} GiB"),
    ("gpu", "Peak GPU memory (GiB, nvidia-smi)", False, lambda v: f"{v:.1f} GiB" if v else "none"),
]
for col, (key, title, log, fmt) in enumerate(panels):
    ax = fig.add_subplot(grid[0, col])
    ypos = np.arange(len(PROGRAMS))[::-1]
    for y, p in zip(ypos, PROGRAMS, strict=True):
        values = [r[p][key] for r in runs]
        mean = float(np.mean(values))
        if mean > 0:
            ax.barh(y, mean, height=0.55, color=SERIES[p], zorder=2)
            if len(values) > 1:
                ax.plot(values, [y] * len(values), "|", color=INK, ms=12, mew=1.2, zorder=3)
        right = max(values)
        ax.text(
            right * 1.3 if log else right + 0.15,
            y,
            fmt(mean),
            va="center",
            ha="left",
            color=INK,
            fontsize=9,
        )
    ax.set_yticks(ypos, [LABELS[p] for p in PROGRAMS] if col == 0 else [])
    ax.set_ylim(-0.6, len(PROGRAMS) - 0.4)
    if log:
        ax.set_xscale("log")
        ax.set_xlim(0.02, 3000)
    else:
        top = max(r[p][key] for r in runs for p in PROGRAMS)
        ax.set_xlim(0, top * 1.45 if top else 1)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

# --- fields: vorticity of the three, then color and the differences ---
ZOOM = 160  # cells: a window around vic2d's vorticity peak, at the center of the stored crop
full = d["vic2d_vort_crop"]
cx, cy = np.unravel_index(np.argmax(np.abs(full)), full.shape)
sx = int(np.clip(cx - ZOOM // 2, 0, full.shape[0] - ZOOM))
sy = int(np.clip(cy - ZOOM // 2, 0, full.shape[1] - ZOOM))
crop = {p: d[f"{p}_vort_crop"][sx : sx + ZOOM, sy : sy + ZOOM] for p in PROGRAMS}
lim = float(np.abs(crop["vic2d"]).max())
x0, y0 = d["crop_origin"] + np.array([sx, sy])
report = json.loads((figure_data.parent / "fields.json").read_text())

speedup = runs[0]["vic2d"]["step"] / np.mean([r["vicflow_gpu"]["step"] for r in runs])
fig.text(
    0.125,
    0.975,
    "vic2d vs vicflow, 4096² walled box with density and RGB color, 10 steps",
    fontsize=13,
    fontweight="bold",
    va="top",
)
n_runs = len(runs)
fig.text(
    0.125,
    0.952,
    f"One laptop (i9-13950HX, 32 threads; RTX 5000 Ada Laptop, 16 GB). Bars: mean of {n_runs} "
    f"run{'s' if n_runs > 1 else ''}, ticks: each run. Vorticity: "
    f"{ZOOM}² cells around its peak (x = {x0}–{x0 + ZOOM}, y = {y0}–{y0 + ZOOM}), after "
    f"{int(d['step'])} steps.",
    fontsize=9,
    color=MUTED,
    va="top",
)


def show(ax, f, cmap, vmin, vmax, title):
    im = ax.imshow(
        np.asarray(f).T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest"
    )
    ax.set_title(title, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)
    return im


for col, p in enumerate(PROGRAMS):
    ax = fig.add_subplot(grid[1, col])
    im = show(ax, crop[p], DIVERGING, -lim, lim, f"Vorticity, {LABELS[p]}")
cb = fig.colorbar(im, cax=fig.add_subplot(grid[1, 3]))
cb.outline.set_visible(False)
cb.ax.set_title("ω", fontsize=10)

ax = fig.add_subplot(grid[2, 0])
ax.imshow(
    np.clip(d["color_full"], 0, 1).transpose(2, 1, 0), origin="lower", interpolation="antialiased"
)
ax.set_title("Color, whole box (vicflow GPU)", loc="left")
ax.set_xticks([])
ax.set_yticks([])

diffs = [
    (
        crop["vicflow_gpu"] - crop["vic2d"],
        "Vorticity: vicflow GPU − vic2d",
        "vicflow_gpu-vic2d:vorticity",
    ),
    (
        crop["vicflow_gpu"] - crop["vicflow_cpu"],
        "Vorticity: vicflow GPU − CPU",
        "vicflow_gpu-vicflow_cpu:vorticity",
    ),
]
dlim = max(float(np.abs(f).max()) for f, _, _ in diffs)
for col, (f, title, key) in enumerate(diffs, start=1):
    ax = fig.add_subplot(grid[2, col])
    im = show(ax, f, DIVERGING, -dlim, dlim, title)
    r = report[key]
    ax.text(
        0.02,
        0.03,
        f"whole box: max |Δ| = {r['max_abs']:.2g} "
        f"({r['max_abs'] / r['max_abs_ref']:.2%} of max |ω|),\n"
        f"rms {r['rms']:.2g}; same color scale in both panels",
        transform=ax.transAxes,
        fontsize=8,
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
    )
cb = fig.colorbar(im, cax=fig.add_subplot(grid[2, 3]))
cb.outline.set_visible(False)
cb.ax.set_title("Δω", fontsize=10)

fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
print(f"wrote {out}; vic2d / vicflow GPU time per step: x{speedup:.0f}")
