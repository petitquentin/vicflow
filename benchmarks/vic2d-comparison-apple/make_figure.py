"""Figure of the Apple M5 Max benchmark, from results.jsonl only.

Panels: thread scaling at 4096²; time to solution of the scenario; memory of the
scenario (mean and peak physical footprint); cost per step against the grid size.

Usage: uv run --with matplotlib python make_figure.py results/results.jsonl comparison.png
"""

import json
import re
import statistics as st
import sys
from collections import defaultdict

import matplotlib.pyplot as plt

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
out = sys.argv[2]

# fixed order, validated palette (light surface); every line is also labelled directly
SERIES = {
    "ser": ("vic2d (macOS build, MUDPACK serial)", "#257de0", "o"),
    "cpu": ("vicflow CPU (PyTorch)", "#f47230", "^"),
    "gnuomp": ("vic2d, MUDPACK OpenMP (Linux-style)", "#00b894", "s"),
    "mps": ("vicflow GPU (Metal)", "#6a4ce2", "D"),
}
BAR = "#257de0"  # one series per bar chart: one color
INK, MUTED, GRID = "#191919", "#666666", "#e4e3df"
NAMES = {
    "ser": "vic2d, macOS build",
    "gnuser": "vic2d, gcc build",
    "gnuomp": "vic2d, MUDPACK OpenMP",
    "cpu": "vicflow CPU",
    "np64": "vicflow NumPy float64",
    "np32": "vicflow NumPy float32",
    "mps": "vicflow GPU (Metal)",
    "mpspt": "vicflow GPU (pure PyTorch)",
    "mpsdef": "vicflow GPU, defaults",
}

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


def key(label):
    m = re.match(r"(p\d)-([a-z0-9]+?)(?:-t(\d+))?(?:-n(\d+))?(?:-r\d+)?$", label)
    return (m[1], m[2], int(m[3]) if m[3] else None, int(m[4]) if m[4] else None) if m else None


groups = defaultdict(list)
for r in rows:
    k = key(r["label"])
    if r["prog"] != "idle" and k and r.get("returncode") == 0 and r.get("step_mean"):
        groups[k].append(r)


def med(k, field):
    return st.median(r[field] for r in groups[k])


def logy(ax, axis="y"):
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}" if f"{v:g}"[0] in "235" else ""))


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), facecolor="white")

# 1. thread scaling at 4096²
ax = axes[0]
for cfg in ("ser", "gnuomp", "cpu"):
    pts = sorted((k[2], med(k, "step_mean")) for k in groups if k[:2] == ("p2", cfg))
    if not pts:
        continue
    label, color, marker = SERIES[cfg]
    ax.plot(*zip(*pts, strict=True), color=color, marker=marker, markersize=5, linewidth=2)
    ax.annotate(
        label.split(" (")[0] if cfg != "ser" else "vic2d",
        pts[-1],
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
    )
gpu = [k for k in groups if k[:2] == ("p3", "mps")]
if gpu:
    y = med(gpu[0], "step_mean")
    ax.axhline(y, color=SERIES["mps"][1], linewidth=2, linestyle=(0, (4, 2)))
    ax.annotate("vicflow GPU", (1, y), xytext=(0, 4), textcoords="offset points", fontsize=8)
logy(ax)
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 6, 8, 12, 18], ["1", "2", "4", "6", "8", "12", "18"])
ax.xaxis.set_minor_locator(plt.NullLocator())
style(
    ax, "Thread scaling, 4096²", "CPU threads (6 Super + 12 Performance cores)", "s per step (log)"
)
ax.set_xlim(0.85, 60)

# 2 and 3: the scenario
p3 = sorted((k for k in groups if k[0] == "p3"), key=lambda k: -med(k, "wall_s"))


def bar_label(k):
    return NAMES.get(k[1], k[1]) + (f", {k[2]} thr." if k[2] else "")


if p3:
    ax = axes[1]
    ys = range(len(p3))
    walls = [med(k, "wall_s") for k in p3]
    ax.barh(ys, walls, color=BAR, height=0.7)
    for y, w in zip(ys, walls, strict=True):
        txt = f"{w:.0f} s" if w < 120 else f"{w / 60:.1f} min"
        ax.annotate(txt, (w, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(list(ys), [bar_label(k) for k in p3])
    ax.set_xscale("log")
    ax.set_xticks([10, 60, 300, 1200, 3600], ["10 s", "1 min", "5 min", "20 min", "1 h"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    style(ax, "Scenario: 4096², 164 steps (t = 2)", "time to solution (log)", "")
    ax.grid(False, axis="y")

    ax = axes[2]
    means = [med(k, "footprint_mean_gib") for k in p3]
    peaks = [med(k, "footprint_peak_gib") for k in p3]
    ax.barh(ys, means, color=BAR, height=0.7, label="mean")
    ax.scatter(peaks, ys, marker="|", s=160, color=INK, linewidths=2, zorder=3, label="peak")
    for y, p in zip(ys, peaks, strict=True):
        ax.annotate(f"{p:.1f}", (p, y), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=8)  # fmt: skip
    ax.set_yticks(list(ys), [""] * len(p3))
    style(ax, "Memory of the scenario", "physical footprint, GiB (bar: mean, tick: peak)", "")
    ax.grid(False, axis="y")

# 4. sizes
ax = axes[3]
for cfg in ("ser", "cpu", "mps"):
    best = defaultdict(lambda: None)
    for k in groups:
        if k[0] == "p4" and k[1] == cfg and (k[2] or 0) != 1:
            best[k[3]] = med(k, "step_mean")
    pts = sorted(best.items())
    if not pts:
        continue
    label, color, marker = SERIES[cfg]
    ax.plot(*zip(*pts, strict=True), color=color, marker=marker, markersize=5, linewidth=2)
    ax.annotate(label.split(" (")[0], pts[-1], xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8)  # fmt: skip
logy(ax)
ax.set_xscale("log", base=2)
ax.set_xticks([1024, 2048, 4096, 8192, 16384], ["1k²", "2k²", "4k²", "8k²", "16k²"])
ax.xaxis.set_minor_locator(plt.NullLocator())
ax.set_xlim(800, 50000)
style(ax, "Grid size (best CPU settings)", "grid (k = 1024)", "s per step (log)")

fig.tight_layout()
fig.savefig(out, dpi=150)
print("wrote", out)
