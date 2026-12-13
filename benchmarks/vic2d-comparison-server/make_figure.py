"""Figure of the server benchmark: thread scaling, cost per step over a run, mean cost vs size.

Usage: uv run --with matplotlib python make_figure.py results/results.jsonl comparison.png
"""

import json
import statistics
import sys
from collections import defaultdict

import matplotlib.pyplot as plt

rows = [json.loads(line) for line in open(sys.argv[1])]
out = sys.argv[2]

SERIES = {  # fixed order; validated palette (colors carry identity, labels and markers too)
    "vic2d-omp": ("vic2d, MUDPACK parallel (default Linux build)", "#2a78d6", "o"),
    "vic2d-serialmud": ("vic2d, MUDPACK serial (as macOS builds)", "#1baf7a", "s"),
    "vicflow": ("vicflow CPU (PyTorch)", "#eb6834", "^"),
}
SHORT = {
    "vic2d-omp": "vic2d, MUDPACK parallel",
    "vic2d-serialmud": "vic2d, MUDPACK serial",
    "vicflow": "vicflow CPU",
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BEST = {"vic2d-omp": 16, "vic2d-serialmud": 48, "vicflow": 48}  # threads in stage E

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
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), facecolor="white")


def style(ax, title, xlabel, log=True):
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("seconds per step" + (" (log)" if log else ""))
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(
            plt.FuncFormatter(lambda v, _: f"{v:g}" if str(v)[0] in "2345" else "")
        )
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8)


# (a) thread scaling at 2048², stage B (one run of 12 steps per point)
ax = axes[0]
acc = defaultdict(dict)
for r in rows:
    if r["label"].startswith("B_") and r["prog"] in SERIES:
        acc[r["prog"]][r["threads"]] = r["step_median"]
for prog in SERIES:
    t = sorted(acc[prog])
    s = [acc[prog][k] for k in t]
    _, color, marker = SERIES[prog]
    ax.plot(t, s, color=color, marker=marker, markersize=6, linewidth=2, label=SERIES[prog][0])
    end_label(ax, t[-1], s[-1], SHORT[prog], {"vicflow": -7, "vic2d-serialmud": 7}.get(prog, 0))
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8, 16, 32, 48])
ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlim(right=48 * 6)
style(ax, "Thread scaling, 2048² (12 steps)", "threads (physical cores of one socket)")

# (b) cost of each step over one run at 4096², stage E, repetition 2
ax = axes[1]
for prog in SERIES:
    r = next(r for r in rows if r["label"] == f"E_{prog}_t{BEST[prog]}_n4096_r2")
    s = r["step_s"]
    _, color, marker = SERIES[prog]
    ax.plot(range(1, len(s) + 1), s, color=color, linewidth=1.6, marker=marker, markersize=3)
ax.set_xlim(0, 61)
ax.set_ylim(0, None)
style(ax, "Each step of one run, 4096² (16, 48, 48 threads)", "step", log=False)

# (c) mean cost per step vs size, stage E (median of runs; bar: range of runs); vic2d omp at
# its best thread count of stage E: 16, except 24 at 8192²
ax = axes[2]
for prog, t0 in BEST.items():
    _, color, marker = SERIES[prog]
    ns, med, lo, hi = [], [], [], []
    for n in (1024, 2048, 4096, 8192):
        v = [
            statistics.mean(r["step_s"][2:])
            for r in rows
            if r["label"].startswith("E_")
            and r["prog"] == prog
            and r["threads"] == (24 if prog == "vic2d-omp" and n == 8192 else t0)
            and r["n"] == n
        ]
        if not v:
            continue
        m = statistics.median(v)
        ns.append(n)
        med.append(m)
        lo.append(m - min(v))
        hi.append(max(v) - m)
    ax.errorbar(ns, med, yerr=[lo, hi], color=color, marker=marker, markersize=6, linewidth=2)
    dy = {"vic2d-serialmud": 0, "vic2d-omp": 5, "vicflow": -6}[prog]
    t = "16-24" if prog == "vic2d-omp" else t0
    end_label(ax, ns[-1], med[-1], f"{SHORT[prog]}, {t} thr.", dy)
ax.set_xscale("log", base=2)
ax.set_xticks([1024, 2048, 4096, 8192])
ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}²"))
ax.set_xlim(right=8192 * 9)
style(ax, "Mean over 30-100 steps", "grid size")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", fontsize=8.5)
fig.suptitle(
    "img19 recipe (walls, density, RGB), one socket of a 2 × 48-core Xeon Platinum 8568Y+,"
    " threads pinned",
    x=0.01,
    ha="left",
    fontsize=10,
)
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig(out, dpi=150)
print("wrote", out)
