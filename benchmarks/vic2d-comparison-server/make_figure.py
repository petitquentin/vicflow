"""Figure of the server benchmark: thread scaling at 2048² and 4096², time per step vs size.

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
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def medians(n, stages):
    """{prog: {threads: median s/step}} over the runs of the given stages at size n."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["n"] == n and r["label"][:2] in stages and r["prog"] in SERIES:
            acc[r["prog"]][r["threads"]].append(r["step_median"])
    return {p: {t: statistics.median(v) for t, v in sorted(d.items())} for p, d in acc.items()}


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
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), facecolor="white")


def style(ax, title, xlabel):
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("seconds per step (log)")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(
        plt.FuncFormatter(lambda v, _: f"{v:g}" if str(v)[0] in "2345" else "")
    )
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


SHORT = {
    "vic2d-omp": "vic2d, MUDPACK parallel",
    "vic2d-serialmud": "vic2d, MUDPACK serial",
    "vicflow": "vicflow CPU",
}
# vertical offsets (points) of the end labels, where two lines end at the same value
NUDGE = {(2048, "vicflow"): -7, (2048, "vic2d-serialmud"): 7}
for ax, n, stages in ((axes[0], 2048, ("B_",)), (axes[1], 4096, ("C_", "D_"))):
    by_prog = medians(n, stages)
    for prog in SERIES:
        by_t = by_prog[prog]
        label, color, marker = SERIES[prog]
        t, s = list(by_t), list(by_t.values())
        ax.plot(t, s, color=color, marker=marker, markersize=6, linewidth=2, label=label)
        ax.annotate(
            SHORT[prog],
            (t[-1], s[-1]),
            xytext=(6, NUDGE.get((n, prog), 0)),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 48] if n == 2048 else [8, 16, 32, 48])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    style(ax, f"Thread scaling, {n}²", "threads (physical cores of one socket)")
    ax.set_xlim(right=ax.get_xlim()[1] * 2.2)

ax = axes[2]
best = {"vic2d-omp": 16, "vic2d-serialmud": 48, "vicflow": 48}
for prog, t in best.items():
    label, color, marker = SERIES[prog]
    ns, med, lo, hi = [], [], [], []
    for n in (1024, 2048, 4096, 8192):
        v = [
            r["step_median"]
            for r in rows
            if r["label"].startswith("C_")
            and r["prog"] == prog
            and r["threads"] == t
            and r["n"] == n
        ]
        ns.append(n)
        med.append(statistics.median(v))
        lo.append(statistics.median(v) - min(v))
        hi.append(max(v) - statistics.median(v))
    ax.errorbar(
        ns, med, yerr=[lo, hi], color=color, marker=marker, markersize=6, linewidth=2, capsize=0
    )
    ax.annotate(
        f"{SHORT[prog]}, {t} thr.",
        (ns[-1], med[-1]),
        xytext=(6, {"vic2d-serialmud": 4, "vic2d-omp": 0, "vicflow": -6}[prog]),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=INK,
    )
ax.set_xscale("log", base=2)
ax.set_xticks([1024, 2048, 4096, 8192])
ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}²"))
style(ax, "Each at its best thread count (5 runs)", "grid size")
ax.set_xlim(right=ax.get_xlim()[1] * 3.2)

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
