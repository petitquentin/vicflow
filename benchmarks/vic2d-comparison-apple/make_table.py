"""Markdown tables (and a CSV) from results.jsonl, the only input.

Usage: python make_table.py results.jsonl [out.csv]

Labels are <phase>-<config>[-r<k>]; repetitions of a config are summarized by their median
(and range). Energy and power are whole-chip values from macmon (``all_power``: CPU, GPU,
memory) minus the mean idle power of the same phase, over the step loop only; "system" uses
macmon's ``sys_power`` (the whole computer) the same way.
"""

import csv
import json
import re
import statistics as st
import sys
from collections import defaultdict

NAMES = {
    "ser": "vic2d (macOS build: clang, MUDPACK serial)",
    "gnuser": "vic2d (gcc, MUDPACK serial)",
    "gnuomp": "vic2d (gcc, MUDPACK OpenMP, as on Linux)",
    "cpu": "vicflow, PyTorch CPU, float32",
    "np64": "vicflow, NumPy, float64",
    "np32": "vicflow, NumPy, float32",
    "mps": "vicflow, GPU (MPS + Metal kernel)",
    "mpspt": "vicflow, GPU (MPS, pure PyTorch)",
    "mpsdef": "vicflow, GPU, vicflow's defaults (order 2, limiter)",
}

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
idle = defaultdict(list)
for r in rows:
    if r["prog"] == "idle":
        idle[r["label"].split("-")[0]].append(r)
idle_w = {p: st.mean(x["all_power_w"] for x in v) for p, v in idle.items()}
idle_sys_w = {p: st.mean(x["sys_power_w"] for x in v) for p, v in idle.items()}


def key(label):
    """(phase, config, threads) from p3-ser-t6-r2 / p3-mps-r1 / p4-cpu-t18-n8192."""
    m = re.match(r"(p\d)-([a-z0-9]+?)(?:-t(\d+))?(?:-n(\d+))?(?:-r\d+)?$", label)
    return (m[1], m[2], int(m[3]) if m[3] else None, int(m[4]) if m[4] else None) if m else None


groups = defaultdict(list)
for r in rows:
    k = key(r["label"])
    if r["prog"] != "idle" and k and k[0] != "p1" and r.get("returncode") == 0 and r.get("step_s"):
        groups[k].append(r)


def summary(rs):
    ph = key(rs[0]["label"])[0]
    s = {
        "runs": len(rs),
        "n": rs[0]["n"],
        "steps": rs[0]["steps"],
        "wall": st.median(r["wall_s"] for r in rs),
        "wall_min": min(r["wall_s"] for r in rs),
        "wall_max": max(r["wall_s"] for r in rs),
        "init": st.median(r["init_s"] for r in rs),
        "step": st.median(r["step_mean"] for r in rs),
        "p5": st.median(r["step_p5"] for r in rs),
        "p95": st.median(r["step_p95"] for r in rs),
        "fp_peak": st.median(r["footprint_peak_gib"] for r in rs),
        "fp_mean": st.median(r["footprint_mean_gib"] for r in rs),
        "rss_peak": st.median(r["rss_peak_gib"] for r in rs),
        "cpu_pct": st.median(100 * (r["user_s"] + r["sys_s"]) / r["wall_s"] for r in rs),
        "max_speed": st.median(r["max_speed"] for r in rs),
        "gpu_driver_peak": rs[0].get("gpu_driver_peak_gib"),
    }
    loops = [r for r in rs if r.get("loop_all_power_w") is not None]
    if loops and ph in idle_w:
        s["w"] = st.median(r["loop_all_power_w"] - idle_w[ph] for r in loops)
        s["w_sys"] = st.median(r["loop_sys_power_w"] - idle_sys_w[ph] for r in loops)
        s["j_step"] = st.median(
            (r["loop_all_power_w"] - idle_w[ph]) * sum(r["step_s"]) / len(r["step_s"])
            for r in loops
        )
        s["kj"] = s["j_step"] * s["steps"] / 1e3
        s["temp"] = max(r.get("cpu_temp_max", 0) for r in loops)
    return s


def fmt_t(sec):
    return (
        f"{sec:.0f} s"
        if sec < 120
        else f"{sec / 60:.1f} min"
        if sec < 7200
        else f"{sec / 3600:.2f} h"
    )


def name(cfg, t):
    return NAMES.get(cfg, cfg) + (f", {t} thread{'s' if t > 1 else ''}" if t else "")


summ = {k: summary(v) for k, v in groups.items()}
out_csv = []

# Phase 3: the scenario
p3 = {k: v for k, v in summ.items() if k[0] == "p3"}
if p3:
    ref = summ.get(("p3", "ser", 1, None))
    print("## Scenario: 4096², 164 steps (t = 2)\n")
    print(
        "| Configuration | Runs | Time to solution [range] | Init | s/step mean [p5-p95] "
        "| Speed-up vs vic2d 1 thread | Peak memory | Mean memory | Power above idle "
        "| Energy above idle | max \\|u\\| |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k, s in sorted(p3.items(), key=lambda kv: -kv[1]["wall"]):
        sp = ref["wall"] / s["wall"] if ref else float("nan")
        e = f"{s['w']:.1f} W | {s['kj']:.2f} kJ ({s['j_step']:.1f} J/step)" if "w" in s else "| "
        print(
            f"| {name(k[1], k[2])} | {s['runs']} | {fmt_t(s['wall'])} "
            f"[{fmt_t(s['wall_min'])}-{fmt_t(s['wall_max'])}] | {s['init']:.1f} s "
            f"| {s['step']:.3f} [{s['p5']:.3f}-{s['p95']:.3f}] | {sp:.1f}× "
            f"| {s['fp_peak']:.2f} GiB | {s['fp_mean']:.2f} GiB | {e} | {s['max_speed']:.4f} |"
        )
    print()

# Phase 2: thread scaling
p2 = {k: v for k, v in summ.items() if k[0] == "p2"}
if p2:
    cfgs = sorted({k[1] for k in p2})
    threads = sorted({k[2] for k in p2})
    print("## Thread scaling: 4096², 20 steps, s/step (median of steps 3-20)\n")
    print("| Threads | " + " | ".join(NAMES.get(c, c) for c in cfgs) + " |")
    print("|---|" + "---|" * len(cfgs))
    for t in threads:
        cells = []
        for c in cfgs:
            s = p2.get(("p2", c, t, None))
            one = p2.get(("p2", c, 1, None))
            if s and one:
                eff = one["step"] / s["step"] / t
                cells.append(f"{s['step']:.2f} ({100 * eff:.0f} %, {s['cpu_pct']:.0f} % CPU)")
            else:
                cells.append("")
        print(f"| {t} | " + " | ".join(cells) + " |")
    print("\nIn brackets: parallel efficiency against 1 thread, CPU use (user + sys / wall).\n")

# Phase 4: sizes
p4 = {k: v for k, v in summ.items() if k[0] == "p4"}
if p4:
    print("## Grid sizes: s/step, peak memory\n")
    sizes = sorted({k[3] for k in p4})
    cfgs = sorted({(k[1], k[2]) for k in p4})
    print("| Configuration | " + " | ".join(f"{n}²" for n in sizes) + " |")
    print("|---|" + "---|" * len(sizes))
    for c, t in cfgs:
        cells = []
        for n in sizes:
            s = p4.get(("p4", c, t, n))
            cells.append(f"{s['step']:.3g} s, {s['fp_peak']:.2f} GiB" if s else "")
        print(f"| {name(c, t)} | " + " | ".join(cells) + " |")
    print()

for k, s in sorted(summ.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or 0, kv[0][3] or 0)):
    out_csv.append({"phase": k[0], "config": k[1], "threads": k[2], "size": k[3], **s})
if len(sys.argv) > 2 and out_csv:
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({c for r in out_csv for c in r}))
        w.writeheader()
        w.writerows(out_csv)
