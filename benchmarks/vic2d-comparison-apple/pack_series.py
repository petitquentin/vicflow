"""Pack the per-run time series of $BENCH/runs into two compact CSV files for results/.

    memory.csv.gz  label, t_s (from the launch), footprint_gib, resident_gib
    power.csv.gz   label, t_s (from macmon's first sample), all_w, cpu_w, gpu_w, ram_w, sys_w,
                   s_active, p_active, gpu_active (whole chip, from macmon every 0.5 s)

Usage: python pack_series.py BENCH_RUNS_DIR OUT_DIR
"""

import csv
import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

runs, out = Path(sys.argv[1]), Path(sys.argv[2])
GIB = 2**30

with gzip.open(out / "memory.csv.gz", "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["label", "t_s", "footprint_gib", "resident_gib"])
    for d in sorted(runs.iterdir()):
        p = d / "memory.csv"
        if p.exists():
            for r in csv.DictReader(p.open()):
                w.writerow([d.name, r["t_s"], f"{int(r['footprint_b']) / GIB:.4f}",
                            f"{int(r['resident_b']) / GIB:.4f}"])  # fmt: skip

with gzip.open(out / "power.csv.gz", "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["label", "t_s", "all_w", "cpu_w", "gpu_w", "ram_w", "sys_w", "s_active",
                "p_active", "gpu_active"])  # fmt: skip
    for d in sorted(runs.iterdir()):
        p = d / "power.jsonl"
        if not p.exists():
            continue
        t0 = None
        for line in p.open():
            try:
                s = json.loads(line)
            except json.JSONDecodeError:  # a line cut when macmon was stopped
                continue
            t = datetime.fromisoformat(s["timestamp"]).timestamp()
            t0 = t if t0 is None else t0
            tiers = {c["label"]: c["active_ratio"] for c in s["cpu_tiers"]}
            w.writerow([d.name, f"{t - t0:.2f}"] + [f"{s[k]:.3f}" for k in
                       ("all_power", "cpu_power", "gpu_power", "ram_power", "sys_power")]
                       + [f"{tiers.get('S', 0):.3f}", f"{tiers.get('P', 0):.3f}",
                          f"{s['gpu_active_ratio']:.3f}"])  # fmt: skip
print("wrote", out / "memory.csv.gz", out / "power.csv.gz")
