"""Run one benchmark case on macOS and append one JSON line to $BENCH/results.jsonl.

Usage:
    python3 run.py LABEL PROG N STEPS THREADS [-- extra args for bench_vicflow.py]
    python3 run.py --idle SECONDS LABEL

PROG is vic2d-<build> (a directory $BENCH/build-<build>, see build_vic2d_macos.sh) or
vicflow. $BENCH holds the builds, the inputs n<N>/{temp,color}.png and runs/<LABEL>/.
$VICFLOW_PY is a Python with vicflow and torch. SAVE=1 keeps vicflow's final fields (saved
after the timed loop), SAVE_VIC2D=1 vic2d's (written by its last step: not for timing).

The program runs under ``/usr/bin/time -l`` (peak RSS, peak memory footprint, CPU times,
context switches, instructions, cycles). Meanwhile this script samples the program's
physical memory footprint every 0.25 s (``proc_pid_rusage``, which also gives its CPU
energy) and records ``macmon pipe`` (whole-machine power, clusters, temperatures) every
0.5 s. Standard library only: runs with the system python3.
"""

import ctypes
import json
import os
import re
import shutil
import statistics as st
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = Path(os.environ.get("BENCH", Path.home() / "vic2d-bench-apple"))
MACMON = shutil.which("macmon") or "/opt/homebrew/bin/macmon"
GIB = 2**30

# rusage_info_v6 read as 64 uint64 after the 16-byte uuid (indices from <sys/resource.h>)
_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
RI_RESIDENT, RI_FOOTPRINT, RI_LIFETIME_MAX_FOOTPRINT, RI_ENERGY_NJ = 6, 7, 28, 40
RI_USER, RI_SYSTEM, RI_USER_P, RI_SYSTEM_P = 0, 1, 36, 37  # CPU time, all cores / "p" cores


class _RUsage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("v", ctypes.c_uint64 * 64)]


def rusage(pid):
    r = _RUsage()
    if _libc.proc_pid_rusage(pid, 6, ctypes.byref(r)) != 0:
        return None
    return r.v


def child_of(pid, timeout=10.0):
    """The PID of the program started by /usr/bin/time."""
    end = time.time() + timeout
    while time.time() < end:
        out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout
        if out.split():
            return int(out.split()[0])
        time.sleep(0.01)
    return None


def busy_processes(exclude=()):
    """Other processes using more than 20 % of a core: a sign of a disturbed run."""
    out = subprocess.run(["ps", "-Ao", "pid=,pcpu=,rss=,comm="], capture_output=True, text=True)
    busy = []
    for line in out.stdout.splitlines():
        pid, pc, rss, comm = line.split(None, 3)
        pc = float(pc.replace(",", "."))
        if pc > 20 and "macmon" not in comm and int(pid) not in exclude:
            busy.append({"pcpu": pc, "rss_mib": int(rss) // 1024, "comm": Path(comm).name})
    return busy


def wait_until_quiet(max_wait=6 * 3600):
    """Wait while another process uses more than half a core (checked over 5 s)."""
    t = time.time()
    while time.time() - t < max_wait:
        a = [b for b in busy_processes() if b["pcpu"] > 50]
        time.sleep(5)
        b = [b for b in busy_processes() if b["pcpu"] > 50]
        if not a and not b:
            return time.time() - t
        print(f"waiting: busy {b or a}", flush=True)
        time.sleep(55)
    return time.time() - t


def start_macmon(path):
    f = open(path, "w")
    return subprocess.Popen([MACMON, "pipe", "-i", "500"], stdout=f, stderr=subprocess.DEVNULL), f


def power_summary(path, t0, t1):
    """Mean whole-machine power and energy between t0 and t1 (epoch seconds)."""
    keys = ["cpu_power", "gpu_power", "ram_power", "gpu_ram_power", "all_power", "sys_power"]
    rows = []
    for line in open(path):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts = datetime.fromisoformat(d["timestamp"]).timestamp()  # UTC, with offset
        if t0 <= ts <= t1:
            rows.append(d)
    if not rows:
        return {}
    out = {f"{k}_w": st.mean(r[k] or 0 for r in rows) for k in keys}
    out |= {f"{k.replace('_power', '')}_energy_j": out[f"{k}_w"] * (t1 - t0) for k in keys}
    out["power_samples"] = len(rows)
    out["cpu_temp_max"] = max(r["temp"]["cpu_temp_avg"] for r in rows)
    out["gpu_temp_max"] = max(r["temp"]["gpu_temp_avg"] for r in rows)
    out["gpu_active_mean"] = st.mean(r["gpu_active_ratio"] for r in rows)
    for tier in rows[0]["cpu_tiers"]:
        lab = tier["label"]
        sel = [t for r in rows for t in r["cpu_tiers"] if t["label"] == lab]
        out[f"cluster_{lab}_active_mean"] = st.mean(t["active_ratio"] for t in sel)
        out[f"cluster_{lab}_freq_mhz_mean"] = st.mean(t["freq_mhz"] for t in sel)
    out["swap_used_gib_max"] = max(r["memory"]["swap_usage"] for r in rows) / GIB
    return out


def parse_time_l(text):
    """Fields of macOS /usr/bin/time -l."""
    out = {}
    m = re.search(r"([\d.,]+) real\s+([\d.,]+) user\s+([\d.,]+) sys", text)  # any locale
    if m:
        t = [float(x.replace(",", ".")) for x in m.groups()]
        out |= {"wall_s": t[0], "user_s": t[1], "sys_s": t[2]}
    for key, pat in {
        "rss_peak_gib": r"(\d+)\s+maximum resident set size",
        "footprint_peak_gib": r"(\d+)\s+peak memory footprint",
        "ctxsw_vol": r"(\d+)\s+voluntary context switches",
        "ctxsw_inv": r"(\d+)\s+involuntary context switches",
        "instructions": r"(\d+)\s+instructions retired",
        "cycles": r"(\d+)\s+cycles elapsed",
    }.items():
        m = re.search(pat, text)
        if m:
            v = int(m[1])
            out[key] = v / GIB if key.endswith("_gib") else v
    return out


def idle(seconds, label):
    run_dir = BENCH / "runs" / label
    run_dir.mkdir(parents=True, exist_ok=True)
    mm, f = start_macmon(run_dir / "power.jsonl")
    time.sleep(2)
    t0 = time.time()
    time.sleep(seconds)
    t1 = time.time()
    time.sleep(1)
    mm.terminate()
    mm.wait()
    f.close()
    rec = {"label": label, "prog": "idle", "seconds": seconds, "start": time.ctime(t0)}
    rec |= power_summary(run_dir / "power.jsonl", t0, t1)
    rec["busy_processes"] = busy_processes()
    emit(rec)


def emit(rec):
    line = json.dumps(rec)
    with open(BENCH / "results.jsonl", "a") as f:
        f.write(line + "\n")
    short = {k: v for k, v in rec.items() if not isinstance(v, (list, dict))}
    print(json.dumps(short), flush=True)


def main():
    if sys.argv[1] == "--idle":
        return idle(float(sys.argv[2]), sys.argv[3])
    label, prog, n, steps, threads = sys.argv[1:6]
    extra = sys.argv[7:] if len(sys.argv) > 6 and sys.argv[6] == "--" else []
    n, steps, threads = int(n), int(steps), int(threads)
    run_dir = BENCH / "runs" / label
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    env = os.environ | {
        "OMP_NUM_THREADS": str(threads),
        "VECLIB_MAXIMUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
    }
    inputs = BENCH / f"n{n}"
    if prog.startswith("vic2d-"):
        exe = BENCH / f"build-{prog[6:]}" / "vic2d"
        cmd = [
            str(exe),
            "-x",
            str(n),
            "-y",
            str(n),
            "-vd",
            "1.e-8",
            "-t",
            "-tf",
            str(inputs / "temp.png"),
            "-td",
            "1.e-8",
            "-c",
            "-cf",
            str(inputs / "color.png"),
            "-cd",
            "1.e-8",
            "-cn",
            "50",
            "-every",
            "100000",
            "-step",
            str(steps),
        ]
        if os.environ.get("SAVE_VIC2D"):  # final fields as 16-bit images (not for timing)
            i = cmd.index("-every")
            cmd[i + 1] = str(steps)
            cmd += ["-vprint", "-vscale", os.environ.get("VSCALE", "3"), "-tprint", "-16"]
    elif prog == "vicflow":
        for name in ("temp.png", "color.png"):
            shutil.copy(inputs / name, run_dir / name)
        py = os.environ.get("VICFLOW_PY", sys.executable)
        cmd = [
            py,
            "-u",
            str(HERE / "bench_vicflow.py"),
            str(n),
            str(steps),
            "--threads",
            str(threads),
            *extra,
        ]
        if os.environ.get("SAVE"):
            cmd += ["--save", str(run_dir / "final.npz")]
    else:
        raise SystemExit(f"unknown program {prog}")

    waited = wait_until_quiet()
    busy_before = busy_processes()
    mm, mmf = start_macmon(run_dir / "power.jsonl")
    time.sleep(1.5)  # macmon's first sample
    out = open(run_dir / "out.log", "w")
    err = open(run_dir / "time.log", "w")
    t0 = time.time()
    proc = subprocess.Popen(
        ["/usr/bin/time", "-l", *cmd], cwd=run_dir, env=env, stdout=out, stderr=err
    )
    pid = child_of(proc.pid)
    samples = []  # (t, footprint, resident, lifetime max footprint, energy nJ, cpu, cpu on p)

    busy_during = []

    def sample():
        k = 0
        while proc.poll() is None:
            k += 1
            if k % 80 == 0:  # every 20 s: other processes using the machine
                busy_during.extend(busy_processes(exclude=(proc.pid, pid, os.getpid())))
            v = rusage(pid) if pid else None
            if v is not None:
                samples.append(
                    (
                        time.time() - t0,
                        v[RI_FOOTPRINT],
                        v[RI_RESIDENT],
                        v[RI_LIFETIME_MAX_FOOTPRINT],
                        v[RI_ENERGY_NJ],
                        v[RI_USER] + v[RI_SYSTEM],
                        v[RI_USER_P] + v[RI_SYSTEM_P],
                    )
                )
            time.sleep(0.25)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    rc = proc.wait()
    t1 = time.time()
    th.join()
    out.close()
    err.close()
    time.sleep(1)
    mm.terminate()
    mm.wait()
    mmf.close()

    with open(run_dir / "memory.csv", "w") as f:
        f.write(
            "t_s,footprint_b,resident_b,lifetime_max_footprint_b,cpu_energy_nj,cpu_abs,cpu_p_abs\n"
        )
        f.writelines(
            ",".join(f"{x:.3f}" if i == 0 else str(x) for i, x in enumerate(s)) + "\n"
            for s in samples
        )

    rec = {
        "label": label,
        "prog": prog,
        "n": n,
        "steps": steps,
        "threads": threads,
        "extra": extra,
        "returncode": rc,
        "start": time.ctime(t0),
    }
    rec |= parse_time_l((run_dir / "time.log").read_text())
    rec["wall_s"] = t1 - t0  # includes process start-up, like the time -l value
    if prog.startswith("vic2d-"):
        step_s, last = [], {}
        stat = run_dir / "stat.dat"
        for line in stat.read_text().splitlines() if stat.exists() else []:
            f = line.split()
            if line.startswith("#") or len(f) < 7:
                continue
            step_s.append(float(f[6]))
            last = {"max_speed": float(f[4])}
        rec |= {"step_s": step_s, **last}
        rec["init_s"] = rec["wall_s"] - sum(step_s) if step_s else None
    else:
        res = [x for x in (run_dir / "out.log").read_text().splitlines() if x.startswith("RESULT")]
        if res:
            r = json.loads(res[-1][7:])
            rec |= r
    s = rec.get("step_s") or []
    if len(s) > 2:
        k = sorted(s[2:])
        rec |= {
            "step_mean": st.mean(k),
            "step_median": st.median(k),
            "step_min": k[0],
            "step_max": k[-1],
            "step_p5": k[int(0.05 * (len(k) - 1))],
            "step_p95": k[int(0.95 * (len(k) - 1))],
            "mcells_steps_per_s": n * n / st.mean(k) / 1e6,
        }
    if samples:
        fp = [x[1] for x in samples]
        rec |= {
            "footprint_mean_gib": st.mean(fp) / GIB,
            "footprint_max_sampled_gib": max(fp) / GIB,
            "resident_mean_gib": st.mean(x[2] for x in samples) / GIB,
            "lifetime_max_footprint_gib": samples[-1][3] / GIB,
            "process_cpu_energy_j": samples[-1][4] / 1e9,  # last sample, up to 0.25 s early
            "memory_samples": len(samples),
            "cpu_time_share_p": samples[-1][6] / samples[-1][5] if samples[-1][5] else None,
        }
    rec |= power_summary(run_dir / "power.jsonl", t0, t1)
    # the step loop only: vicflow reports its init and loop times; vic2d ends with its steps
    if prog == "vicflow" and "loop_s" in rec:
        l0 = t0 + rec["init_s"]
        l1 = l0 + rec["loop_s"]
    else:
        l1, l0 = t1, t1 - sum(rec.get("step_s") or [0])
    loop = power_summary(run_dir / "power.jsonl", l0, l1)
    rec |= {f"loop_{k}": v for k, v in loop.items() if k.endswith(("_w", "_j", "samples"))}
    rec["busy_processes"] = busy_before + busy_processes()
    rec["busy_during"] = busy_during
    rec["waited_for_quiet_s"] = waited
    emit(rec)
    for name in ("temp.png", "color.png"):
        (run_dir / name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
