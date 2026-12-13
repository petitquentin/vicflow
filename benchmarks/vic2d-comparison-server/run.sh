#!/bin/bash
# run.sh PROG N STEPS THREADS LABEL   PROG: vic2d-omp | vic2d-serialmud | vic2d-native | vicflow
# Pins THREADS physical cores of NUMA node 0 (first-touch keeps memory there); appends a JSON
# line to $BENCH/results.jsonl. $BENCH holds the builds (build_vic2d.sh), the inputs n<N>/
# (gen_inputs.py of ../vic2d-comparison) and cores_node0.txt (one CPU per physical core of
# NUMA node 0, comma-separated). PY: a python with torch; VICFLOW_SRC: vicflow's src/.
set -u; export LC_ALL=C
prog=$1; n=$2; steps=$3; t=$4; label=$5
P=${BENCH:-$HOME/vic2d-bench}
here=$(dirname "$(readlink -f "$0")")   # before the cd below
cores=$(tr , '\n' < $P/cores_node0.txt | head -n $t | paste -sd,)
d=$P/runs/$label; rm -rf $d; mkdir -p $d; cd $d
export OMP_NUM_THREADS=$t OMP_PLACES=cores OMP_PROC_BIND=close MKL_NUM_THREADS=$t
load0=$(cut -d' ' -f1 /proc/loadavg); start=$(date -Is)
others=$(ps -eo psr,pcpu,user --no-headers | awk -v me=$USER '$2>50 && $3!=me {printf "%s ", $1}')  # CPUs busy with other users' work
case $prog in
  vic2d-*)
    /usr/bin/time -v taskset -c $cores $P/build-${prog#vic2d-}/vic2d -x $n -y $n -vd 1.e-8 -t -tf $P/n$n/temp.png -td 1.e-8 \
      -c -cf $P/n$n/color.png -cd 1.e-8 -cn 50 -every 100000 -step $steps ${VIC2D_EXTRA:-} > out.log 2> time.log
    steps_json=$(awk '!/^#/ && NF>6 {printf "%s%s", (c++ ? "," : ""), $7}' stat.dat)
    last=$(awk '!/^#/ && NF>6 {v=$5} END {print v}' stat.dat) ;;
  vicflow)
    cp $P/n$n/*.png .
    CUDA_VISIBLE_DEVICES= PYTHONPATH=${VICFLOW_SRC:-$P/vicflow-src/src} /usr/bin/time -v taskset -c $cores \
      ${PY:-python} -u $here/bench_vicflow.py $n cpu $steps $t ${SAVE:+$d/final.npz} > out.log 2> time.log
    rm -f temp.png color.png
    steps_json=$(grep RESULT out.log | sed 's/RESULT //' | python3 -c 'import json,sys; print(",".join(map(str, json.load(sys.stdin)["step_s"])))')
    last=$(grep RESULT out.log | sed 's/RESULT //' | python3 -c 'import json,sys; print(json.load(sys.stdin)["max_speed"])') ;;
esac
wall=$(grep Elapsed time.log | awk '{print $NF}'); cpu=$(grep 'Percent of CPU' time.log | awk '{print $NF}')
rss=$(grep 'Maximum resident' time.log | awk '{print $NF}'); inv=$(grep Involuntary time.log | awk '{print $NF}')
python3 - "$prog" "$n" "$steps" "$t" "$label" "$steps_json" "$last" "$wall" "$cpu" "$rss" "$inv" "$load0" "$start" "$others" <<'PY' | tee -a $P/results.jsonl
import json, sys, statistics as st
prog, n, steps, t, label, sj, last, wall, cpu, rss, inv, load0, start, others = sys.argv[1:]
s = [float(x) for x in sj.split(",") if x]
load1 = open("/proc/loadavg").read().split()[0]
print(json.dumps({"label": label, "prog": prog, "n": int(n), "steps": int(steps), "threads": int(t),
    "step_mean": st.mean(s[2:]) if len(s) > 2 else None, "step_median": st.median(s[2:]) if len(s) > 2 else None,
    "step_min": min(s[2:]) if len(s) > 2 else None, "step_s": s, "max_speed": float(last) if last else None,
    "wall": wall, "cpu": cpu, "rss_gib": int(rss) / 2**20, "ctxsw_inv": int(inv),
    "load": [float(load0), float(load1)], "start": start,
    "other_users_busy_cpus": [int(c) for c in others.split()]}))
PY
