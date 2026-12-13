#!/bin/bash
# laptop_run_vicflow.sh N STEPS THREADS [prefix...] -- vicflow CPU, run from $BENCH
set -u; export LC_ALL=C
BENCH=${BENCH:-$HOME/vic2d-bench}
here=$(dirname "$(readlink -f "$0")")   # before the cd below
n=$1; steps=$2; t=$3; shift 3
d=$BENCH/runs/vf_t${t}_n$n; rm -rf $d; mkdir -p $d; cd $d; cp ../../n$n/*.png .
load0=$(cut -d' ' -f1 /proc/loadavg)
CUDA_VISIBLE_DEVICES= PYTHONPATH=${VICFLOW_SRC:-$BENCH/vicflow-src/src} /usr/bin/time -v "$@" ${PY:-python} -u $here/../vic2d-comparison/bench_vicflow.py $n cpu $steps $t > out.log 2> time.log
r=$(grep RESULT out.log | sed 's/RESULT //')
echo "vicflow n=$n threads=$t | $(echo "$r" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("mean(3+)=%.2f s, init %.1f s, rss %.2f GiB, max_speed %.4e" % (d["step_s_mean"], d["init_s"], d["rss_gib"], d["max_speed"]))' 2>&1) | $(grep 'Percent of CPU' time.log | awk '{print $NF}') CPU, ctxsw inv=$(grep Involuntary time.log | awk '{print $NF}') | load $load0 -> $(cut -d' ' -f1 /proc/loadavg)" | tee -a $BENCH/summary.txt
