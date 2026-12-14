#!/bin/bash
# laptop_run_vic2d.sh LABEL N STEPS [prefix command...]  -- env vars (OMP_*) pass through. Run from $BENCH.
set -u; export LC_ALL=C
BENCH=${BENCH:-$HOME/vic2d-bench}
label=$1; n=$2; steps=$3; shift 3
BIN=${BIN:-$HOME/vic2d/build/vic2d}
d=$BENCH/runs/$label; rm -rf $d; mkdir -p $d; cd $d
load0=$(cut -d' ' -f1 /proc/loadavg)
/usr/bin/time -v "$@" $BIN -x $n -y $n -vd 1.e-8 -t -tf ../../n$n/temp.png -td 1.e-8 -c -cf ../../n$n/color.png -cd 1.e-8 -cn 50 -every 100000 -step $steps > out.log 2> time.log
steps_t=$(awk '!/^#/ && NF>6 {printf "%s ", $7}' stat.dat)
mean=$(awk '!/^#/ && NF>6 {c++; if (c>2) {s+=$7; k++}} END {if (k) printf "%.2f", s/k; else print "na"}' stat.dat)
echo "$label n=$n OMP=${OMP_NUM_THREADS:-} WAIT=${OMP_WAIT_POLICY:-} BIND=${OMP_PROC_BIND:-} | mean(3+)=$mean s | steps: $steps_t| $(grep -E 'Elapsed' time.log | awk '{print $NF}') wall, $(grep 'Percent of CPU' time.log | awk '{print $NF}') CPU, ctxsw inv=$(grep Involuntary time.log | awk '{print $NF}') vol=$(grep '	Voluntary' time.log | awk '{print $NF}') | load $load0 -> $(cut -d' ' -f1 /proc/loadavg)" | tee -a $BENCH/summary.txt
