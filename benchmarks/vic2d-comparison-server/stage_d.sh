#!/bin/bash
# Phase 1, stage D (after C): thread sweep at 4096^2 and 8192^2, then perf profiles of vic2d.
R=$(dirname "$(readlink -f "$0")")/run.sh; P=${BENCH:-$HOME/vic2d-bench}
until grep -q "all done" $P/stage_c.log; do sleep 30; done
echo "start $(date -Is)"
for t in 8 24 32 48; do $R vic2d-omp 4096 12 $t D_vic2d-omp_t${t}_n4096 > /dev/null; done
for t in 16 32; do $R vicflow 4096 12 $t D_vicflow_t${t}_n4096 > /dev/null; done
echo "D 4096 done $(date -Is)"
for t in 8 24 32; do $R vic2d-omp 8192 6 $t D_vic2d-omp_t${t}_n8192 > /dev/null; done
$R vicflow 8192 6 32 D_vicflow_t32_n8192 > /dev/null
echo "D 8192 done $(date -Is)"
# perf profiles (user space, own process), 4096^2, 6 steps
cores16=$(tr , '\n' < $P/cores_node0.txt | head -n 16 | paste -sd,)
cores48=$(cat $P/cores_node0.txt)
mkdir -p $P/perf && cd $P/perf
for cfg in omp:16:$cores16 serialmud:48:$cores48; do
  v=${cfg%%:*}; rest=${cfg#*:}; t=${rest%%:*}; c=${rest#*:}
  mkdir -p $v && cd $v
  OMP_NUM_THREADS=$t OMP_PLACES=cores OMP_PROC_BIND=close perf record -F 499 -g -o perf.data -- taskset -c $c \
    $P/build-$v/vic2d -x 4096 -y 4096 -vd 1.e-8 -t -tf $P/n4096/temp.png -td 1.e-8 -c -cf $P/n4096/color.png \
    -cd 1.e-8 -cn 50 -every 100000 -step 6 > out.log 2> perf_record.log
  perf report -i perf.data --no-children --sort dso,symbol --stdio 2>/dev/null | grep -v "^$" | grep -E "^ +[0-9]" | head -40 > report_self.txt
  cd ..
done
echo "perf done $(date -Is)"
echo "all done $(date -Is)"
