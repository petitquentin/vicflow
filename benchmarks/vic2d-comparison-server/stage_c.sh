#!/bin/bash
# Phase 1, stage C: sizes x best configurations, 5 repetitions, programs interleaved.
R=$(dirname "$(readlink -f "$0")")/run.sh
echo "start $(date -Is)"
for rep in 1 2 3 4 5; do
  for ns in 1024:30 2048:20 4096:20 8192:10; do
    n=${ns%:*}; s=${ns#*:}
    $R vic2d-serialmud $n $s 48 C_vic2d-serialmud_t48_n${n}_r$rep > /dev/null
    $R vicflow $n $s 48 C_vicflow_t48_n${n}_r$rep > /dev/null
    $R vic2d-omp $n $s 16 C_vic2d-omp_t16_n${n}_r$rep > /dev/null
    $R vic2d-serialmud $n $s 16 C_vic2d-serialmud_t16_n${n}_r$rep > /dev/null
  done
  echo "rep $rep done $(date -Is)"
done
echo "all done $(date -Is)"
