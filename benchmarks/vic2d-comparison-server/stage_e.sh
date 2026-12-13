#!/bin/bash
# Stage E: long runs (60-100 steps). vic2d's cost per step varies up to 2x from step to step
# (MUDPACK iterates to a tolerance, 1 to 10 cycles), so short runs (stage C) are not enough;
# analysed as the mean over steps 3 to the end. 3 repetitions, interleaved.
R=$(dirname "$(readlink -f "$0")")/run.sh
echo "start $(date -Is)"
for rep in 1 2 3; do
  for ns in 1024:100 2048:100 4096:60; do
    n=${ns%:*}; s=${ns#*:}
    $R vic2d-serialmud $n $s 48 E_vic2d-serialmud_t48_n${n}_r$rep > /dev/null
    $R vicflow $n $s 48 E_vicflow_t48_n${n}_r$rep > /dev/null
    $R vic2d-omp $n $s 16 E_vic2d-omp_t16_n${n}_r$rep > /dev/null
  done
  $R vic2d-omp 4096 60 24 E_vic2d-omp_t24_n4096_r$rep > /dev/null
  echo "rep $rep done $(date -Is)"
done
for t in 16 24; do $R vic2d-omp 8192 30 $t E_vic2d-omp_t${t}_n8192_r1 > /dev/null; done
$R vicflow 8192 30 48 E_vicflow_t48_n8192_r1 > /dev/null
echo "all done $(date -Is)"
