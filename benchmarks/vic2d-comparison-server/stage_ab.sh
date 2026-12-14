#!/bin/bash
# Phase 1, stages A (cost vs flow development) and B (thread sweep). Detached.
R=$(dirname "$(readlink -f "$0")")/run.sh
echo "start $(date -Is)"
$R vic2d-omp 1024 1500 8 A_vic2d_1024 > /dev/null
$R vicflow 1024 1500 8 A_vicflow_1024 > /dev/null
echo "A done $(date -Is)"
for t in 1 2 4 8 16 24 32 48; do
  for p in vic2d-omp vicflow vic2d-serialmud vic2d-native; do
    $R $p 2048 12 $t B_${p}_t$t > /dev/null
  done
  echo "B t=$t done $(date -Is)"
done
echo "all done $(date -Is)"
