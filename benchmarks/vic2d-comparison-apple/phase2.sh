#!/bin/bash
# Phase 2, thread scaling at 4096², 20 steps per run, programs interleaved.
cd "$(dirname "$0")"; R="$VICFLOW_PY run.py"
$R --idle 60 p2-idle
for t in 1 2 4 6 8 12 18; do
  $R p2-ser-t$t vic2d-ser 4096 20 $t
  $R p2-gnuser-t$t vic2d-gnuser 4096 20 $t
  $R p2-gnuomp-t$t vic2d-gnuomp 4096 20 $t
  $R p2-cpu-t$t vicflow 4096 20 $t -- --device cpu
done
echo "phase 2 done"
