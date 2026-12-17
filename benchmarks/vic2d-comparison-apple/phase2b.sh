#!/bin/bash
# Phase 2, resumed after the interruption of 2026-12-16 (another job on the machine):
# 6 threads (runs that saw other processes redone), then 8, 12 and 18 threads.
cd "$(dirname "$0")"; R="$VICFLOW_PY run.py"
$R --idle 60 p2-idle-b
$R p2-gnuser-t6 vic2d-gnuser 4096 20 6
$R p2-gnuomp-t6 vic2d-gnuomp 4096 20 6
$R p2-cpu-t6 vicflow 4096 20 6 -- --device cpu
for t in 8 12 18; do
  $R p2-ser-t$t vic2d-ser 4096 20 $t
  $R p2-gnuser-t$t vic2d-gnuser 4096 20 $t
  $R p2-gnuomp-t$t vic2d-gnuomp 4096 20 $t
  $R p2-cpu-t$t vicflow 4096 20 $t -- --device cpu
done
echo "phase 2 done"
