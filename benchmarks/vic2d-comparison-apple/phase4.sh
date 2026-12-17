#!/bin/bash
# Phase 4, grid sizes at a fixed number of steps: the best CPU settings of each program,
# their single-thread runs and the GPU; NumPy float64 up to 2048²; 12288² on the GPU only.
cd "$(dirname "$0")"; R="$VICFLOW_PY run.py"
: ${SER_BEST:?} ${CPU_BEST:?}
$R --idle 60 p4-idle
for n in 1024 2048 4096 8192; do
  case $n in 1024|2048) s=100 ;; *) s=30 ;; esac
  $R p4-ser-t1-n$n vic2d-ser $n $s 1
  $R p4-ser-t$SER_BEST-n$n vic2d-ser $n $s $SER_BEST
  $R p4-cpu-t1-n$n vicflow $n $s 1 -- --device cpu
  $R p4-cpu-t$CPU_BEST-n$n vicflow $n $s $CPU_BEST -- --device cpu
  $R p4-mps-n$n vicflow $n $s 1 -- --device mps
  case $n in 1024|2048) $R p4-np64-n$n vicflow $n $s 1 -- --backend numpy --dtype float64 ;; esac
done
$R p4-mps-n12288 vicflow 12288 30 1 -- --device mps
echo "phase 4 done"
