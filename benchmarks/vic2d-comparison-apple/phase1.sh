#!/bin/bash
# Phase 1, calibration: 10 steps of every configuration at 4096².
cd "$(dirname "$0")"; R="$VICFLOW_PY run.py"
$R --idle 60 p1-idle
$R p1-ser-t6 vic2d-ser 4096 10 6
$R p1-gnuser-t6 vic2d-gnuser 4096 10 6
$R p1-gnuomp-t6 vic2d-gnuomp 4096 10 6
$R p1-mps vicflow 4096 10 1 -- --device mps
$R p1-mpspt vicflow 4096 10 1 -- --device mps --no-fused
$R p1-mpsdef vicflow 4096 10 1 -- --device mps --defaults
$R p1-cpu-t18 vicflow 4096 10 18 -- --device cpu
$R p1-cpu-t1 vicflow 4096 5 1 -- --device cpu
$R p1-ser-t1 vic2d-ser 4096 5 1
$R p1-np32 vicflow 4096 4 1 -- --backend numpy
$R p1-np64 vicflow 4096 4 1 -- --backend numpy --dtype float64
echo "phase 1 done"
