#!/bin/bash
# Phase 3, the scenario: 4096² to t = 2 (164 steps of dt = 50/4096), every configuration.
# Best thread counts from phase 2: SER_BEST, GNUSER_BEST, GNUOMP_BEST, CPU_BEST.
# Three interleaved repetitions (GPU runs: 5); NumPy once each; final fields of the
# vicflow runs of repetition 1 (saved after the timed loop) and of one extra vic2d run.
cd "$(dirname "$0")"; R="$VICFLOW_PY run.py"; N=4096; S=164
: ${SER_BEST:?} ${GNUSER_BEST:?} ${GNUOMP_BEST:?} ${CPU_BEST:?}
gpu() {
  $R p3-mps-r$1 vicflow $N $S 1 -- --device mps
  $R p3-mpspt-r$1 vicflow $N $S 1 -- --device mps --no-fused
  $R p3-mpsdef-r$1 vicflow $N $S 1 -- --device mps --defaults
}
rep() {
  $R --idle 60 p3-idle-r$1
  $R p3-ser-t1-r$1 vic2d-ser $N $S 1
  $R p3-ser-t$SER_BEST-r$1 vic2d-ser $N $S $SER_BEST
  $R p3-gnuser-t$GNUSER_BEST-r$1 vic2d-gnuser $N $S $GNUSER_BEST
  $R p3-cpu-t1-r$1 vicflow $N $S 1 -- --device cpu
  $R p3-cpu-t$CPU_BEST-r$1 vicflow $N $S $CPU_BEST -- --device cpu
  [ "$CPU_BEST" != 18 ] && $R p3-cpu-t18-r$1 vicflow $N $S 18 -- --device cpu
  gpu $1
}
SAVE=1 rep 1
SAVE=1 $R p3-np64-r1 vicflow $N $S 1 -- --backend numpy --dtype float64
rep 2
$R p3-np32-r1 vicflow $N $S 1 -- --backend numpy
rep 3
gpu 4; gpu 5
$R p3-gnuomp-t$GNUOMP_BEST-r1 vic2d-gnuomp $N $S $GNUOMP_BEST
SAVE_VIC2D=1 $R p3acc-ser-t$SER_BEST vic2d-ser $N $S $SER_BEST   # final fields only, not timed
echo "phase 3 done"
