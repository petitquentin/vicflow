#!/bin/bash
# Accuracy pass (not timed), after the campaign: final fields of every configuration at
# steps 30 and 60 of the scenario, while the flow is still resolved in time (vic2d's Courant
# number is 1.9 at step 30 and 7.9 at step 60, 176 at step 164), then compare_fields.py.
cd "$(dirname "$0")"; R="$VICFLOW_PY run.py"; N=4096
for s in 30 60; do
  SAVE_VIC2D=1 VSCALE=400 $R acc$s-ser-t18 vic2d-ser $N $s 18
  SAVE=1 $R acc$s-np64 vicflow $N $s 1 -- --backend numpy --dtype float64
  SAVE=1 $R acc$s-cpu-t18 vicflow $N $s 18 -- --device cpu
  SAVE=1 $R acc$s-mps vicflow $N $s 1 -- --device mps
  SAVE=1 $R acc$s-mpspt vicflow $N $s 1 -- --device mps --no-fused
  SAVE=1 $R acc$s-mpsdef vicflow $N $s 1 -- --device mps --defaults
  $VICFLOW_PY compare_fields.py acc$s-ser-t18 $s 400 acc$s-np64 \
    acc$s-cpu-t18 acc$s-mps acc$s-mpspt acc$s-mpsdef > /dev/null
done
# the scenario's end (t = 2): fields saved by phase 3
$VICFLOW_PY compare_fields.py p3acc-ser-t$SER_BEST 164 3 p3-np64-r1 p3-cpu-t1-r1 \
  p3-cpu-t18-r1 p3-mps-r1 p3-mpspt-r1 p3-mpsdef-r1 > /dev/null
echo "accuracy done"
