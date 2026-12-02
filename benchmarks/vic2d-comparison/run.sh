#!/bin/bash
# 4096^2 benchmark on this machine: vic2d, vicflow CPU, vicflow GPU. Usage: ./run.sh [steps]
# Environment: PY (python with vicflow and torch), VIC2D (the vic2d binary), THREADS;
# EVERY, VIC2D_EXTRA and SAVE=1 to write the final fields (see README.md).
set -u
export LC_ALL=C
STEPS=${1:-30}; N=${N:-4096}; THREADS=${THREADS:-32}
PY=${PY:-python}; VIC2D=${VIC2D:-vic2d}
cd "$(dirname "$0")"
[ -f temp.png ] || $PY gen_inputs.py $N stripes.py
gpu_sampler () { nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -lms 200 > "$1" & echo $!; }
run () {  # run <name> <command...>
  local name=$1; shift
  local s=$(gpu_sampler gpu_$name.csv)
  /usr/bin/time -v "$@" > out_$name.log 2> time_$name.log
  kill $s; sleep 0.5
  echo "== $name"; grep RESULT out_$name.log
  grep -E "Elapsed|Maximum resident|Percent of CPU" time_$name.log
  awk -F', ' '{if($1>m)m=$1; s+=$2; c++} END {printf "GPU: max memory.used %d MiB, mean util %.0f %%\n", m, s/c}' gpu_$name.csv
}
mkdir -p vic2d && cd vic2d && rm -f stat.dat out_*.png
OMP_NUM_THREADS=$THREADS run vic2d $VIC2D -x $N -y $N -vd 1.e-8 -t -tf ../temp.png -td 1.e-8 -c -cf ../color.png -cd 1.e-8 -cn 50 -every ${EVERY:-100000} -step $STEPS ${VIC2D_EXTRA:-}
awk 'NR>3 && !/^#/ {s+=$7; c++} END {printf "vic2d stat.dat: mean step %.3f s over %d steps (from step 2), last max|u| %s\n", s/c, c, $5}' stat.dat
cd ..
CUDA_VISIBLE_DEVICES= run vicflow_cpu $PY -u bench_vicflow.py $N cpu $STEPS $THREADS ${SAVE:+$PWD/final_cpu.npz}
run vicflow_gpu $PY -u bench_vicflow.py $N cuda $STEPS $THREADS ${SAVE:+$PWD/final_gpu.npz}
