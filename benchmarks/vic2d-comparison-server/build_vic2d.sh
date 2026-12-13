#!/bin/bash
# Three vic2d builds in $BENCH/build-{omp,serialmud,native}, from the vic2d sources in
# $VIC2D_SRC (fork petitquentin/vic2d, branch fix/macos-build, 1b4dcec):
#   omp        vic2d's own CMake Release build with USE_OMP=ON (on Linux this also compiles
#              the MUDPACK Fortran solver with -fopenmp)
#   serialmud  the same, with -fopenmp removed from the Fortran flags only (as macOS builds)
#   native     omp, with -O2 replaced by -O3 -march=native
# libpng headers were missing on the server: a static libpng 1.6.44 in $BENCH/deps.
set -eu
BENCH=${BENCH:-$HOME/vic2d-bench}
VIC2D_SRC=${VIC2D_SRC:-$BENCH/vic2d-src}
export CPATH=$BENCH/deps/include LIBRARY_PATH=$BENCH/deps/lib
for v in omp serialmud native; do
  d=$BENCH/build-$v; rm -rf $d; mkdir -p $d; cd $d
  cmake -DUSE_OMP=ON -DCMAKE_BUILD_TYPE=Release $VIC2D_SRC > cmake.log 2>&1
  case $v in
    serialmud) sed -i '/^Fortran_FLAGS/ s/ -fopenmp//' CMakeFiles/vicmoc2d.dir/flags.make ;;
    native) for f in CMakeFiles/*/flags.make; do sed -i '/_FLAGS = / s/ -O2 / -O3 -march=native /' $f; done
            sed -i 's/ -O2 / -O3 -march=native /' CMakeFiles/vic2d.dir/link.txt ;;
  esac
  make -j16 vic2d > make.log 2>&1
  echo "$v: $(grep -h '_FLAGS = ' CMakeFiles/vicmoc2d.dir/flags.make | cut -c1-200 | tr '\n' '|') omp-in-mudpack=$(nm vic2d | grep -c 'rmd2spp_._omp')"
done
