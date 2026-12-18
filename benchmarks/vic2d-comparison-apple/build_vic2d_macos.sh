#!/bin/bash
# Three vic2d builds in $BENCH/build-{ser,gnuser,gnuomp}, from the vic2d sources in
# $VIC2D_SRC (fork petitquentin/vic2d, branch fix/macos-build):
#   ser     vic2d's own macOS build (CMake Release, USE_OMP=ON): Apple clang -O3 with
#           Homebrew's libomp for the C parts, gfortran -O2 for MUDPACK, which stays serial
#   gnuser  everything with Homebrew's gcc/gfortran (-O2, as vic2d's Linux build), MUDPACK serial
#   gnuomp  gnuser with -fopenmp added to the Fortran flags: MUDPACK's OpenMP loops run in
#           parallel, as in vic2d's default Linux build
# Needs: brew install gcc cmake libpng libomp
set -eu
BENCH=${BENCH:-$HOME/vic2d-bench-apple}
VIC2D_SRC=${VIC2D_SRC:-$BENCH/vic2d-src}
export PATH=/opt/homebrew/bin:$PATH
GCC=$(ls /opt/homebrew/bin/gcc-[0-9]* | sort -V | tail -1)
GFORTRAN=$(ls /opt/homebrew/bin/gfortran-[0-9]* | sort -V | tail -1)
for v in ser gnuser gnuomp; do
  d=$BENCH/build-$v; rm -rf $d; mkdir -p $d; cd $d
  case $v in
    ser) cmake -DUSE_OMP=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_Fortran_COMPILER=$GFORTRAN \
           $VIC2D_SRC > cmake.log 2>&1 ;;
    gnu*) cmake -DUSE_OMP=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=$GCC \
            -DCMAKE_Fortran_COMPILER=$GFORTRAN -DOpenMP_ROOT=/nonexistent \
            $VIC2D_SRC > cmake.log 2>&1 ;;
  esac
  if [ $v = gnuomp ]; then
    sed -i '' '/^Fortran_FLAGS/ s/$/ -fopenmp/' CMakeFiles/vicmoc2d.dir/flags.make
  fi
  make -j8 vic2d > make.log 2>&1
  echo "$v: C=$(grep -h '^C_FLAGS' CMakeFiles/vicmoc2d.dir/flags.make | cut -c1-120)"
  echo "    F=$(grep -h '^Fortran_FLAGS' CMakeFiles/vicmoc2d.dir/flags.make | cut -c1-160)"
  echo "    omp-in-mudpack=$(nm vic2d | grep -c 'rmd2spp_.*omp' || true) libs=$(otool -L vic2d | tail -n +2 | awk '{print $1}' | xargs -n1 basename | paste -sd' ' -)"
done
