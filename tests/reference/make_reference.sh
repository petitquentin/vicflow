#!/bin/bash
# Run the legacy vic2d reference cases and record everything needed to
# reproduce them.
#
#   ./make_reference.sh /path/to/vic2d/build/vic2d [OUTDIR]
#
# OUTDIR defaults to ./data next to this script. The vic2d source commit is
# read from the git repository containing the binary; set VIC2D_SRC to the
# vic2d checkout if the binary was built elsewhere.
# Needs uv (https://docs.astral.sh/uv/) to generate the input PNGs.
set -euo pipefail

BIN=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(mkdir -p "${2:-$HERE/data}" && cd "${2:-$HERE/data}" && pwd)
SRC=${VIC2D_SRC:-$(dirname "$BIN")}
IN=$OUT/inputs

uv run -q --no-project --with numpy --with pypng python -I "$HERE/gen_inputs.py" "$IN"

# common options: 256x256 cells (257x257 nodes), fixed time step, 16-bit output,
# vorticity written with the same +-100 scale it is read with
COMMON="-x 256 -y 256 -dt 0.01 -vscale 100 -vprint -16 -q"

run_case () {   # run_case <name> <options...>
  local name=$1; shift
  local dir=$OUT/$name
  rm -rf "$dir" && mkdir -p "$dir" && cd "$dir"
  # record the command with paths relative to OUTDIR, so it reads the same anywhere
  echo "vic2d $COMMON $*" | sed "s|$IN/|inputs/|g" > command.txt
  OMP_NUM_THREADS=1 "$BIN" $COMMON "$@" > stdout.log 2> stderr.log
  echo "$name: $(ls vort_*.png | wc -l | tr -d ' ') vorticity frames, $(($(wc -l < stat.dat) - 1)) stat lines"
}

# 1. periodic double shear layer, Re = 10^4, t = 0..1
run_case shear   -px -py -vf "$IN/shear_vort.png" -vd 1e-4 -step 100 -every 25

# 2. elliptical vortex in a closed box (walls on all sides), Re = 10^4, t = 0..2
run_case ellipse -vf "$IN/ellipse_vort.png" -vd 1e-4 -step 200 -every 50

# 3. Rayleigh-Taylor, periodic in x, walls in y, Boussinesq, t = 0..2
run_case rti     -px -t -tf "$IN/rti_temp.png" -tprint -b 1.0 -vd 1e-4 -td 1e-4 -step 200 -every 50

# 3b. the same with three color channels (-cf) and their own diffusivity: they are
#    advected with the density, written as 16-bit RGB out_*.png
run_case rticolor -px -t -tf "$IN/rti_temp.png" -tprint -cf "$IN/rti_color.png" -cd 3e-4 \
                  -b 1.0 -vd 1e-4 -td 1e-4 -step 100 -every 50

# 4. channel, periodic in x, walls in y, freestream U = 1 from rest, Re = 1000, t = 0..1:
#    boundary layers grow on both walls (exercises vic2d's mean-velocity correction)
run_case channel -px -fs 1.0 0.0 -vd 1e-3 -step 100 -every 50

# 5. the same channel turned by 90 degrees: periodic in y, walls in x, freestream (0, 1)
run_case ychan   -py -fs 0.0 1.0 -vd 1e-3 -step 100 -every 50

cd "$OUT"
commit=$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo unknown)
dirty=$(git -C "$SRC" diff --quiet HEAD -- src CMakeLists.txt 2>/dev/null || echo " + uncommitted changes")
remote=$(git -C "$SRC" remote get-url origin 2>/dev/null || echo unknown)
{
  echo "vic2d reference run"
  echo "date:    $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "vic2d:   $remote @ $commit$dirty"
  echo "host:    $(uname -sm)"
  echo "threads: 1"
} > manifest.txt
cat manifest.txt
