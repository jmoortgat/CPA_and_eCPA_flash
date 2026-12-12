#!/bin/bash
# Build libecpa_pr: the ms-eCPA Fortran core with the two SRK kernels
# (ecpa_lnphi.f90, ecpa_colligative.f90) replaced by the generated PR
# versions in ./src. Compiled by the core's own Makefile with SRCDIR and
# OBJDIR pointed at directories of its own; nothing is written into fortran/.
#
#   bash ms_ecpa_plus/pr/fortran/build.sh [make args, e.g. FC=ifx]
#   PLUS=1 bash ms_ecpa_plus/pr/fortran/build.sh   -> libecpa_plus_pr: the same
#       PR core plus the ms-eCPA+ hydration extension
#       (ms_ecpa_plus/fortran/src/ecpa_plus_hydration.f90), objects in build_plus/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MS_ECPA_ROOT="${MS_ECPA_ROOT:-$(cd "$HERE/../../.." && pwd)}"   # this repository
export PATH="/usr/bin:$PATH"
SRC="$HERE/build-src"
rm -rf "$SRC"; mkdir -p "$SRC"
for f in "$MS_ECPA_ROOT"/fortran/src/*.f90; do
  b="$(basename "$f")"
  if [ -f "$HERE/src/$b" ]; then cp "$HERE/src/$b" "$SRC/$b"; else ln -s "$f" "$SRC/$b"; fi
done
if [ "${PLUS:-0}" = "1" ]; then
  make -C "$MS_ECPA_ROOT/fortran" SRCDIR="$SRC" LIBNAME=libecpa_plus_pr OBJDIR="$HERE/build_plus" \
       EXT_SRCS="$HERE/../../fortran/src/ecpa_plus_hydration.f90" "$@"
else
  make -C "$MS_ECPA_ROOT/fortran" SRCDIR="$SRC" LIBNAME=libecpa_pr OBJDIR="$HERE/build" "$@"
fi
