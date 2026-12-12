#!/bin/bash
# Build libecpa_plus: the ms-eCPA Fortran core + ms-eCPA+ extension sources,
# compiled by the core's own Makefile (EXT_SRCS hook) into a build
# directory of its own, so nothing is written into fortran/build.
#
#   bash ms_ecpa_plus/fortran/build.sh [make args, e.g. FC=ifx ARCH=sapphire]
#
# macOS: /opt/anaconda3/bin/ld shadows the system linker and produces
# libraries that do not load; the system linker is put first here.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MS_ECPA_ROOT="${MS_ECPA_ROOT:-$(cd "$HERE/../.." && pwd)}"   # this repository
export PATH="/usr/bin:$PATH"
make -C "$MS_ECPA_ROOT/fortran" \
     EXT_SRCS="$HERE/src/ecpa_plus_hydration.f90" \
     LIBNAME=libecpa_plus OBJDIR="$HERE/build" "$@"
