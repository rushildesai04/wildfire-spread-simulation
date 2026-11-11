#!/usr/bin/env bash
#
# Build ELMFIRE from a pinned commit for the wildfire physics adapter.
#
# Clones the pinned ELMFIRE source into simulators/elmfire/src (git-ignored) and
# compiles the single `elmfire` MPI executable into simulators/elmfire/build
# (git-ignored). No system packages are installed; the Homebrew toolchain
# (gfortran, mpifort from open-mpi) must already be on PATH.
#
# macOS arm64 note: ELMFIRE's upstream GNU Makefile passes `-unroll`, which is an
# Intel ifort flag. gfortran/gcc parse it as `-u nroll`, i.e. "force the symbol
# `nroll` undefined". GNU ld silently ignores an unreferenced forced-undefined
# symbol, but Apple's ld64 treats it as a hard link error
# (`Undefined symbols: "nroll"`). We therefore compile with an explicit flag set
# that omits `-unroll`; every other flag matches build/linux/Makefile_elmfire
# target `gnu_mpi_linux`.
#
# Usage: simulators/elmfire/install.sh
set -euo pipefail

ELMFIRE_REPO="https://github.com/lautenberger/elmfire.git"
# Pinned commit (repo VERSION 1.1). Update deliberately and re-verify.
ELMFIRE_COMMIT="cbf924a7bce2023105ab498fc255a8925e410646"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/src"
BUILD="$HERE/build"

FC="${ELMFIRE_FCOMPL_MPI_GNU:-mpifort}"
PRECOMPILER_FLAGS="-D_SMOKE -D_WUI -D_UMDSPOTTING -D_SUPPRESSION"
# Matches Makefile_elmfire gnu_mpi_linux, minus the Intel-only `-unroll`.
# ELMFIRE_MARCH: -march target. "native" tunes for the build host, so on a cluster build on
# the same node type that runs the simulator (or set e.g. ELMFIRE_MARCH=x86-64-v3).
FFLAGS="-O3 -frecord-marker=4 -ffree-line-length-none -cpp -march=${ELMFIRE_MARCH:-native} -ffpe-summary=none"

# ELMFIRE_OBJECTS order from build/linux/make_gnu.sh (modules before users).
OBJECTS=(
  elmfire_vars sort elmfire_subs elmfire_init elmfire_namelists
  elmfire_spread_rate elmfire_ignition elmfire_io elmfire_spotting
  elmfire_suppression elmfire_spotting_superseded elmfire_calibration
  elmfire_level_set elmfire
)

echo "==> ELMFIRE install: compiler=$FC"
command -v "$FC" >/dev/null 2>&1 || { echo "ERROR: $FC not found on PATH" >&2; exit 1; }

# 1. Fetch the pinned source.
if [ ! -d "$SRC/.git" ]; then
  echo "==> Cloning ELMFIRE $ELMFIRE_COMMIT into $SRC"
  rm -rf "$SRC"
  mkdir -p "$SRC"
  git -C "$SRC" init -q
  git -C "$SRC" remote add origin "$ELMFIRE_REPO"
  git -C "$SRC" fetch -q --depth 1 origin "$ELMFIRE_COMMIT"
  git -C "$SRC" checkout -q FETCH_HEAD
else
  echo "==> Reusing existing clone at $SRC"
fi

GOT="$(git -C "$SRC" rev-parse HEAD)"
if [ "$GOT" != "$ELMFIRE_COMMIT" ]; then
  echo "ERROR: checked-out commit $GOT != pinned $ELMFIRE_COMMIT" >&2
  exit 1
fi
echo "==> Source commit $GOT (VERSION $(cat "$SRC/VERSION"))"

# 2. Compile.
SOURCE_DIR="$SRC/build/source"
OBJDIR="$BUILD/obj"
rm -rf "$OBJDIR"
mkdir -p "$OBJDIR"
pushd "$OBJDIR" >/dev/null

for obj in "${OBJECTS[@]}"; do
  if [ -f "$SOURCE_DIR/$obj.f90" ]; then
    SRCFILE="$SOURCE_DIR/$obj.f90"
  elif [ -f "$SOURCE_DIR/$obj.for" ]; then
    SRCFILE="$SOURCE_DIR/$obj.for"
  else
    echo "ERROR: source for $obj not found in $SOURCE_DIR" >&2
    exit 1
  fi
  echo "  FC  $obj"
  # shellcheck disable=SC2086
  "$FC" -c $PRECOMPILER_FLAGS $FFLAGS "$SRCFILE" -o "$obj.o"
done

echo "  LD  elmfire"
# shellcheck disable=SC2086
"$FC" $PRECOMPILER_FLAGS $FFLAGS -o "$BUILD/elmfire" "${OBJECTS[@]/%/.o}"
popd >/dev/null

# 3. Smoke-check the binary links and reports its version banner.
# The binary exits nonzero when given no namelist (expected); only check the banner.
# Without SLURM_*: inside a job Open MPI would treat a standalone run as an srun launch.
BANNER="$(
  for v in $(compgen -e | grep '^SLURM_'); do unset "$v"; done
  "$BUILD/elmfire" </dev/null 2>&1 || true
)"
if grep -q "ELMFIRE" <<<"$BANNER"; then
  echo "==> Built $BUILD/elmfire"
else
  echo "ERROR: built binary did not report an ELMFIRE banner. Its output:" >&2
  tail -n 20 <<<"$BANNER" >&2
  exit 1
fi
echo "==> Done. Set ELMFIRE_BIN=$BUILD/elmfire or rely on the default path."
