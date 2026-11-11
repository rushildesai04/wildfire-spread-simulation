#!/usr/bin/env bash
# Build a private OpenMPI for ELMFIRE, with its bundled PMIx. For clusters whose system OpenMPI
# cannot start (e.g. built against PMIx 3 but PMIx 5 installed: "opal_pmix_base_select failed").
# ELMFIRE finds the libraries through the runpath set by this mpifort, so do not also load a
# system MPI module (LD_LIBRARY_PATH would win). Run from a job: enabled by HPC_PRIVATE_MPI=1.
set -euo pipefail

VERSION="4.1.6"
PREFIX="$PWD/simulators/elmfire/build/openmpi"

if [ -x "$PREFIX/bin/mpifort" ]; then
    echo "==> Reusing OpenMPI at $PREFIX"
    exit 0
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/openmpi-build.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
curl -fsSL "https://download.open-mpi.org/release/open-mpi/v${VERSION%.*}/openmpi-$VERSION.tar.bz2" |
    tar -xj -C "$WORK"
cd "$WORK/openmpi-$VERSION"
./configure --prefix="$PREFIX" --with-pmix=internal --with-libevent=internal \
    --with-hwloc=internal --without-slurm --disable-silent-rules >configure.log 2>&1 ||
    { tail -n 40 configure.log >&2; exit 1; }
make -j"${SLURM_CPUS_PER_TASK:-4}" install >make.log 2>&1 || { tail -n 40 make.log >&2; exit 1; }
echo "==> Built OpenMPI $VERSION at $PREFIX"
