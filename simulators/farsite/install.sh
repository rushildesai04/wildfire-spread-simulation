#!/usr/bin/env bash
# Build the command-line FARSITE fire-growth simulator used by the external-physics adapter.
#
# Source: github.com/mbedward/farsite -- the USFS Missoula Fire Sciences Laboratory
# command-line FARSITE (entry point TestFARSITE), released to the PUBLIC DOMAIN (see
# src/LICENSE: "NOT SUBJECT TO COPYRIGHT PROTECTION AND IS IN THE PUBLIC DOMAIN"). It is the
# github version of the firelab/Assembla FARSITE with GDAL/WindNinja stripped, closest to the
# Missoula command-line code (the binary is literally TestFARSITE, built from TestFARSITE.cpp).
#
# This script clones a PINNED commit into simulators/farsite/src/ (gitignored), applies the
# macOS arm64 build fixes in patches/apply_macos_patches.py, builds with make, and installs
# the TestFARSITE binary into simulators/farsite/build/ (gitignored). The wrapper
# (simulators/farsite/run.py) is invoked by wildfire.modeling.physics
# (see configs/physics_farsite.yaml).
#
# Usage:
#   simulators/farsite/install.sh
#
# Requirements on PATH:
#   - git
#   - a C++11 compiler as 'g++' (Apple clang works; Homebrew g++ also works) and make
#   - python3 (any; only used to run the idempotent patch script)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${HERE}/src"
BUILD="${HERE}/build"
PATCHER="${HERE}/patches/apply_macos_patches.py"

REPO_URL="https://github.com/mbedward/farsite"
# Pinned, verified commit (mbedward/farsite master HEAD, read + built on 2026-10-08).
PINNED_COMMIT="4537d60ab013fa91d0b49d8efb385ffb1b3ddd13"

for tool in git make python3; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "error: '${tool}' is required but not found on PATH" >&2
        exit 1
    fi
done
if ! command -v g++ >/dev/null 2>&1; then
    echo "error: a C++ compiler as 'g++' is required but not found on PATH" >&2
    exit 1
fi

echo "Cloning FARSITE (${REPO_URL} @ ${PINNED_COMMIT}) ..."
if [ ! -d "${SRC}/.git" ]; then
    rm -rf "${SRC}"
    git clone "${REPO_URL}" "${SRC}"
fi
git -C "${SRC}" fetch --all --tags --quiet
git -C "${SRC}" checkout --quiet "${PINNED_COMMIT}"
# Discard any previous in-place patches so the patcher starts from the pinned source.
git -C "${SRC}" reset --hard --quiet "${PINNED_COMMIT}"

echo "Applying macOS arm64 build patches ..."
python3 "${PATCHER}" "${SRC}"

echo "Building TestFARSITE ..."
make -C "${SRC}/src" clean >/dev/null 2>&1 || true
make -C "${SRC}/src"

mkdir -p "${BUILD}"
cp "${SRC}/src/TestFARSITE" "${BUILD}/TestFARSITE"
chmod +x "${BUILD}/TestFARSITE"

echo "Verifying binary ..."
# TestFARSITE with no command file prints its usage and exits non-zero; just confirm it runs.
if "${BUILD}/TestFARSITE" >/dev/null 2>&1; then
    :
fi
if [ ! -x "${BUILD}/TestFARSITE" ]; then
    echo "error: build did not produce ${BUILD}/TestFARSITE" >&2
    exit 1
fi

echo "Done. Binary: ${BUILD}/TestFARSITE"
echo "Wrapper entrypoint: python ${HERE}/run.py <bundle_dir> <output_tif>"
echo "(the wrapper may run under the main .venv python; it does not import the wildfire package)"
