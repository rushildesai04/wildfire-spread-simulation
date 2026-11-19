#!/usr/bin/env bash
# Create the isolated pyretechnics environment used by the external-physics adapter.
#
# pyretechnics pins Python ~=3.11, numpy ~=1.26 and rasterio ~=1.4.3, which are
# incompatible with the main repo (Python 3.12 + numpy 2). It therefore lives in its own
# virtualenv under simulators/pyretechnics/env/ (gitignored) and is invoked as a
# subprocess by wildfire.modeling.physics (see configs/physics_pyretechnics.yaml).
#
# Usage:
#   simulators/pyretechnics/install.sh
#
# Requirements on PATH / known locations:
#   - uv            (https://docs.astral.sh/uv/)  -- fast, reproducible installer
#   - Python 3.11   at PYRETECHNICS_PYTHON or the default python.org location; otherwise
#                   (e.g. Linux HPC) uv downloads a managed Python 3.11
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${HERE}/env"

# Pinned, verified versions (installed and read from source on 2026-10-08).
PYRETECHNICS_VERSION="2026.8.10"
NUMPY_SPEC="numpy~=1.26"      # resolves to 1.26.4
RASTERIO_SPEC="rasterio~=1.4.3"  # resolves to 1.4.x
SCIPY_SPEC="scipy~=1.12"     # pyretechnics runtime dependency

MACOS_PYTHON311="/Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11"
if [ -n "${PYRETECHNICS_PYTHON:-}" ]; then
    PYTHON311="${PYRETECHNICS_PYTHON}"
elif [ -x "${MACOS_PYTHON311}" ]; then
    PYTHON311="${MACOS_PYTHON311}"
else
    PYTHON311="3.11"  # uv version request: uses or downloads a uv-managed CPython 3.11
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "error: 'uv' is required but not found on PATH (see https://docs.astral.sh/uv/)" >&2
    exit 1
fi
if [ "${PYTHON311}" != "3.11" ] && [ ! -x "${PYTHON311}" ]; then
    echo "error: Python 3.11 not found at ${PYTHON311}" >&2
    echo "       set PYRETECHNICS_PYTHON to a python3.11 executable and re-run" >&2
    exit 1
fi

echo "Creating pyretechnics env at ${ENV_DIR} (Python 3.11) ..."
uv venv --clear --python "${PYTHON311}" "${ENV_DIR}"  # --clear: safe to re-run

echo "Installing pinned packages ..."
uv pip install --python "${ENV_DIR}/bin/python" \
    "pyretechnics==${PYRETECHNICS_VERSION}" \
    "${NUMPY_SPEC}" \
    "${RASTERIO_SPEC}" \
    "${SCIPY_SPEC}"

echo "Verifying import ..."
"${ENV_DIR}/bin/python" -c "import pyretechnics, numpy, rasterio; \
print('pyretechnics', pyretechnics.__version__ if hasattr(pyretechnics,'__version__') else 'ok', \
'numpy', numpy.__version__, 'rasterio', rasterio.__version__)"

echo "Done. Wrapper entrypoint: ${ENV_DIR}/bin/python ${HERE}/run.py <bundle_dir> <output_tif>"
