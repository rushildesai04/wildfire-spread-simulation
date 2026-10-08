"""TEST-ONLY stand-in for an external fire-spread simulator. NOT a physical model.

Reads a physics bundle and writes arrival_time_h.tif = Euclidean distance from the
ignition mask / constant rate. Exercises the subprocess contract only.
Usage: python fake_simulator.py <bundle_dir> <output_tif> [--fail]
"""

import json
import sys
from pathlib import Path

import rasterio
from scipy import ndimage

RATE_M_PER_H = 50.0


def main() -> int:
    bundle, out = Path(sys.argv[1]), Path(sys.argv[2])
    if "--fail" in sys.argv:
        print("simulated failure", file=sys.stderr)
        return 3
    manifest = json.loads((bundle / "bundle.json").read_text())
    assert manifest["fuel_model_system"] == "scott_burgan_40"
    with rasterio.open(bundle / manifest["inputs"]["ignition"]["file"]) as src:
        ign = src.read(1) == 1
        profile = src.profile
    res = manifest["grid"]["resolution_m"]
    arrival = ndimage.distance_transform_edt(~ign) * res / RATE_M_PER_H
    profile.update(dtype="float32", nodata=float("nan"))
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(arrival.astype("float32")[None])
    return 0


if __name__ == "__main__":
    sys.exit(main())
