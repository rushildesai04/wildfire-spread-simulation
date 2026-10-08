"""Physics-based spread: simulator-agnostic input bundles and an external-process adapter.

Integrated simulators (pyretechnics, ELMFIRE, FARSITE) live in ``simulators/<name>/`` with
ready-made ``configs/physics_<name>.yaml``; see docs/TECHNICAL_ARCHITECTURE.md section 6.3.
Any other simulator works through ``ExternalCommandPhysics`` with a wrapper that reads
``bundle.json`` and writes ``arrival_time_h.tif``.
"""

from wildfire.modeling.physics.bundle import BandRef, BundleError, PhysicsInputMap, export_bundle
from wildfire.modeling.physics.external import ExternalCommandPhysics, SimulatorError

__all__ = [
    "BandRef",
    "BundleError",
    "ExternalCommandPhysics",
    "PhysicsInputMap",
    "SimulatorError",
    "export_bundle",
]
