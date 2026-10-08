"""Physics-based spread: simulator-agnostic input bundles and an external-process adapter.

No simulator is bundled. Choose one (see docs/TECHNICAL_ARCHITECTURE.md, section 6.3) and point
``ExternalCommandPhysics`` at a wrapper script that reads ``bundle.json`` and writes
``arrival_time_h.tif``.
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
