"""Multimodal Wildfire Intelligence research package.

Package boundaries (enforced by tests/unit/test_package_boundaries.py):

    wildfire.core        shared contracts: grid, temporal rules, layers, scene, prediction, IO
    wildfire.data        ingestion: providers -> cache -> alignment -> WildfireScene
    wildfire.modeling    models consume SceneInputs and emit SpatialPrediction
    wildfire.evaluation  metrics, splits, and comparison of predictions against scene targets

data, modeling and evaluation depend on core only, never on each other.
"""

__version__ = "0.1.0"
