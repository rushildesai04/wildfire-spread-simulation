"""Seeding helper for experiment entry points (training code will call this)."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> np.random.Generator:
    """Seed Python and NumPy global state; return a fresh Generator for explicit use.

    Prefer passing the returned Generator (or an explicit ``seed``) to functions over
    relying on global state. Deep-learning frameworks must be seeded by the training code
    that imports them.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    return np.random.default_rng(seed)
