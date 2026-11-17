import numpy as np
import pytest

from wildfire.modeling.learned.jepa import embedding_rank


def test_isotropic_embeddings_use_every_dimension() -> None:
    z = np.random.default_rng(0).standard_normal((20000, 8))
    r = embedding_rank(z)
    assert r["dim"] == 8 and r["dims_for_variance"] == 8
    assert r["effective_rank"] == pytest.approx(8, rel=0.02)


def test_dimensional_collapse_is_detected_even_with_large_spread() -> None:
    rng = np.random.default_rng(0)
    # 192-D embeddings that live on a 3-D subspace, scaled so per-dimension std is ~1:
    # the training monitor would look healthy, the rank does not.
    z = rng.standard_normal((5000, 3)) @ rng.standard_normal((3, 192))
    z /= z.std(axis=0).mean()
    r = embedding_rank(z)
    assert r["dims_for_variance"] <= 3 and r["effective_rank"] < 3.01
    assert z.std(axis=0).mean() == pytest.approx(1.0)


def test_constant_embeddings_are_fully_collapsed() -> None:
    r = embedding_rank(np.ones((10, 4)))
    assert r["effective_rank"] == 1.0 and r["dims_for_variance"] == 0
    with pytest.raises(ValueError):
        embedding_rank(np.ones((1, 4)))
