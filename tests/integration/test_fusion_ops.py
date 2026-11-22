"""Fusion operators (2026-11-19 review M2): softmax (previous) vs sum vs gated, and weather
(FiLM) ablation. Offline, synthetic tensors."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from wildfire.modeling.learned.layout import ModalityLayout  # noqa: E402
from wildfire.modeling.learned.networks import FusionNet, build_network  # noqa: E402

# channels 0-1 terrain (always valid), 2 optical + 3 its validity, 4-5 weather
LAYOUT = ModalityLayout(
    names=("terrain", "optical"), channels=((0, 1), (2, 3)), valid=((), (3,)), weather=(4, 5)
)


def _x(optical_valid: bool = True) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 6, 16, 16, generator=g)
    x[:, 3] = 1.0 if optical_valid else 0.0
    return x


def _net(op: str) -> FusionNet:
    torch.manual_seed(0)
    net = FusionNet(LAYOUT, base=8, depth=2, fusion_op=op).eval()
    return net


def test_weights_per_operator() -> None:
    x = _x()
    with torch.no_grad():
        _, w_soft = _net("softmax").fuse(x)
        _, w_sum = _net("sum").fuse(x)
        _, w_gate = _net("gated").fuse(x)
    assert torch.allclose(w_soft.sum(1), torch.ones_like(w_soft[:, 0]))  # convex
    assert torch.equal(w_sum, torch.ones_like(w_sum))  # every available modality, weight 1
    assert (w_gate > 0).all() and (w_gate < 1).all()  # independent gates, not a partition
    assert not torch.allclose(w_gate.sum(1), torch.ones_like(w_gate[:, 0]))


@pytest.mark.parametrize("op", ["softmax", "sum", "gated"])
def test_unavailable_modality_gets_zero_weight(op: str) -> None:
    with torch.no_grad():
        _, w = _net(op).fuse(_x(optical_valid=False))
    assert torch.all(w[:, 1] == 0)


def test_dominated_softmax_mutes_secondary_modality_but_sum_does_not() -> None:
    """The structural claim behind M2: once one modality wins the softmax, changing another
    modality barely moves the fused feature; an additive operator keeps its contribution."""
    x = _x()
    x2 = x.clone()
    x2[:, 0:2] += 3.0  # change terrain only

    soft = _net("softmax")
    with torch.no_grad():
        assert soft.score[1].bias is not None
        soft.score[1].bias.fill_(50.0)  # optical wins the softmax everywhere
        d_soft = (soft.fuse(x2)[0] - soft.fuse(x)[0]).abs().mean()
        add = _net("sum")
        d_sum = (add.fuse(x2)[0] - add.fuse(x)[0]).abs().mean()
    assert d_soft < 1e-6 < d_sum


def test_weather_can_be_dropped() -> None:
    net = _net("sum")
    with torch.no_grad():
        assert net.film is not None
        for p in net.film.parameters():
            p.normal_(0, 0.5)  # non-identity FiLM
        full = net.fuse(_x())[0]
        no_weather = net.fuse(_x(), drop=("weather",))[0]
        net_no_film = net.film
        net.film = None
        reference = net.fuse(_x())[0]
        net.film = net_no_film
    assert not torch.allclose(full, no_weather)
    assert torch.allclose(no_weather, reference)


def test_softmax_state_dict_has_no_gate_and_builds_via_factory() -> None:
    old = build_network("fusion", 6, 8, 2, LAYOUT)  # previous signature, default operator
    assert not any(k.startswith("gate.") for k in old.state_dict())
    gated = build_network("fusion", 6, 8, 2, LAYOUT, fusion_op="gated")
    assert any(k.startswith("gate.") for k in gated.state_dict())
    with pytest.raises(ValueError, match="fusion_op"):
        FusionNet(LAYOUT, fusion_op="mean")
