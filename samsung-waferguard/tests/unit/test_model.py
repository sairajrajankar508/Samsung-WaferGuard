import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from waferguard.models.blocks import ResidualBlock, SpatialAttention, conv_out, conv_transpose_out
from waferguard.models.dataset import augment
from waferguard.models.gradcam import autograd_cam, class_activation_map, peak_coordinates
from waferguard.models.losses import FocalLoss, masked_recon_mse
from waferguard.models.network import WaferNetHybrid, prepare_input
from waferguard.models.novelty import NoveltyModel, benjamini_hochberg

TABLE = [(64, 3, 1, 1, 64), (64, 3, 2, 1, 32), (32, 3, 2, 1, 16), (16, 7, 1, 3, 16),
         (16, 3, 2, 1, 8)]  # fmt: skip


def test_shape_table() -> None:
    for w, k, s, p, out in TABLE:
        assert conv_out(w, k, s, p) == out
    assert [conv_transpose_out(w, 4, 2, 1) for w in (8, 16, 32)] == [16, 32, 64]
    model = WaferNetHybrid().eval()
    x = torch.zeros(2, 3, 64, 64)
    stem = model.stem(x)
    a = model.block1(stem)
    b = model.block2(a)
    assert stem.shape[1:] == (32, 64, 64) and a.shape[1:] == (64, 32, 32)
    assert b.shape[1:] == (128, 16, 16) and model.attention(b).shape == b.shape
    out = model(x)
    assert out.features.shape == (2, 256, 8, 8) and out.z.shape == (2, 256)
    assert out.logits.shape == (2, 7) and out.recon.shape == (2, 2, 64, 64)
    assert out.severity.shape == (2,)
    assert ResidualBlock(8, 8, stride=1)(torch.zeros(1, 8, 4, 4)).shape == (1, 8, 4, 4)
    assert SpatialAttention()(torch.ones(1, 4, 8, 8)).shape == (1, 4, 8, 8)


def test_focal_equals_weighted_ce_at_gamma_zero() -> None:
    torch.manual_seed(0)
    logits, target = torch.randn(16, 7), torch.randint(0, 7, (16,))
    alpha = torch.rand(7) + 0.5
    assert torch.allclose(FocalLoss(0)(logits, target), F.cross_entropy(logits, target))
    assert torch.allclose(
        FocalLoss(0, alpha)(logits, target), F.cross_entropy(logits, target, weight=alpha)
    )


@pytest.mark.parametrize("p,expected", [(0.95, 0.00013), (0.60, 0.082), (0.20, 1.030)])
def test_focal_matches_prd_table(p: float, expected: float) -> None:
    logits = torch.tensor([[math.log(p), math.log(1 - p)]])
    assert FocalLoss(2)(logits, torch.tensor([0])).item() == pytest.approx(expected, rel=0.02)


def test_focal_finite_and_downweights_easy() -> None:
    hard = torch.tensor([[-18.4, 0.0]], requires_grad=True)
    assert torch.isfinite(FocalLoss(2)(hard, torch.tensor([0])))
    easy = torch.tensor([[3.0, 0.0]], requires_grad=True)
    other = torch.tensor([[-1.0, 0.0]], requires_grad=True)
    for logits in (easy, other):
        FocalLoss(2)(logits, torch.tensor([0])).backward()
    assert easy.grad.abs().sum() < other.grad.abs().sum()


def test_masked_mse_ignores_outside_wafer() -> None:
    x = torch.zeros(1, 3, 8, 8)
    x[:, 0, 2:6, 2:6] = 1
    recon = x[:, :2].clone()
    recon[:, :, 0, 0] = 1.0  # outside the wafer
    assert masked_recon_mse(recon, x).item() == 0
    recon[:, 1, 3, 3] = 1.0
    assert masked_recon_mse(recon, x).item() == pytest.approx(1 / 32)


def test_one_batch_overfit() -> None:
    torch.manual_seed(0)
    model = WaferNetHybrid(width=8)
    x, y = torch.rand(7, 3, 64, 64), torch.arange(7)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(60):
        optimiser.zero_grad()
        loss = F.cross_entropy(model(x).logits, y)
        loss.backward()
        optimiser.step()
    assert loss.item() < 0.05


def test_gradcam() -> None:
    torch.manual_seed(0)
    model = WaferNetHybrid().eval()
    x, classes = torch.rand(2, 3, 64, 64), torch.tensor([1, 3])
    with torch.inference_mode():
        features, _ = model.encode(x)
        analytic = class_activation_map(model, features, classes)
    assert torch.allclose(analytic, autograd_cam(model, x.clone(), classes), atol=1e-4)

    with torch.no_grad():
        model.classifier.weight.fill_(1.0)
    features = torch.zeros(1, 256, 8, 8)
    features[:, :, 1, 6] = 1.0  # top-right quadrant
    cam = class_activation_map(model, features, torch.tensor([0]))
    ((row, col),) = peak_coordinates(cam, torch.ones(1, 64, 64, dtype=torch.bool))
    assert row < 32 and col >= 32
    turned = class_activation_map(model, torch.rot90(features, 1, (2, 3)), torch.tensor([0]))
    assert torch.allclose(turned, torch.rot90(cam, 1, (1, 2)), atol=1e-5)


def test_augment_keeps_states_binary() -> None:
    x = prepare_input(torch.randint(0, 2, (4, 3, 64, 64), dtype=torch.uint8))
    out = augment(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and set(out[:, :2].unique().tolist()) <= {0.0, 1.0}


def test_bh_and_novelty(tmp_path) -> None:
    assert benjamini_hochberg([0.001, 0.02, 0.8]).tolist() == [True, True, False]
    assert benjamini_hochberg([0.5]).tolist() == [False]
    assert benjamini_hochberg([]).size == 0
    rng = np.random.default_rng(0)
    model = NoveltyModel.fit(rng.normal(size=(500, 4)), rng.normal(size=(200, 4)), rng.random(200))
    model.save(tmp_path / "n.npz")
    loaded = NoveltyModel.load(tmp_path / "n.npz")
    maha = loaded.mahalanobis(np.array([[20.0, 0, 0, 0], [0, 0, 0, 0]]))
    scores = loaded.combine(np.array([2.0, 0.01]), maha)
    assert loaded.flag(scores).tolist() == [True, False]
