"""Unit tests for IEC 61966-2-1 linear-radiance normalization and Phase 3 I = A * S verification."""

from __future__ import annotations

import numpy as np

from scene_layers.color import linear_to_srgb, srgb_to_linear
from scene_layers.stages.intrinsic import check_linear_recomposition


def test_srgb_linear_round_trip() -> None:
    rng = np.random.default_rng(123)
    srgb = rng.uniform(0.0, 1.0, size=(32, 32, 3)).astype(np.float32)
    # Include dark toe region (<= 0.04045)
    srgb[0, :5, :] = np.linspace(0.0, 0.05, 5, dtype=np.float32)[:, None]

    lin = srgb_to_linear(srgb)
    recovered = linear_to_srgb(lin)
    assert np.max(np.abs(recovered - srgb)) < 1e-5


def test_linear_intrinsic_recomposition_check() -> None:
    albedo = np.full((16, 16, 3), 0.6, dtype=np.float32)
    shading = np.full((16, 16, 3), 0.5, dtype=np.float32)
    target = albedo * shading
    alpha = np.zeros((16, 16), dtype=np.float32)
    alpha[4:12, 4:12] = 1.0

    rmse = check_linear_recomposition(albedo, shading, target, alpha)
    assert rmse < 1e-6
