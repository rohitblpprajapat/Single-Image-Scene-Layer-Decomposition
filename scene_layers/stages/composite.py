"""Stage 4a: Forward Alpha Recomposition & Fidelity Metrics."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage

from scene_layers.color import float_to_uint8, porter_duff_over, uint8_to_float
from scene_layers.schema import RecompositeMetrics


def recomposite_layers(layers_rgba: Sequence[Image.Image]) -> Image.Image:
    """Forward alpha-composite near -> far RGBA layers (index 0 = nearest, -1 = farthest).

    Composites back-to-front (from farthest layer K-1 up to nearest layer 0) using
    standard straight-alpha Porter-Duff 'over'.
    """
    if not layers_rgba:
        raise ValueError("Cannot recomposite an empty layer list.")

    w, h = layers_rgba[0].size
    canvas = np.zeros((h, w, 4), dtype=np.float32)

    for layer_img in reversed(layers_rgba):
        arr = uint8_to_float(np.asarray(layer_img.convert("RGBA")))
        canvas = porter_duff_over(arr, canvas)

    # Flatten onto black background if final alpha < 1
    rgb = np.clip(canvas[..., :3] * canvas[..., 3:4], 0.0, 1.0)
    return Image.fromarray(float_to_uint8(rgb), mode="RGB")


def _compute_ssim_numpy(a: np.ndarray, b: np.ndarray) -> float:
    """Compute mean structural similarity (SSIM) on [0, 1] float32 RGB arrays."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    scores = []
    for ch in range(3):
        x = a[..., ch]
        y = b[..., ch]
        mu_x = ndimage.gaussian_filter(x, sigma=1.5)
        mu_y = ndimage.gaussian_filter(y, sigma=1.5)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = ndimage.gaussian_filter(x * x, sigma=1.5) - mu_x2
        sigma_y2 = ndimage.gaussian_filter(y * y, sigma=1.5) - mu_y2
        sigma_xy = ndimage.gaussian_filter(x * y, sigma=1.5) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        ssim_map = num / np.maximum(den, 1e-8)
        scores.append(float(np.mean(ssim_map)))
    return float(np.mean(scores))


def compute_recomposite_metrics(
    target_rgb: Image.Image,
    recomposited_rgb: Image.Image,
    compute_lpips: bool = False,
) -> RecompositeMetrics:
    """Compute PSNR, SSIM, RMSE, and optional LPIPS between input RGB and recomposited RGB."""
    a = uint8_to_float(np.asarray(target_rgb.convert("RGB")))
    b = uint8_to_float(np.asarray(recomposited_rgb.convert("RGB").resize(target_rgb.size)))

    mse = float(np.mean((a - b) ** 2))
    rmse = float(np.sqrt(mse))
    psnr = 99.0 if mse < 1e-10 else float(10.0 * np.log10(1.0 / mse))
    ssim = _compute_ssim_numpy(a, b)

    lpips_val: Optional[float] = None
    if compute_lpips:
        try:
            import lpips  # type: ignore
            import torch

            loss_fn = lpips.LPIPS(net="alex")
            ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            with torch.no_grad():
                lpips_val = float(loss_fn(ta, tb).item())
        except Exception:
            lpips_val = None

    return RecompositeMetrics(psnr=psnr, ssim=ssim, lpips=lpips_val, rmse=rmse)
