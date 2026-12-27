"""Color-space normalization and straight-alpha compositing primitives."""

from __future__ import annotations

import numpy as np


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert float32 sRGB values in [0, 1] to linear radiance (IEC 61966-2-1)."""
    arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    return np.where(
        arr <= 0.04045,
        arr / 12.92,
        np.power((arr + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def linear_to_srgb(linear_rgb: np.ndarray) -> np.ndarray:
    """Convert float32 linear radiance in [0, 1] to sRGB (IEC 61966-2-1)."""
    arr = np.clip(np.asarray(linear_rgb, dtype=np.float32), 0.0, 1.0)
    return np.where(
        arr <= 0.0031308,
        arr * 12.92,
        1.055 * np.power(arr, 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def uint8_to_float(img: np.ndarray) -> np.ndarray:
    """Normalize uint8 image array to float32 in [0, 1]."""
    return np.asarray(img, dtype=np.float32) / 255.0


def float_to_uint8(img: np.ndarray) -> np.ndarray:
    """Quantize float image in [0, 1] to uint8 with rounding."""
    return np.clip(np.round(np.asarray(img, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)


def porter_duff_over(fg_rgba: np.ndarray, bg_rgba: np.ndarray) -> np.ndarray:
    """Composite straight-alpha fg_rgba over straight-alpha bg_rgba in [0, 1] float32.

    Uses standard Porter-Duff 'over' and un-premultiplies cleanly where output alpha > 0.
    """
    fg = np.asarray(fg_rgba, dtype=np.float32)
    bg = np.asarray(bg_rgba, dtype=np.float32)

    fg_rgb, fg_a = fg[..., :3], fg[..., 3:4]
    bg_rgb, bg_a = bg[..., :3], bg[..., 3:4]

    out_a = fg_a + bg_a * (1.0 - fg_a)
    premul_rgb = fg_rgb * fg_a + bg_rgb * bg_a * (1.0 - fg_a)

    safe_a = np.maximum(out_a, 1e-6)
    out_rgb = np.where(out_a > 1e-6, premul_rgb / safe_a, 0.0)
    out_rgb = np.clip(out_rgb, 0.0, 1.0)
    out_a = np.clip(out_a, 0.0, 1.0)
    return np.concatenate([out_rgb, out_a], axis=-1).astype(np.float32)
