"""Shared runtime, device, memory-cleanup, and mask-geometry utilities."""

from __future__ import annotations

import gc
from typing import Tuple

import numpy as np
from scipy import ndimage


def resolve_device(requested: str = "auto") -> str:
    """Resolve execution device ('cuda' or 'cpu') safely without importing torch eagerly if absent."""
    if requested in ("cuda", "cpu"):
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def resolve_torch_dtype(dtype_name: str, device: str):
    """Map config dtype string to torch.dtype, clamping half types to float32 on CPU."""
    import torch

    if device == "cpu":
        return torch.float32
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(dtype_name.lower(), torch.float16)


def release_torch_memory() -> None:
    """Release Python and CUDA cached memory between isolated pipeline stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def get_peak_vram_mb() -> float:
    """Return peak allocated CUDA memory in MB, or 0.0 on CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except ImportError:
        pass
    return 0.0


def reset_peak_vram() -> None:
    """Reset CUDA peak memory counter before benchmarking a stage."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def mask_to_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Return inclusive-exclusive [x1, y1, x2, y2] bbox for a 2D boolean/alpha mask."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def dilate_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Dilate a 2D boolean mask by circular/square radius_px."""
    if radius_px <= 0:
        return mask.astype(bool)
    size = 2 * radius_px + 1
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    structure = (x * x + y * y) <= (radius_px * radius_px)
    if structure.shape != (size, size):
        structure = np.ones((size, size), dtype=bool)
    return ndimage.binary_dilation(mask.astype(bool), structure=structure)


def erode_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Erode a 2D boolean mask by radius_px, falling back to input if it vanishes."""
    if radius_px <= 0:
        return mask.astype(bool)
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    structure = (x * x + y * y) <= (radius_px * radius_px)
    eroded = ndimage.binary_erosion(mask.astype(bool), structure=structure)
    return eroded if eroded.any() else mask.astype(bool)
