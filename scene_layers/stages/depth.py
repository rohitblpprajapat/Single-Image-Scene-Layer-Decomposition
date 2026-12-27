"""Stage 2: Dense Depth Estimation & Near-to-Far Depth Ordering with Tie Resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

from scene_layers.config import DepthConfig
from scene_layers.schema import LayerCategory
from scene_layers.stages.semantic import SemanticRegion
from scene_layers.utils import (
    dilate_mask,
    erode_mask,
    release_torch_memory,
    resolve_device,
    resolve_torch_dtype,
)


@dataclass
class OrderedLayerPlan:
    """A semantic region assigned a strict near -> far z_index and median depth."""

    z_index: int
    region: SemanticRegion
    median_depth: float  # Normalized [0.0 = nearest, 1.0 = farthest]


def normalize_inverse_depth_to_distance(inv_depth: np.ndarray) -> np.ndarray:
    """Convert disparity/inverse depth (larger = closer) to normalized [0.0=near, 1.0=far] distance."""
    arr = np.asarray(inv_depth, dtype=np.float32)
    d_min = float(np.nanmin(arr))
    d_max = float(np.nanmax(arr))
    if d_max - d_min < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    norm_inv = (arr - d_min) / (d_max - d_min)
    return np.clip(1.0 - norm_inv, 0.0, 1.0).astype(np.float32)


def _shared_boundary_occlusion_preference(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    depth_map: np.ndarray,
    band_px: int = 5,
) -> int:
    """Return -1 if A occludes B (A nearer), +1 if B occludes A, 0 if inconclusive.

    Computes depth values just inside A vs just inside B within their shared boundary band,
    as well as bounding-box bottom contact heuristic (higher y_max = nearer on ground plane).
    """
    band_a = dilate_mask(mask_a, band_px)
    band_b = dilate_mask(mask_b, band_px)
    shared = np.logical_and(band_a, band_b)
    if not shared.any():
        return 0

    edge_a = np.logical_and(shared, mask_a)
    edge_b = np.logical_and(shared, mask_b)
    if edge_a.any() and edge_b.any():
        med_a = float(np.median(depth_map[edge_a]))
        med_b = float(np.median(depth_map[edge_b]))
        if abs(med_a - med_b) > 1e-4:
            return -1 if med_a < med_b else 1

    # Ground-plane contact tie-breaker: larger y_max is closer to bottom edge
    ys_a = np.where(mask_a)[0]
    ys_b = np.where(mask_b)[0]
    if len(ys_a) > 0 and len(ys_b) > 0:
        ymax_a, ymax_b = int(ys_a.max()), int(ys_b.max())
        if ymax_a != ymax_b:
            return -1 if ymax_a > ymax_b else 1
    return 0


def order_regions_near_to_far(
    regions: Sequence[SemanticRegion],
    depth_map: np.ndarray,
    tie_tolerance: float = 0.02,
    erode_px: int = 4,
    boundary_band_px: int = 5,
) -> List[OrderedLayerPlan]:
    """Order semantic regions strictly near -> far (z_index = 0..K-1) with tie resolution."""
    if not regions:
        return []

    depths: List[float] = []
    for reg in regions:
        core = erode_mask(reg.mask, erode_px)
        vals = depth_map[core]
        depths.append(float(np.median(vals)) if vals.size > 0 else 1.0)

    indices = list(range(len(regions)))
    # Initial sort: things strictly precede stuff; within stuff, residual_bg is always last;
    # primary key within each group is median_depth ascending (0.0=near -> 1.0=far).
    indices.sort(
        key=lambda i: (
            0 if regions[i].category == LayerCategory.THING else 1,
            1 if (regions[i].category == LayerCategory.STUFF and regions[i].label == "residual_bg") else 0,
            depths[i],
            -int(regions[i].mask.sum()),
        )
    )

    # Local pairwise tie-breaker passes within the same category (never move stuff before thing or residual_bg)
    for _ in range(len(indices)):
        swapped = False
        for pos in range(len(indices) - 1):
            i, j = indices[pos], indices[pos + 1]
            ri, rj = regions[i], regions[j]
            if ri.category != rj.category:
                continue
            if ri.label == "residual_bg" or rj.label == "residual_bg":
                continue
            if abs(depths[i] - depths[j]) > tie_tolerance:
                continue
            pref = _shared_boundary_occlusion_preference(
                ri.mask, rj.mask, depth_map, band_px=boundary_band_px
            )
            if pref > 0:
                indices[pos], indices[pos + 1] = j, i
                swapped = True
        if not swapped:
            break

    return [
        OrderedLayerPlan(z_index=z, region=regions[idx], median_depth=depths[idx])
        for z, idx in enumerate(indices)
    ]


class DepthEstimator:
    """Stage 2 runner: Depth Anything V2 dense depth + near-to-far ordering."""

    def __init__(self, config: DepthConfig, device: str = "auto", dtype: str = "float16") -> None:
        self.config = config
        self.device = resolve_device(device)
        self.dtype_name = dtype

    def estimate_depth(self, image: Image.Image) -> np.ndarray:
        """Predict normalized float32 dense depth map [0.0=near, 1.0=far]."""
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        rgb = image.convert("RGB")
        w, h = rgb.size
        dtype = resolve_torch_dtype(self.dtype_name, self.device)

        processor = AutoImageProcessor.from_pretrained(self.config.model_id)
        model = AutoModelForDepthEstimation.from_pretrained(
            self.config.model_id, torch_dtype=dtype
        ).to(self.device)
        model.eval()
        try:
            inputs = processor(images=rgb, return_tensors="pt").to(self.device)
            if dtype != torch.float32:
                inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
            with torch.no_grad():
                outputs = model(**inputs)
                predicted = outputs.predicted_depth
            interp = torch.nn.functional.interpolate(
                predicted.unsqueeze(1).float(),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze()
            inv_depth = interp.detach().cpu().numpy().astype(np.float32)
            return normalize_inverse_depth_to_distance(inv_depth)
        finally:
            del model, processor
            release_torch_memory()

    def run(
        self, image: Image.Image, regions: Sequence[SemanticRegion]
    ) -> Tuple[np.ndarray, List[OrderedLayerPlan]]:
        """Estimate depth map and resolve near-to-far layer ordering."""
        depth_map = self.estimate_depth(image)
        ordered = order_regions_near_to_far(
            regions,
            depth_map=depth_map,
            tie_tolerance=self.config.tie_tolerance,
            erode_px=self.config.erode_px,
            boundary_band_px=self.config.boundary_band_px,
        )
        return depth_map, ordered
