"""Locked schema, layer rules, and ordering contracts for scene layer decomposition."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from typing_extensions import Literal

from pydantic import BaseModel, Field, model_validator


class OrderingConvention(str, Enum):
    """Depth ordering convention for all exported layer stacks."""

    NEAR_TO_FAR = "near_to_far"  # z_index = 0 is closest to camera


class LayerCategory(str, Enum):
    """Semantic grouping distinction between discrete objects and background planes."""

    THING = "thing"
    STUFF = "stuff"


class ColorSpace(str, Enum):
    """Color encoding used during compositing and intrinsic decomposition."""

    SRGB = "srgb"
    LINEAR_RGB = "linear_rgb"


class LayerRules(BaseModel):
    """Explicit schema rules locked before running any decomposition stage."""

    ordering_convention: OrderingConvention = OrderingConvention.NEAR_TO_FAR
    granularity_rule: str = (
        "Foreground 'things' (people, vehicles, furniture, animals) get individual "
        "instance layers; accessories stay merged with parent instance unless "
        "explicitly queried; 'stuff' (sky, walls, floor, ground) merges into "
        "depth-ordered background planes."
    )
    shadow_ownership_rule: str = (
        "Causal cast shadows and reflections travel with the casting foreground "
        "object (via ObjectClear effect-aware peel + shadow-alpha extraction, or "
        "LayerDecomp when available) rather than being baked into the ground plane."
    )
    color_space_rule: str = (
        "Inputs/outputs for intrinsic decomposition are normalized toward linear "
        "radiance before I = A * S recomposition and encoded back to sRGB for PNG export."
    )


class LayerFiles(BaseModel):
    """Relative file paths (within outputs/<image_id>/) for a single layer."""

    rgba: str
    albedo: Optional[str] = None
    shading: Optional[str] = None


class LayerMetadata(BaseModel):
    """Metadata emitted for each layer entry in manifest.json."""

    z_index: int = Field(ge=0)
    label: str
    category: LayerCategory
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: Tuple[int, int, int, int]  # [x1, y1, x2, y2] in pixel coordinates
    median_depth: float  # Normalized [0.0=near, 1.0=far]
    blend_mode: Literal["normal"] = "normal"
    source_model: str
    files: LayerFiles


class RecompositeMetrics(BaseModel):
    """Forward alpha-composited verification metrics against original RGB input."""

    psnr: float
    ssim: float
    lpips: Optional[float] = None
    rmse: float


class Manifest(BaseModel):
    """Top-level manifest.json contract for each decomposed input image."""

    image_id: str
    domain: str = "photorealistic_mixed"
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    depth_map_file: str = "depth_map.npy"
    preview_recomposite_file: str = "preview_recomposite.png"
    psd_file: Optional[str] = None
    rules: LayerRules = Field(default_factory=LayerRules)
    recomposite_metrics: Optional[RecompositeMetrics] = None
    layers: List[LayerMetadata]

    @model_validator(mode="after")
    def validate_z_order(self) -> "Manifest":
        """Enforce contiguous near -> far z_index ordering (0..K-1)."""
        expected = list(range(len(self.layers)))
        actual = [layer.z_index for layer in self.layers]
        if actual != expected:
            raise ValueError(
                "z_index must be contiguous near->far "
                f"{expected}, got {actual}"
            )
        return self


def reverse_back_to_front_stack(layers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Reverse far->near baseline stacks (e.g., Qwen-Image-Layered) to near->far (0..K-1)."""
    reversed_layers = [dict(item) for item in reversed(layers)]
    for idx, item in enumerate(reversed_layers):
        item["z_index"] = idx
    return reversed_layers
