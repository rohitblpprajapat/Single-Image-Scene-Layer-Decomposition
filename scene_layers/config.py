"""Typed configuration loader for the layered representation pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import yaml
from pydantic import BaseModel, Field


class SemanticConfig(BaseModel):
    """Stage 1 semantic grouping configuration."""

    oneformer_model_id: str = "shi-labs/oneformer_coco_swin_large"
    grounding_dino_model_id: str = "IDEA-Research/grounding-dino-base"
    sam_model_id: str = "facebook/sam-vit-huge"
    birefnet_model_id: str = "ZhengPeng7/BiRefNet"
    sam_backend: str = "sam_hq"  # sam_hq | sam_hf | sam2
    sam_hq_checkpoint: Optional[str] = None
    box_threshold: float = 0.32
    text_threshold: float = 0.25
    accessory_ioa_threshold: float = 0.75
    min_instance_area_ratio: float = 0.002
    default_queries: List[str] = Field(
        default_factory=lambda: [
            "person",
            "car",
            "bicycle",
            "dog",
            "cat",
            "chair",
            "table",
            "sofa",
            "bottle",
            "cup",
            "potted plant",
            "lamp",
            "backpack",
            "handbag",
        ]
    )


class DepthConfig(BaseModel):
    """Stage 2 dense depth estimation and tie-resolution configuration."""

    model_id: str = "depth-anything/Depth-Anything-V2-Large-hf"
    tie_tolerance: float = 0.02
    erode_px: int = 4
    boundary_band_px: int = 5


class AmodalConfig(BaseModel):
    """Stage 3 amodal RGBA & causal shadow extraction configuration."""

    backend: str = "objectclear"  # objectclear | matte_inpaint | qwen_layered | layerdecomp
    objectclear_model_id: str = "jixin0101/ObjectClear"
    birefnet_model_id: str = "ZhengPeng7/BiRefNet"
    qwen_layered_model_id: str = "Qwen/Qwen-Image-Layered"
    qwen_layers: int = 4
    qwen_resolution: int = 640
    mask_dilate_px: int = 15
    shadow_halo_px: int = 48
    shadow_luma_threshold: float = 0.06
    num_inference_steps: int = 20
    guidance_scale: float = 2.5
    max_side: int = 1024


class IntrinsicConfig(BaseModel):
    """Phase 3 intrinsic albedo/shading decomposition configuration."""

    model_id: str = "prs-eth/marigold-iid-lighting-v1-1"
    num_inference_steps: int = 4
    ensemble_size: int = 1


class PipelineConfig(BaseModel):
    """Top-level pipeline configuration."""

    domain: str = "photorealistic_mixed"
    output_dir: str = "outputs"
    export_psd: bool = True
    enable_intrinsic: bool = False
    device: str = "auto"  # auto | cuda | cpu
    dtype: str = "float16"  # float16 | bfloat16 | float32
    semantic: SemanticConfig = Field(default_factory=SemanticConfig)
    depth: DepthConfig = Field(default_factory=DepthConfig)
    amodal: AmodalConfig = Field(default_factory=AmodalConfig)
    intrinsic: IntrinsicConfig = Field(default_factory=IntrinsicConfig)


def load_config(config_path: Optional[Path] = None) -> PipelineConfig:
    """Load pipeline config from YAML, falling back to configs/default.yaml or defaults."""
    candidate = config_path
    if candidate is None:
        default_yaml = Path("configs/default.yaml")
        if default_yaml.exists():
            candidate = default_yaml
    if candidate is not None and Path(candidate).exists():
        with open(candidate, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        return PipelineConfig.model_validate(raw)
    return PipelineConfig()
