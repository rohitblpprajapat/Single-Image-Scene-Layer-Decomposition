"""Stage-isolated end-to-end pipeline orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from PIL import Image

from scene_layers.config import PipelineConfig
from scene_layers.schema import Manifest
from scene_layers.stages.amodal import build_amodal_decomposer
from scene_layers.stages.composite import compute_recomposite_metrics, recomposite_layers
from scene_layers.stages.depth import DepthEstimator
from scene_layers.stages.export import export_artifacts
from scene_layers.stages.intrinsic import IntrinsicDecomposer
from scene_layers.stages.semantic import SemanticGrouper
from scene_layers.utils import get_peak_vram_mb, release_torch_memory, reset_peak_vram


@dataclass
class PipelineRunStats:
    """Timing and peak-memory telemetry collected across isolated pipeline stages."""

    stage_seconds: Dict[str, float]
    stage_peak_vram_mb: Dict[str, float]
    total_seconds: float


def _resize_if_needed(image: Image.Image, max_side: int) -> Image.Image:
    rgb = image.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if longest <= max_side:
        return rgb
    scale = float(max_side) / float(longest)
    new_w = max(8, int(round(w * scale / 8.0)) * 8)
    new_h = max(8, int(round(h * scale / 8.0)) * 8)
    return rgb.resize((new_w, new_h), Image.LANCZOS)


def run_pipeline(
    image_path: Path,
    config: PipelineConfig,
    image_id: Optional[str] = None,
    queries: Optional[Sequence[str]] = None,
    compute_lpips: bool = False,
) -> Tuple[Manifest, PipelineRunStats]:
    """Execute Stages 1 -> 2 -> 3 -> (optional 5) -> 4 with strict stage memory isolation."""
    src_path = Path(image_path)
    resolved_id = image_id or src_path.stem
    raw_img = Image.open(src_path).convert("RGB")
    rgb = _resize_if_needed(raw_img, config.amodal.max_side)
    width, height = rgb.size

    stage_seconds: Dict[str, float] = {}
    stage_vram: Dict[str, float] = {}
    t_all = time.perf_counter()

    # Stage 1: Semantic Grouping
    reset_peak_vram()
    t0 = time.perf_counter()
    grouper = SemanticGrouper(config.semantic, device=config.device, dtype=config.dtype)
    regions = grouper.run(rgb, queries=queries)
    del grouper
    release_torch_memory()
    stage_seconds["semantic"] = time.perf_counter() - t0
    stage_vram["semantic"] = get_peak_vram_mb()

    # Stage 2: Dense Depth & Ordering
    reset_peak_vram()
    t0 = time.perf_counter()
    depth_est = DepthEstimator(config.depth, device=config.device, dtype=config.dtype)
    depth_map, ordered_plan = depth_est.run(rgb, regions)
    del depth_est
    release_torch_memory()
    stage_seconds["depth"] = time.perf_counter() - t0
    stage_vram["depth"] = get_peak_vram_mb()

    # Stage 3: Amodal RGBA + Causal Effects
    reset_peak_vram()
    t0 = time.perf_counter()
    decomposer = build_amodal_decomposer(config.amodal, device=config.device, dtype=config.dtype)
    layers = decomposer.decompose(rgb, ordered_plan)
    del decomposer
    release_torch_memory()
    stage_seconds["amodal"] = time.perf_counter() - t0
    stage_vram["amodal"] = get_peak_vram_mb()

    # Stage 5 (Phase 3 Stretch): Intrinsic Albedo & Shading
    if config.enable_intrinsic:
        reset_peak_vram()
        t0 = time.perf_counter()
        intrinsic = IntrinsicDecomposer(config.intrinsic, device=config.device, dtype=config.dtype)
        layers, _ = intrinsic.run(layers)
        del intrinsic
        release_torch_memory()
        stage_seconds["intrinsic"] = time.perf_counter() - t0
        stage_vram["intrinsic"] = get_peak_vram_mb()

    # Stage 4: Forward Recomposition & Export
    t0 = time.perf_counter()
    preview = recomposite_layers([layer.rgba for layer in layers])
    metrics = compute_recomposite_metrics(rgb, preview, compute_lpips=compute_lpips)
    manifest = export_artifacts(
        image_id=resolved_id,
        domain=config.domain,
        width=width,
        height=height,
        layers=layers,
        depth_map=depth_map,
        preview_recomposite=preview,
        metrics=metrics,
        output_root=Path(config.output_dir),
        export_psd=config.export_psd,
    )
    stage_seconds["composite_export"] = time.perf_counter() - t0
    stage_vram["composite_export"] = get_peak_vram_mb()

    stats = PipelineRunStats(
        stage_seconds=stage_seconds,
        stage_peak_vram_mb=stage_vram,
        total_seconds=time.perf_counter() - t_all,
    )
    return manifest, stats
