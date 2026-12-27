"""Stage 4b: Output Artifact Exporter (PNGs, depth_map.npy, preview_recomposite.png, output.psd, manifest.json)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image

from scene_layers.schema import (
    LayerFiles,
    LayerMetadata,
    LayerRules,
    Manifest,
    RecompositeMetrics,
)
from scene_layers.stages.amodal import DecomposedLayer


def export_psd_layers(
    layers: Sequence[DecomposedLayer],
    width: int,
    height: int,
    psd_path: Path,
) -> Optional[str]:
    """Export layers into a layered PSD ordered bottom-to-top (far -> near) for Photoshop."""
    try:
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
    except ImportError:
        warnings.warn("psd-tools not installed; skipping output.psd export.", RuntimeWarning)
        return None

    psd = PSDImage.new("RGBA", (width, height))
    # Photoshop stacks bottom-to-top: farthest layer (K-1) first, nearest (0) last on top
    for layer in sorted(layers, key=lambda item: item.z_index, reverse=True):
        safe_label = layer.label.replace("/", "_").replace(" ", "_")
        name = f"{layer.z_index:02d}_{safe_label}"
        rgba = layer.rgba.convert("RGBA")
        if rgba.size != (width, height):
            rgba = rgba.resize((width, height), Image.BILINEAR)
        layer_obj = PixelLayer.frompil(rgba, psd, name=name)
        layer_obj.name = name
        if layer_obj not in psd:
            psd.append(layer_obj)

    psd.save(str(psd_path))
    return psd_path.name


def export_artifacts(
    image_id: str,
    domain: str,
    width: int,
    height: int,
    layers: Sequence[DecomposedLayer],
    depth_map: np.ndarray,
    preview_recomposite: Image.Image,
    metrics: Optional[RecompositeMetrics],
    output_root: Path,
    export_psd: bool = True,
) -> Manifest:
    """Write the per-image artifact contract to outputs/<image_id>/ and validate manifest.json."""
    out_dir = Path(output_root) / image_id
    out_dir.mkdir(parents=True, exist_ok=True)

    sorted_layers = sorted(layers, key=lambda item: item.z_index)
    layer_metas: List[LayerMetadata] = []

    for layer in sorted_layers:
        rgba_filename = f"layer_{layer.z_index:02d}.png"
        layer.rgba.convert("RGBA").save(out_dir / rgba_filename)

        albedo_filename: Optional[str] = None
        if layer.albedo is not None:
            albedo_filename = f"layer_{layer.z_index:02d}_albedo.png"
            layer.albedo.convert("RGBA").save(out_dir / albedo_filename)

        shading_filename: Optional[str] = None
        if layer.shading is not None:
            shading_filename = f"layer_{layer.z_index:02d}_shading.png"
            layer.shading.convert("RGBA").save(out_dir / shading_filename)

        layer_metas.append(
            LayerMetadata(
                z_index=layer.z_index,
                label=layer.label,
                category=layer.category,
                confidence=float(np.clip(layer.confidence, 0.0, 1.0)),
                bbox=layer.bbox,
                median_depth=float(layer.median_depth),
                blend_mode="normal",
                source_model=layer.source_model,
                files=LayerFiles(
                    rgba=rgba_filename,
                    albedo=albedo_filename,
                    shading=shading_filename,
                ),
            )
        )

    depth_filename = "depth_map.npy"
    np.save(out_dir / depth_filename, np.asarray(depth_map, dtype=np.float32))

    preview_filename = "preview_recomposite.png"
    preview_recomposite.convert("RGB").save(out_dir / preview_filename)

    psd_filename: Optional[str] = None
    if export_psd:
        psd_filename = export_psd_layers(
            sorted_layers, width=width, height=height, psd_path=out_dir / "output.psd"
        )

    manifest = Manifest(
        image_id=image_id,
        domain=domain,
        width=width,
        height=height,
        depth_map_file=depth_filename,
        preview_recomposite_file=preview_filename,
        psd_file=psd_filename,
        rules=LayerRules(),
        recomposite_metrics=metrics,
        layers=layer_metas,
    )

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest.model_dump(mode="json"), handle, indent=2)

    return manifest
