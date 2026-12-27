"""Unit tests for analytical shadow extraction, Porter-Duff recomposition, PSD/JSON export, and demo edits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from psd_tools import PSDImage

from scene_layers.color import porter_duff_over
from scene_layers.schema import LayerCategory, Manifest
from scene_layers.stages.amodal import DecomposedLayer, extract_shadow_aware_rgba
from scene_layers.stages.composite import compute_recomposite_metrics, recomposite_layers
from scene_layers.stages.export import export_artifacts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from demo_edit import apply_layer_edit  # noqa: E402


def test_analytical_shadow_extraction_exact_recomposition() -> None:
    h, w = 64, 64
    # Textured sunlit ground plane (clean background)
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    clean_bg = np.stack(
        [
            0.75 + 0.1 * np.sin(x_grid * 0.2),
            0.70 + 0.1 * np.cos(y_grid * 0.2),
            0.60 * np.ones_like(x_grid),
        ],
        axis=-1,
    )

    # Foreground sphere + soft tinted cast shadow on the ground
    obj_alpha = np.zeros((h, w), dtype=np.float32)
    obj_mask = ((x_grid - 24) ** 2 + (y_grid - 24) ** 2) <= 10 ** 2
    obj_alpha[obj_mask] = 1.0

    shadow_mask = ((x_grid - 36) ** 2 / 14 ** 2 + (y_grid - 34) ** 2 / 8 ** 2) <= 1.0
    shadow_atten = np.where(shadow_mask & (~obj_mask), 0.55, 1.0).astype(np.float32)

    canvas = clean_bg * shadow_atten[..., None]
    canvas[obj_mask] = np.array([0.85, 0.2, 0.15], dtype=np.float32)

    fg_rgba_u8 = extract_shadow_aware_rgba(
        canvas_rgb=canvas,
        clean_bg_rgb=clean_bg,
        obj_alpha=obj_alpha,
        halo_px=30,
        luma_threshold=0.05,
    )
    fg_rgba = fg_rgba_u8.astype(np.float32) / 255.0
    bg_rgba = np.concatenate([clean_bg, np.ones((h, w, 1), dtype=np.float32)], axis=-1)

    recomp = porter_duff_over(fg_rgba, bg_rgba)[..., :3]
    rmse = float(np.sqrt(np.mean((recomp - canvas) ** 2)))
    assert rmse < 0.02
    # Shadow skirt must carry non-zero alpha outside the object core
    assert fg_rgba[34, 38, 3] > 0.25


def test_export_recomposite_psd_and_downstream_edits(tmp_path: Path) -> None:
    w, h = 64, 64
    bg_arr = np.full((h, w, 4), [180, 200, 220, 255], dtype=np.uint8)
    mid_arr = np.zeros((h, w, 4), dtype=np.uint8)
    mid_arr[10:40, 25:55] = [60, 140, 80, 255]
    fg_arr = np.zeros((h, w, 4), dtype=np.uint8)
    fg_arr[20:52, 8:32] = [220, 70, 50, 255]
    # Add soft cast shadow to fg layer
    fg_arr[42:56, 32:44] = [0, 0, 0, 110]

    layers = [
        DecomposedLayer(
            z_index=0,
            label="box_fg",
            category=LayerCategory.THING,
            confidence=0.95,
            bbox=(8, 20, 44, 56),
            median_depth=0.2,
            source_model="objectclear",
            rgba=Image.fromarray(fg_arr, mode="RGBA"),
        ),
        DecomposedLayer(
            z_index=1,
            label="box_mid",
            category=LayerCategory.THING,
            confidence=0.9,
            bbox=(25, 10, 55, 40),
            median_depth=0.5,
            source_model="objectclear",
            rgba=Image.fromarray(mid_arr, mode="RGBA"),
        ),
        DecomposedLayer(
            z_index=2,
            label="wall",
            category=LayerCategory.STUFF,
            confidence=0.99,
            bbox=(0, 0, w, h),
            median_depth=0.9,
            source_model="lama_background_plane",
            rgba=Image.fromarray(bg_arr, mode="RGBA"),
        ),
    ]

    gt_rgb = recomposite_layers([l.rgba for l in layers])
    metrics = compute_recomposite_metrics(gt_rgb, gt_rgb)
    assert metrics.psnr >= 90.0

    depth_map = np.full((h, w), 0.9, dtype=np.float32)
    depth_map[10:40, 25:55] = 0.5
    depth_map[20:52, 8:32] = 0.2

    manifest = export_artifacts(
        image_id="synthetic_scene",
        domain="photorealistic_mixed",
        width=w,
        height=h,
        layers=layers,
        depth_map=depth_map,
        preview_recomposite=gt_rgb,
        metrics=metrics,
        output_root=tmp_path,
        export_psd=True,
    )

    out_dir = tmp_path / "synthetic_scene"
    assert (out_dir / "layer_00.png").exists()
    assert (out_dir / "layer_01.png").exists()
    assert (out_dir / "layer_02.png").exists()
    assert (out_dir / "depth_map.npy").exists()
    assert (out_dir / "preview_recomposite.png").exists()
    assert (out_dir / "output.psd").exists()
    assert (out_dir / "manifest.json").exists()

    loaded_depth = np.load(out_dir / "depth_map.npy")
    assert loaded_depth.dtype == np.float32 and loaded_depth.shape == (h, w)

    parsed = Manifest.model_validate(json.loads((out_dir / "manifest.json").read_text()))
    assert parsed.psd_file == "output.psd"
    assert [m.z_index for m in parsed.layers] == [0, 1, 2]

    # Verify PSD layer order is bottom-to-top (far -> near)
    psd = PSDImage.open(str(out_dir / "output.psd"))
    assert [layer.name for layer in psd] == ["02_wall", "01_box_mid", "00_box_fg"]

    # Verify downstream move, delete, recolor
    del_path = apply_layer_edit(out_dir / "manifest.json", "delete", 0, out_dir / "del.png")
    move_path = apply_layer_edit(
        out_dir / "manifest.json", "move", 0, out_dir / "move.png", dx=12, dy=-4
    )
    recolor_path = apply_layer_edit(
        out_dir / "manifest.json", "recolor", 0, out_dir / "recolor.png", hue_shift=0.4
    )
    assert del_path.exists() and move_path.exists() and recolor_path.exists()

    # Deleting layer 0 removes both fg box and its cast shadow cleanly
    del_arr = np.asarray(Image.open(del_path))
    assert tuple(del_arr[50, 15]) == (180, 200, 220, )
