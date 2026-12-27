"""Downstream editability demo: delete, move, or recolor a decomposed layer from manifest.json."""

from __future__ import annotations

import colorsys
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import typer
from PIL import Image

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scene_layers.schema import Manifest
from scene_layers.stages.composite import recomposite_layers

app = typer.Typer(help="Verify downstream object move, delete, and recolor on exported layers.")


def _shift_rgba(img: Image.Image, dx: int, dy: int) -> Image.Image:
    w, h = img.size
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    canvas.paste(img, (dx, dy))
    return canvas


def _recolor_rgba(img: Image.Image, hue_shift: float) -> Image.Image:
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = arr[..., :3]
    alpha = arr[..., 3:4]
    out_rgb = np.zeros_like(rgb)
    for y in range(rgb.shape[0]):
        for x in range(rgb.shape[1]):
            if alpha[y, x, 0] < 0.01:
                continue
            r, g, b = float(rgb[y, x, 0]), float(rgb[y, x, 1]), float(rgb[y, x, 2])
            h, s, v = colorsys.rgb_to_hsv(r, g, b)
            # Only shift saturated foreground pixels (keep neutral cast shadows untinted)
            if s > 0.12:
                h = (h + hue_shift) % 1.0
            out_rgb[y, x] = colorsys.hsv_to_rgb(h, s, v)
    out = np.concatenate([out_rgb, alpha], axis=-1)
    return Image.fromarray(np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8), mode="RGBA")


def apply_layer_edit(
    manifest_path: Path,
    op: str,
    z_index: int,
    output_path: Path,
    dx: int = 0,
    dy: int = 0,
    hue_shift: float = 0.35,
) -> Path:
    """Apply delete | move | recolor to layer z_index and recomposite."""
    manifest_dir = Path(manifest_path).parent
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = Manifest.model_validate(json.load(handle))

    edited_layers: List[Image.Image] = []
    for meta in sorted(manifest.layers, key=lambda m: m.z_index):
        img = Image.open(manifest_dir / meta.files.rgba).convert("RGBA")
        if meta.z_index == z_index:
            if op == "delete":
                continue
            if op == "move":
                img = _shift_rgba(img, dx=dx, dy=dy)
            elif op == "recolor":
                img = _recolor_rgba(img, hue_shift=hue_shift)
            else:
                raise ValueError(f"Unsupported op: {op}")
        edited_layers.append(img)

    rendered = recomposite_layers(edited_layers)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(output_path)
    return output_path


@app.command()
def main(
    manifest_path: Path = typer.Argument(..., help="Path to outputs/<image_id>/manifest.json"),
    op: str = typer.Option("delete", "--op", help="delete | move | recolor"),
    z: int = typer.Option(0, "--z", help="Target layer z_index (0 = nearest)"),
    dx: int = typer.Option(60, "--dx", help="Horizontal shift for move"),
    dy: int = typer.Option(0, "--dy", help="Vertical shift for move"),
    hue_shift: float = typer.Option(0.35, "--hue-shift", help="Hue shift [0, 1] for recolor"),
    out: Optional[Path] = None,
) -> None:
    target = out or manifest_path.parent / f"edit_{op}_z{z:02d}.png"
    saved = apply_layer_edit(
        manifest_path=manifest_path,
        op=op,
        z_index=z,
        output_path=target,
        dx=dx,
        dy=dy,
        hue_shift=hue_shift,
    )
    typer.echo(f"Saved edited render -> {saved}")


if __name__ == "__main__":
    app()
