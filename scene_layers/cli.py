"""CLI entrypoint for single-image layer decomposition and benchmarking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer

from scene_layers.config import load_config
from scene_layers.eval.benchmark import run_benchmark
from scene_layers.pipeline import run_pipeline

app = typer.Typer(help="Single-Image Layered Representation Pipeline CLI.")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _collect_images(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    raise typer.BadParameter(f"Input path does not exist: {target}")


@app.command()
def decompose(
    input_path: Path = typer.Argument(..., help="Input image file or directory of images."),
    config_path: Optional[Path] = typer.Option(None, "--config", help="Optional YAML config path."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", help="Root outputs directory."),
    backend: Optional[str] = typer.Option(
        None,
        "--backend",
        help="Stage 3 backend: objectclear | matte_inpaint | qwen_layered | layerdecomp.",
    ),
    queries: Optional[str] = typer.Option(
        None,
        "--queries",
        help="Dot- or comma-separated open-vocabulary queries (e.g., 'person, hat, chair').",
    ),
    export_psd: bool = typer.Option(True, "--export-psd/--no-export-psd", help="Export output.psd."),
    intrinsic: bool = typer.Option(
        False, "--intrinsic/--no-intrinsic", help="Enable Phase 3 albedo/shading decomposition."
    ),
    lpips: bool = typer.Option(False, "--lpips", help="Compute LPIPS recomposition metric."),
) -> None:
    """Decompose one or more RGB images into ordered RGBA layers + manifest.json."""
    cfg = load_config(config_path)
    if output_dir is not None:
        cfg.output_dir = str(output_dir)
    if backend is not None:
        cfg.amodal.backend = backend
    cfg.export_psd = export_psd
    cfg.enable_intrinsic = intrinsic

    parsed_queries: Optional[List[str]] = None
    if queries:
        sep = "," if "," in queries else "."
        parsed_queries = [q.strip() for q in queries.split(sep) if q.strip()]

    images = _collect_images(input_path)
    if not images:
        raise typer.BadParameter(f"No supported images found in {input_path}")

    for img_path in images:
        manifest, stats = run_pipeline(
            img_path, cfg, queries=parsed_queries, compute_lpips=lpips
        )
        m = manifest.recomposite_metrics
        psnr_str = f"{m.psnr:.2f} dB" if m else "n/a"
        typer.echo(
            f"[done] {manifest.image_id}: {len(manifest.layers)} layers "
            f"(PSNR={psnr_str}, total={stats.total_seconds:.2f}s) -> "
            f"{Path(cfg.output_dir) / manifest.image_id}"
        )


@app.command("eval")
def evaluate(
    dataset_dir: Path = typer.Argument(..., help="Directory of test RGB images (and optional *_depth.npy)."),
    backends: str = typer.Option(
        "objectclear,matte_inpaint",
        "--backends",
        help="Comma-separated Stage 3 backends to benchmark.",
    ),
    output_dir: Path = typer.Option(Path("outputs/benchmarks"), "--output-dir"),
    config_path: Optional[Path] = typer.Option(None, "--config"),
    lpips: bool = typer.Option(False, "--lpips"),
) -> None:
    """Benchmark Stage 3 backends on recomposition fidelity, ordering agreement, and VRAM."""
    cfg = load_config(config_path)
    backend_list = [b.strip() for b in backends.split(",") if b.strip()]
    summary = run_benchmark(
        dataset_dir=dataset_dir,
        backends=backend_list,
        base_config=cfg,
        output_dir=output_dir,
        compute_lpips=lpips,
    )
    typer.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
