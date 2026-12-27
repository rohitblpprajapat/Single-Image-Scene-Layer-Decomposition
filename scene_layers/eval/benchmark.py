"""Benchmark suite comparing layer decomposition backends on fidelity, ordering, and VRAM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.stats import kendalltau

from scene_layers.config import PipelineConfig
from scene_layers.pipeline import run_pipeline
from scene_layers.schema import Manifest


def compute_depth_kendall_tau(manifest: Manifest, gt_depth_map: np.ndarray) -> float:
    """Compute Kendall's tau between predicted z_index (near->far) and GT masked median depth."""
    if len(manifest.layers) < 2:
        return 1.0
    pred_order = [layer.z_index for layer in manifest.layers]
    gt_depths: List[float] = []
    h, w = gt_depth_map.shape
    for layer in manifest.layers:
        x1, y1, x2, y2 = layer.bbox
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, max(x1c + 1, x2)), min(h, max(y1c + 1, y2))
        crop = gt_depth_map[y1c:y2c, x1c:x2c]
        gt_depths.append(float(np.median(crop)) if crop.size else 1.0)
    tau, _ = kendalltau(pred_order, gt_depths)
    return 0.0 if np.isnan(tau) else float(tau)


def run_benchmark(
    dataset_dir: Path,
    backends: Sequence[str],
    base_config: PipelineConfig,
    output_dir: Path,
    compute_lpips: bool = False,
) -> Dict[str, Any]:
    """Run all configured backends over dataset_dir and emit benchmark_summary.json."""
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    images = sorted(p for p in Path(dataset_dir).iterdir() if p.suffix.lower() in exts)
    if not images:
        raise ValueError(f"No images found in {dataset_dir}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"backends": {}}

    for backend in backends:
        cfg = base_config.model_copy(deep=True)
        cfg.amodal.backend = backend
        cfg.output_dir = str(output_dir / backend)

        psnrs: List[float] = []
        ssims: List[float] = []
        lpips_vals: List[float] = []
        taus: List[float] = []
        runtimes: List[float] = []
        peak_vrams: List[float] = []
        per_image: List[Dict[str, Any]] = []

        for img_path in images:
            manifest, stats = run_pipeline(img_path, cfg, compute_lpips=compute_lpips)
            m = manifest.recomposite_metrics
            gt_depth_path = img_path.with_name(f"{img_path.stem}_depth.npy")
            tau = (
                compute_depth_kendall_tau(manifest, np.load(gt_depth_path))
                if gt_depth_path.exists()
                else None
            )
            if m is not None:
                psnrs.append(m.psnr)
                ssims.append(m.ssim)
                if m.lpips is not None:
                    lpips_vals.append(m.lpips)
            if tau is not None:
                taus.append(tau)
            runtimes.append(stats.total_seconds)
            peak_vrams.append(max(stats.stage_peak_vram_mb.values() or [0.0]))
            per_image.append(
                {
                    "image_id": manifest.image_id,
                    "num_layers": len(manifest.layers),
                    "metrics": m.model_dump() if m else None,
                    "kendall_tau": tau,
                    "total_seconds": round(stats.total_seconds, 3),
                    "peak_vram_mb": round(peak_vrams[-1], 1),
                }
            )

        summary["backends"][backend] = {
            "num_images": len(images),
            "mean_psnr": float(np.mean(psnrs)) if psnrs else None,
            "mean_ssim": float(np.mean(ssims)) if ssims else None,
            "mean_lpips": float(np.mean(lpips_vals)) if lpips_vals else None,
            "mean_kendall_tau": float(np.mean(taus)) if taus else None,
            "mean_seconds": float(np.mean(runtimes)) if runtimes else None,
            "max_peak_vram_mb": float(np.max(peak_vrams)) if peak_vrams else None,
            "images": per_image,
        }

    with open(output_dir / "benchmark_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary
