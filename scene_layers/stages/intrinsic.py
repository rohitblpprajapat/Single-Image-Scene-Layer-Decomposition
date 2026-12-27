"""Stage 5 (Phase 3 Stretch Goal): Intrinsic Albedo & Shading Decomposition."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from PIL import Image

from scene_layers.color import float_to_uint8, linear_to_srgb, srgb_to_linear, uint8_to_float
from scene_layers.config import IntrinsicConfig
from scene_layers.stages.amodal import DecomposedLayer
from scene_layers.utils import release_torch_memory, resolve_device, resolve_torch_dtype


def check_linear_recomposition(
    albedo_linear: np.ndarray,
    shading_linear: np.ndarray,
    target_linear: np.ndarray,
    alpha_mask: np.ndarray,
) -> float:
    """Compute masked RMSE of I_linear = A * S in linear radiance space."""
    valid = alpha_mask > 0.1
    if not valid.any():
        return 0.0
    recon = np.clip(albedo_linear * shading_linear, 0.0, 1.0)
    diff = (recon[valid] - target_linear[valid]) ** 2
    return float(np.sqrt(np.mean(diff)))


class IntrinsicDecomposer:
    """Phase 3 per-layer albedo & shading extractor using linear-radiance normalization."""

    def __init__(self, config: IntrinsicConfig, device: str = "auto", dtype: str = "float16") -> None:
        self.config = config
        self.device = resolve_device(device)
        self.dtype_name = dtype

    def run(self, layers: Sequence[DecomposedLayer]) -> Tuple[Sequence[DecomposedLayer], float]:
        """Populate layer.albedo and layer.shading on each layer; return mean linear RMSE."""
        import torch
        from diffusers import DiffusionPipeline

        dtype = resolve_torch_dtype(self.dtype_name, self.device)
        pipe = DiffusionPipeline.from_pretrained(
            self.config.model_id, torch_dtype=dtype
        ).to(self.device)
        rmses = []
        try:
            for layer in layers:
                rgba_arr = uint8_to_float(np.asarray(layer.rgba.convert("RGBA")))
                alpha = rgba_arr[..., 3]
                rgb_srgb = rgba_arr[..., :3]
                rgb_linear = srgb_to_linear(rgb_srgb)

                # Run intrinsic pipeline on sRGB image; normalize outputs toward linear radiance
                with torch.inference_mode():
                    out = pipe(
                        layer.rgba.convert("RGB"),
                        num_inference_steps=self.config.num_inference_steps,
                        ensemble_size=self.config.ensemble_size,
                    )

                albedo_arr = uint8_to_float(np.asarray(out.albedo.convert("RGB")))
                shading_arr = uint8_to_float(np.asarray(out.shading.convert("RGB")))
                albedo_lin = srgb_to_linear(albedo_arr)
                shading_lin = srgb_to_linear(shading_arr)

                rmses.append(check_linear_recomposition(albedo_lin, shading_lin, rgb_linear, alpha))

                alpha_u8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
                albedo_srgb_u8 = float_to_uint8(linear_to_srgb(albedo_lin))
                shading_srgb_u8 = float_to_uint8(linear_to_srgb(shading_lin))

                layer.albedo = Image.fromarray(np.dstack([albedo_srgb_u8, alpha_u8]), mode="RGBA")
                layer.shading = Image.fromarray(np.dstack([shading_srgb_u8, alpha_u8]), mode="RGBA")
        finally:
            del pipe
            release_torch_memory()

        mean_rmse = float(np.mean(rmses)) if rmses else 0.0
        return layers, mean_rmse
