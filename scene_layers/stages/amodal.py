"""Stage 3: Amodal RGBA & Causal Effect Decomposition (ObjectClear, Matte+LaMa, Qwen-Layered)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

from scene_layers.config import AmodalConfig
from scene_layers.schema import LayerCategory, reverse_back_to_front_stack
from scene_layers.stages.depth import OrderedLayerPlan
from scene_layers.utils import dilate_mask, release_torch_memory, resolve_device, resolve_torch_dtype


@dataclass
class DecomposedLayer:
    """Decomposed RGBA layer ready for intrinsic stretch pass, recomposition, and export."""

    z_index: int
    label: str
    category: LayerCategory
    confidence: float
    bbox: Tuple[int, int, int, int]
    median_depth: float
    source_model: str
    rgba: Image.Image
    albedo: Optional[Image.Image] = None
    shading: Optional[Image.Image] = None


def extract_shadow_aware_rgba(
    canvas_rgb: np.ndarray,
    clean_bg_rgb: np.ndarray,
    obj_alpha: np.ndarray,
    halo_px: int = 48,
    luma_threshold: float = 0.06,
    attn_map: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Recover foreground RGBA including causal cast shadow/reflection from ObjectClear peel.

    In the proximity halo outside the object core (obj_alpha == 0) where clean_bg_rgb is
    strictly brighter than canvas_rgb (indicating a removed cast shadow), solves for a
    normal-blend Porter-Duff 'over' RGBA pixel (F, alpha_s) such that:
        (1 - alpha_s) * clean_bg_rgb + alpha_s * F == canvas_rgb
    with F guaranteed in [0, 1] across all RGB channels.
    """
    fg = np.clip(np.asarray(canvas_rgb, dtype=np.float32), 0.0, 1.0)
    bg = np.clip(np.asarray(clean_bg_rgb, dtype=np.float32), 0.0, 1.0)
    alpha_core = np.clip(np.asarray(obj_alpha, dtype=np.float32), 0.0, 1.0)

    core_bool = alpha_core > 0.1
    search_zone = np.logical_and(dilate_mask(core_bool, halo_px), ~core_bool)
    if attn_map is not None:
        attn = np.clip(np.asarray(attn_map, dtype=np.float32), 0.0, 1.0)
        search_zone = np.logical_and(search_zone, attn > 0.15)

    # Luminance drop identifies darkening cast shadow
    luma_fg = 0.2126 * fg[..., 0] + 0.7152 * fg[..., 1] + 0.0722 * fg[..., 2]
    luma_bg = 0.2126 * bg[..., 0] + 0.7152 * bg[..., 1] + 0.0722 * bg[..., 2]
    luma_drop = (luma_bg - luma_fg) / np.maximum(luma_bg, 0.05)

    is_shadow = np.logical_and(search_zone, luma_drop > luma_threshold)
    # Remove isolated single-pixel noise in shadow mask
    is_shadow = ndimage.binary_opening(is_shadow, structure=np.ones((3, 3), dtype=bool))

    ratio = np.clip(fg / np.maximum(bg, 1e-3), 0.0, 1.0)
    alpha_shadow = np.where(is_shadow, 1.0 - np.min(ratio, axis=-1), 0.0).astype(np.float32)
    # Smooth shadow edge slightly to prevent binary halo step
    alpha_shadow = ndimage.gaussian_filter(alpha_shadow, sigma=1.0) * is_shadow.astype(np.float32)
    alpha_shadow = np.clip(alpha_shadow, 0.0, 0.95)

    safe_a = np.maximum(alpha_shadow[..., None], 1e-5)
    shadow_rgb = np.where(
        alpha_shadow[..., None] > 1e-4,
        np.clip((fg - (1.0 - alpha_shadow[..., None]) * bg) / safe_a, 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    out_alpha = np.maximum(alpha_core, alpha_shadow)
    out_rgb = np.where(alpha_core[..., None] >= alpha_shadow[..., None], fg, shadow_rgb)
    rgba = np.concatenate([out_rgb, out_alpha[..., None]], axis=-1)
    return np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8)


class AmodalDecomposer(Protocol):
    """Protocol for Stage 3 amodal RGBA decomposition backends."""

    def decompose(
        self,
        image: Image.Image,
        ordered_plan: Sequence[OrderedLayerPlan],
    ) -> List[DecomposedLayer]:
        ...


class ObjectClearPeelAdapter:
    """Primary MVP backend: near -> far peel with ObjectClear + BiRefNet matting + LaMa stuff fill."""

    def __init__(self, config: AmodalConfig, device: str = "auto", dtype: str = "float16") -> None:
        self.config = config
        self.device = resolve_device(device)
        self.dtype_name = dtype

    def decompose(
        self,
        image: Image.Image,
        ordered_plan: Sequence[OrderedLayerPlan],
    ) -> List[DecomposedLayer]:
        rgb = image.convert("RGB")
        w, h = rgb.size
        things = [p for p in ordered_plan if p.region.category == LayerCategory.THING]
        stuffs = [p for p in ordered_plan if p.region.category == LayerCategory.STUFF]

        # Step 1: Refine object alphas with BiRefNet (if available), then release BiRefNet
        thing_alphas = self._compute_object_alphas(rgb, things)

        # Step 2: Iterative near -> far ObjectClear peel on things
        working_canvas = rgb
        decomposed_things: List[DecomposedLayer] = []
        if things:
            pipe, pipe_name = self._load_objectclear_or_sdxl_inpaint()
            try:
                for plan, alpha in zip(things, thing_alphas):
                    dilated = dilate_mask(plan.region.mask, self.config.mask_dilate_px)
                    clean_bg, attn_map = self._run_peel_step(pipe, working_canvas, dilated)

                    rgba_u8 = extract_shadow_aware_rgba(
                        canvas_rgb=np.asarray(working_canvas, dtype=np.float32) / 255.0,
                        clean_bg_rgb=np.asarray(clean_bg, dtype=np.float32) / 255.0,
                        obj_alpha=alpha,
                        halo_px=self.config.shadow_halo_px,
                        luma_threshold=self.config.shadow_luma_threshold,
                        attn_map=attn_map,
                    )
                    decomposed_things.append(
                        DecomposedLayer(
                            z_index=plan.z_index,
                            label=plan.region.label,
                            category=plan.region.category,
                            confidence=plan.region.confidence,
                            bbox=plan.region.bbox,
                            median_depth=plan.median_depth,
                            source_model=pipe_name,
                            rgba=Image.fromarray(rgba_u8, mode="RGBA"),
                        )
                    )
                    working_canvas = clean_bg
            finally:
                del pipe
                release_torch_memory()

        # Step 3: Partition clean working_canvas across ordered stuff planes (inpaint holes with LaMa)
        decomposed_stuffs = _build_stuff_layers_from_canvas(working_canvas, stuffs)
        merged = decomposed_things + decomposed_stuffs
        merged.sort(key=lambda item: item.z_index)
        return merged

    def _compute_object_alphas(
        self, rgb: Image.Image, things: Sequence[OrderedLayerPlan]
    ) -> List[np.ndarray]:
        if not things:
            return []
        try:
            alphas = _refine_masks_with_birefnet(
                rgb, [p.region.mask for p in things], self.config.birefnet_model_id, self.device
            )
            return alphas
        except Exception:
            # Fallback to anti-aliased binary mask if BiRefNet is unavailable
            return [
                ndimage.gaussian_filter(p.region.mask.astype(np.float32), sigma=0.75)
                for p in things
            ]

    def _load_objectclear_or_sdxl_inpaint(self):
        import os
        import sys
        import warnings
        import torch

        dtype = resolve_torch_dtype(self.dtype_name, self.device)
        try:
            extra_repo = os.environ.get(
                "OBJECTCLEAR_REPO",
                "/media/robotics/trinetra/scene_layers/third_party/ObjectClear",
            )
            if os.path.isdir(extra_repo) and extra_repo not in sys.path:
                sys.path.insert(0, extra_repo)
            from huggingface_hub import snapshot_download
            from safetensors.torch import load_file
            import torchvision.transforms as T
            from transformers import CLIPConfig, CLIPModel
            from objectclear.models.clip_image_encoder import CLIPImageEncoder  # type: ignore
            from objectclear.models.postfuse_module import PostfuseModule  # type: ignore
            from objectclear.pipelines import ObjectClearPipeline  # type: ignore

            use_fp16 = dtype == torch.float16
            ignore_patterns = ["*model.safetensors", "*model.bin"] if use_fp16 else ["*.fp16.safetensors", "*.fp16.bin"]
            local_path = snapshot_download(
                repo_id=self.config.objectclear_model_id,
                cache_dir=os.environ.get("HF_HOME"),
                ignore_patterns=ignore_patterns,
            )

            weight_name = "model.fp16.safetensors" if use_fp16 else "model.safetensors"
            clip_cfg = CLIPConfig.from_pretrained(local_path, subfolder="image_prompt_encoder")
            clip_model = CLIPModel(clip_cfg)
            clip_sd = load_file(os.path.join(local_path, "image_prompt_encoder", weight_name))
            clip_model.load_state_dict(clip_sd, strict=False)
            image_prompt_encoder = CLIPImageEncoder(
                clip_model.vision_model,
                clip_model.visual_projection,
                T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            )

            postfuse_module = PostfuseModule(embed_dim=2048, embed_dim_img=768)
            postfuse_sd = load_file(os.path.join(local_path, "postfuse_module", weight_name))
            postfuse_module.load_state_dict(postfuse_sd)

            pipe = super(ObjectClearPipeline, ObjectClearPipeline).from_pretrained(
                local_path,
                torch_dtype=dtype,
                image_prompt_encoder=image_prompt_encoder,
                postfuse_module=postfuse_module,
                variant="fp16" if use_fp16 else None,
            )
            pipe.apply_attention_guided_fusion = True
            pipe.to(device=self.device, dtype=dtype)
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            return pipe, "objectclear"
        except Exception as exc:
            warnings.warn(
                f"ObjectClearPipeline load failed ({exc!r}); falling back to sdxl_inpaint_fallback.",
                RuntimeWarning,
            )
            from diffusers import AutoPipelineForInpainting

            pipe = AutoPipelineForInpainting.from_pretrained(
                "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
                torch_dtype=dtype,
                variant="fp16" if dtype == torch.float16 else None,
            ).to(self.device)
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            return pipe, "sdxl_inpaint_fallback"

    def _run_peel_step(
        self, pipe, canvas: Image.Image, dilated_mask: np.ndarray
    ) -> Tuple[Image.Image, Optional[np.ndarray]]:
        import torch

        w, h = canvas.size
        mask_img = Image.fromarray((dilated_mask.astype(np.uint8) * 255), mode="L")
        generator = torch.Generator(device=self.device).manual_seed(42)

        # ObjectClear is trained on short-side=512 (multiples of 16)
        target_short = 512
        if min(w, h) < target_short:
            run_w = ((w + 15) // 16) * 16
            run_h = ((h + 15) // 16) * 16
        elif w < h:
            run_w = target_short
            run_h = ((int(h * target_short / w) + 15) // 16) * 16
        else:
            run_h = target_short
            run_w = ((int(w * target_short / h) + 15) // 16) * 16

        run_canvas = canvas.resize((run_w, run_h), Image.BICUBIC)
        run_mask = mask_img.resize((run_w, run_h), Image.NEAREST)

        kwargs = {
            "prompt": "remove the instance of object",
            "image": run_canvas,
            "mask_image": run_mask,
            "guidance_scale": self.config.guidance_scale,
            "num_inference_steps": self.config.num_inference_steps,
            "generator": generator,
            "height": run_h,
            "width": run_w,
        }
        if pipe.__class__.__name__ == "ObjectClearPipeline":
            kwargs["return_attn_map"] = False

        with torch.inference_mode():
            result = pipe(**kwargs)

        clean_bg = result.images[0].convert("RGB").resize((w, h), Image.BICUBIC)
        attn_map = None
        if hasattr(result, "attn_maps") and result.attn_maps:
            attn_pil = result.attn_maps[0].convert("L").resize((w, h), Image.BILINEAR)
            attn_map = np.asarray(attn_pil, dtype=np.float32) / 255.0
        return clean_bg, attn_map


class MatteInpaintAdapter:
    """Lightweight open-weight fallback/baseline: BiRefNet soft matting + LaMa inpainting."""

    def __init__(self, config: AmodalConfig, device: str = "auto", dtype: str = "float16") -> None:
        self.config = config
        self.device = resolve_device(device)
        self.dtype_name = dtype

    def decompose(
        self,
        image: Image.Image,
        ordered_plan: Sequence[OrderedLayerPlan],
    ) -> List[DecomposedLayer]:
        rgb = image.convert("RGB")
        things = [p for p in ordered_plan if p.region.category == LayerCategory.THING]
        stuffs = [p for p in ordered_plan if p.region.category == LayerCategory.STUFF]

        try:
            alphas = _refine_masks_with_birefnet(
                rgb, [p.region.mask for p in things], self.config.birefnet_model_id, self.device
            )
        except Exception:
            alphas = [p.region.mask.astype(np.float32) for p in things]

        working = rgb
        layers: List[DecomposedLayer] = []
        for plan, alpha in zip(things, alphas):
            fg_arr = np.asarray(working, dtype=np.uint8)
            a_u8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
            rgba = np.dstack([fg_arr, a_u8])
            layers.append(
                DecomposedLayer(
                    z_index=plan.z_index,
                    label=plan.region.label,
                    category=plan.region.category,
                    confidence=plan.region.confidence,
                    bbox=plan.region.bbox,
                    median_depth=plan.median_depth,
                    source_model="birefnet+lama",
                    rgba=Image.fromarray(rgba, mode="RGBA"),
                )
            )
            working = _inpaint_lama(working, dilate_mask(plan.region.mask, 7))

        layers.extend(_build_stuff_layers_from_canvas(working, stuffs))
        layers.sort(key=lambda item: item.z_index)
        return layers


class QwenLayeredAdapter:
    """Optional cloud/workstation baseline: Qwen-Image-Layered with mandatory stack reversal."""

    def __init__(self, config: AmodalConfig, device: str = "auto", dtype: str = "bfloat16") -> None:
        self.config = config
        self.device = resolve_device(device)
        self.dtype_name = dtype

    def decompose(
        self,
        image: Image.Image,
        ordered_plan: Sequence[OrderedLayerPlan],
    ) -> List[DecomposedLayer]:
        import sys
        import torch

        if sys.version_info < (3, 10):
            raise RuntimeError(
                "Qwen/Qwen-Image-Layered requires Python >= 3.10 and transformers >= 4.51.3 "
                "(unsupported on JetPack 5 Python 3.8)."
            )
        from diffusers import QwenImageLayeredPipeline  # type: ignore[attr-defined]

        dtype = resolve_torch_dtype(self.dtype_name, self.device)
        pipe = QwenImageLayeredPipeline.from_pretrained(self.config.qwen_layered_model_id).to(
            self.device, dtype
        )
        try:
            rgba_in = image.convert("RGBA")
            w, h = rgba_in.size
            with torch.inference_mode():
                output = pipe(
                    image=rgba_in,
                    generator=torch.Generator(device=self.device).manual_seed(777),
                    true_cfg_scale=4.0,
                    negative_prompt=" ",
                    num_inference_steps=50,
                    layers=self.config.qwen_layers,
                    resolution=self.config.qwen_resolution,
                    cfg_normalize=True,
                    use_en_prompt=True,
                )
            raw_layers = [
                {"rgba": img.convert("RGBA").resize((w, h), Image.BILINEAR)}
                for img in output.images[0]
            ]
        finally:
            del pipe
            release_torch_memory()

        # Mandatory Ordering Convention: reverse back-to-front stack -> near-to-far (0..K-1)
        normalized = reverse_back_to_front_stack(raw_layers)
        decomposed: List[DecomposedLayer] = []
        for idx, item in enumerate(normalized):
            rgba_img: Image.Image = item["rgba"]
            alpha = np.asarray(rgba_img.split()[-1], dtype=np.uint8) > 16
            matched = _match_layer_to_plan(alpha, ordered_plan)
            decomposed.append(
                DecomposedLayer(
                    z_index=idx,
                    label=matched.region.label if matched else f"qwen_layer_{idx:02d}",
                    category=matched.region.category if matched else LayerCategory.THING,
                    confidence=matched.region.confidence if matched else 0.8,
                    bbox=matched.region.bbox if matched else (0, 0, rgba_img.width, rgba_img.height),
                    median_depth=matched.median_depth if matched else float(idx) / max(len(normalized) - 1, 1),
                    source_model="qwen_image_layered_reversed",
                    rgba=rgba_img,
                )
            )
        return decomposed


class LayerDecompAdapter:
    """Hook for Rayjryang/LayerDecomp once official code and weights are published."""

    def __init__(self, config: AmodalConfig, device: str = "auto", dtype: str = "float16") -> None:
        self.config = config
        self.device = device
        self.dtype_name = dtype

    def decompose(
        self,
        image: Image.Image,
        ordered_plan: Sequence[OrderedLayerPlan],
    ) -> List[DecomposedLayer]:
        raise NotImplementedError(
            "Rayjryang/LayerDecomp has not publicly released weights/checkpoints yet. "
            "Use --backend objectclear (default) or --backend matte_inpaint."
        )


def build_amodal_decomposer(
    config: AmodalConfig, device: str = "auto", dtype: str = "float16"
) -> AmodalDecomposer:
    """Factory returning the configured Stage 3 amodal decomposer adapter."""
    name = config.backend.lower()
    if name == "objectclear":
        return ObjectClearPeelAdapter(config, device=device, dtype=dtype)
    if name == "matte_inpaint":
        return MatteInpaintAdapter(config, device=device, dtype=dtype)
    if name == "qwen_layered":
        return QwenLayeredAdapter(config, device=device, dtype=dtype)
    if name == "layerdecomp":
        return LayerDecompAdapter(config, device=device, dtype=dtype)
    raise ValueError(f"Unknown amodal backend: {config.backend}")


def _refine_masks_with_birefnet(
    rgb: Image.Image,
    masks: Sequence[np.ndarray],
    model_id: str,
    device: str,
) -> List[np.ndarray]:
    import torch
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    if not masks:
        return []

    w, h = rgb.size
    model = AutoModelForImageSegmentation.from_pretrained(
        model_id, trust_remote_code=True
    ).to(device)
    model.eval()
    tf = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    try:
        inp = tf(rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            preds = model(inp)[-1].sigmoid().cpu()[0, 0]
        global_alpha = np.asarray(
            Image.fromarray((preds.numpy() * 255.0).astype(np.uint8)).resize((w, h), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        refined: List[np.ndarray] = []
        for mask in masks:
            band = dilate_mask(mask, 8)
            soft = np.where(band, np.maximum(global_alpha * band, mask.astype(np.float32) * 0.9), 0.0)
            refined.append(np.clip(soft, 0.0, 1.0).astype(np.float32))
        return refined
    finally:
        del model
        release_torch_memory()


def _inpaint_lama(image: Image.Image, mask: np.ndarray) -> Image.Image:
    if not mask.any():
        return image
    try:
        from simple_lama_inpainting import SimpleLama

        w, h = image.size
        lama = SimpleLama()
        mask_img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
        out = lama(image.convert("RGB"), mask_img).convert("RGB")
        if out.size != (w, h):
            out = out.crop((0, 0, w, h))
        return out
    except Exception:
        # Pure-numpy fast nearest-pixel fallback if simple-lama-inpainting is absent
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        valid = ~mask.astype(bool)
        if not valid.any():
            return image
        _, indices = ndimage.distance_transform_edt(~valid, return_indices=True)
        arr[mask] = arr[indices[0][mask], indices[1][mask]]
        return Image.fromarray(arr, mode="RGB")


def _build_stuff_layers_from_canvas(
    clean_canvas: Image.Image, stuffs: Sequence[OrderedLayerPlan]
) -> List[DecomposedLayer]:
    w, h = clean_canvas.size
    canvas_arr = np.asarray(clean_canvas.convert("RGB"), dtype=np.uint8)
    layers: List[DecomposedLayer] = []
    occluded_by_nearer_stuff = np.zeros((h, w), dtype=bool)

    for idx, plan in enumerate(stuffs):
        is_farthest = idx == len(stuffs) - 1
        if is_farthest:
            # Farthest background plane covers entire canvas seamlessly
            plane_rgb = np.asarray(_inpaint_lama(clean_canvas, occluded_by_nearer_stuff), dtype=np.uint8)
            alpha_u8 = np.full((h, w), 255, dtype=np.uint8)
        else:
            plane_rgb = canvas_arr
            alpha_u8 = np.where(plan.region.mask, 255, 0).astype(np.uint8)
            occluded_by_nearer_stuff |= plan.region.mask

        rgba = np.dstack([plane_rgb, alpha_u8])
        layers.append(
            DecomposedLayer(
                z_index=plan.z_index,
                label=plan.region.label,
                category=plan.region.category,
                confidence=plan.region.confidence,
                bbox=(0, 0, w, h) if is_farthest else plan.region.bbox,
                median_depth=plan.median_depth,
                source_model="lama_background_plane",
                rgba=Image.fromarray(rgba, mode="RGBA"),
            )
        )
    return layers


def _match_layer_to_plan(
    alpha_mask: np.ndarray, ordered_plan: Sequence[OrderedLayerPlan]
) -> Optional[OrderedLayerPlan]:
    best_plan: Optional[OrderedLayerPlan] = None
    best_iou = 0.0
    for plan in ordered_plan:
        inter = int(np.logical_and(alpha_mask, plan.region.mask).sum())
        union = int(np.logical_or(alpha_mask, plan.region.mask).sum())
        iou = float(inter) / float(max(union, 1))
        if iou > best_iou:
            best_iou = iou
            best_plan = plan
    return best_plan
