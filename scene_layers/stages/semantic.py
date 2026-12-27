"""Stage 1: Semantic Grouping (Panoptic Things/Stuff + Open-Vocab Detection + Granularity Rules)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

from scene_layers.config import SemanticConfig
from scene_layers.schema import LayerCategory
from scene_layers.utils import mask_to_bbox, release_torch_memory, resolve_device, resolve_torch_dtype


ACCESSORY_LABELS: Set[str] = {
    "hat",
    "cap",
    "glasses",
    "sunglasses",
    "tie",
    "backpack",
    "handbag",
    "purse",
    "umbrella",
    "scarf",
    "watch",
    "shoe",
    "shoes",
    "belt",
    "helmet",
}


@dataclass
class SemanticRegion:
    """Intermediate semantic region passed from Stage 1 to Stage 2/3."""

    region_id: int
    label: str
    category: LayerCategory
    confidence: float
    mask: np.ndarray  # bool (H, W)
    alpha_hint: Optional[np.ndarray] = None  # float32 (H, W) soft boundary hint in [0, 1]
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    source_model: str = "oneformer+grounding_dino+sam"

    def __post_init__(self) -> None:
        self.mask = np.asarray(self.mask, dtype=bool)
        if self.bbox == (0, 0, 0, 0) and self.mask.any():
            self.bbox = mask_to_bbox(self.mask)


def merge_accessories_and_resolve_overlaps(
    thing_regions: Sequence[SemanticRegion],
    explicit_queries: Optional[Iterable[str]] = None,
    accessory_ioa_threshold: float = 0.75,
    min_area_px: int = 64,
) -> List[SemanticRegion]:
    """Apply Granularity Rule: merge unqueried accessories into parent thing, then make disjoint.

    1. If a region's label is an accessory (or strictly contained inside a larger thing with
       intersection / area(child) >= accessory_ioa_threshold) and is NOT in explicit_queries,
       merge its mask into the largest-overlap parent thing.
    2. Enforce disjoint pixel ownership among remaining things, resolving pixel ties by
       higher confidence, breaking ties by smaller area (foreground details win).
    """
    queried_set = {q.strip().lower() for q in (explicit_queries or []) if q.strip()}
    candidates = [r for r in thing_regions if int(r.mask.sum()) >= min_area_px]
    # Sort larger -> smaller so parents appear before accessories
    candidates.sort(key=lambda r: int(r.mask.sum()), reverse=True)

    kept: List[SemanticRegion] = []
    for region in candidates:
        area = int(region.mask.sum())
        label_norm = region.label.strip().lower()
        is_explicitly_queried = label_norm in queried_set

        merged_into_parent = False
        if not is_explicitly_queried:
            best_parent: Optional[SemanticRegion] = None
            best_ioa = 0.0
            for parent in kept:
                parent_area = int(parent.mask.sum())
                if parent_area <= area:
                    continue
                inter = int(np.logical_and(region.mask, parent.mask).sum())
                ioa = float(inter) / float(max(area, 1))
                # Merge if accessory label or heavily contained inside parent instance
                if ioa >= accessory_ioa_threshold and (
                    label_norm in ACCESSORY_LABELS or ioa >= 0.85
                ):
                    if ioa > best_ioa:
                        best_ioa = ioa
                        best_parent = parent
            if best_parent is not None:
                best_parent.mask = np.logical_or(best_parent.mask, region.mask)
                best_parent.bbox = mask_to_bbox(best_parent.mask)
                if best_parent.alpha_hint is not None and region.alpha_hint is not None:
                    best_parent.alpha_hint = np.maximum(best_parent.alpha_hint, region.alpha_hint)
                merged_into_parent = True

        if not merged_into_parent:
            kept.append(
                SemanticRegion(
                    region_id=region.region_id,
                    label=region.label,
                    category=LayerCategory.THING,
                    confidence=region.confidence,
                    mask=region.mask.copy(),
                    alpha_hint=None if region.alpha_hint is None else region.alpha_hint.copy(),
                    source_model=region.source_model,
                )
            )

    if not kept:
        return []

    # Resolve pixel overlaps: explicitly queried regions claim first so nested accessories
    # aren't swallowed by their parent; otherwise higher confidence wins (ties -> smaller area).
    h, w = kept[0].mask.shape
    owner_map = np.full((h, w), -1, dtype=np.int32)
    kept.sort(
        key=lambda r: (
            1 if r.label.strip().lower() in queried_set else 0,
            r.confidence,
            -int(r.mask.sum()),
        ),
        reverse=True,
    )
    for idx, region in enumerate(kept):
        unclaimed = np.logical_and(region.mask, owner_map == -1)
        owner_map[unclaimed] = idx

    disjoint: List[SemanticRegion] = []
    for idx, region in enumerate(kept):
        clean_mask = owner_map == idx
        if int(clean_mask.sum()) < min_area_px:
            continue
        region.mask = clean_mask
        region.bbox = mask_to_bbox(clean_mask)
        if region.alpha_hint is not None:
            # Keep soft edges only near this region's mask
            region.alpha_hint = np.where(clean_mask, region.alpha_hint, 0.0).astype(np.float32)
        disjoint.append(region)

    for idx, region in enumerate(disjoint):
        region.region_id = idx
    return disjoint


def build_stuff_planes(
    panoptic_seg: np.ndarray,
    segments_info: Sequence[Dict],
    id2label: Dict[int, str],
    claimed_thing_mask: np.ndarray,
    min_area_px: int = 128,
    start_region_id: int = 0,
) -> List[SemanticRegion]:
    """Group panoptic 'stuff' segments by semantic label into background planes."""
    h, w = panoptic_seg.shape
    by_label: Dict[str, np.ndarray] = {}
    conf_by_label: Dict[str, List[float]] = {}

    for seg in segments_info:
        if seg.get("isthing", False):
            continue
        seg_id = int(seg["id"])
        label_id = int(seg["label_id"])
        label = str(id2label.get(label_id, f"stuff_{label_id}")).replace("-merged", "")
        seg_mask = np.logical_and(panoptic_seg == seg_id, ~claimed_thing_mask)
        if not seg_mask.any():
            continue
        if label not in by_label:
            by_label[label] = np.zeros((h, w), dtype=bool)
            conf_by_label[label] = []
        by_label[label] |= seg_mask
        conf_by_label[label].append(float(seg.get("score", 0.9)))

    # Residual unclaimed pixels become 'residual_bg'
    covered = claimed_thing_mask.copy()
    for m in by_label.values():
        covered |= m
    residual = ~covered
    if int(residual.sum()) >= min_area_px:
        by_label["residual_bg"] = residual
        conf_by_label["residual_bg"] = [1.0]

    planes: List[SemanticRegion] = []
    rid = start_region_id
    for label, mask in by_label.items():
        if int(mask.sum()) < min_area_px:
            continue
        scores = conf_by_label.get(label, [0.9])
        planes.append(
            SemanticRegion(
                region_id=rid,
                label=label,
                category=LayerCategory.STUFF,
                confidence=float(np.mean(scores)),
                mask=mask,
                source_model="oneformer_panoptic",
            )
        )
        rid += 1
    return planes


class SemanticGrouper:
    """Stage 1 runner: OneFormer panoptic + GroundingDINO + SAM + BiRefNet boundary refinement."""

    def __init__(self, config: SemanticConfig, device: str = "auto", dtype: str = "float16") -> None:
        self.config = config
        self.device = resolve_device(device)
        self.dtype_name = dtype

    def run(
        self,
        image: Image.Image,
        queries: Optional[Sequence[str]] = None,
    ) -> List[SemanticRegion]:
        """Run Stage 1 semantic grouping and release GPU memory before returning."""
        rgb = image.convert("RGB")
        w, h = rgb.size
        min_area_px = max(64, int(w * h * self.config.min_instance_area_ratio))

        try:
            panoptic_seg, segments_info, id2label = self._run_oneformer_panoptic(rgb)
            thing_regions = self._detect_and_segment_things(
                rgb,
                panoptic_seg=panoptic_seg,
                segments_info=segments_info,
                id2label=id2label,
                queries=queries,
            )
            merged_things = merge_accessories_and_resolve_overlaps(
                thing_regions,
                explicit_queries=queries,
                accessory_ioa_threshold=self.config.accessory_ioa_threshold,
                min_area_px=min_area_px,
            )
            claimed = np.zeros((h, w), dtype=bool)
            for t in merged_things:
                claimed |= t.mask

            stuff_planes = build_stuff_planes(
                panoptic_seg=panoptic_seg,
                segments_info=segments_info,
                id2label=id2label,
                claimed_thing_mask=claimed,
                min_area_px=min_area_px,
                start_region_id=len(merged_things),
            )
            regions = merged_things + stuff_planes
            for idx, reg in enumerate(regions):
                reg.region_id = idx
            return regions
        finally:
            release_torch_memory()

    def _run_oneformer_panoptic(
        self, rgb: Image.Image
    ) -> Tuple[np.ndarray, List[Dict], Dict[int, str]]:
        import torch
        from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

        processor = OneFormerProcessor.from_pretrained(self.config.oneformer_model_id)
        model = OneFormerForUniversalSegmentation.from_pretrained(
            self.config.oneformer_model_id
        ).to(self.device)
        model.eval()
        try:
            inputs = processor(images=rgb, task_inputs=["panoptic"], return_tensors="pt")
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
            processed = processor.post_process_panoptic_segmentation(
                outputs, target_sizes=[rgb.size[::-1]]
            )[0]
            panoptic_seg = processed["segmentation"].detach().cpu().numpy().astype(np.int32)
            metadata = getattr(processor.image_processor, "metadata", {}) or {}
            thing_ids = {int(tid) for tid in metadata.get("thing_ids", [])}
            segments_info = []
            for seg in processed["segments_info"]:
                seg_copy = dict(seg)
                if "isthing" not in seg_copy:
                    seg_copy["isthing"] = int(seg_copy["label_id"]) in thing_ids
                segments_info.append(seg_copy)
            id2label = {int(k): v for k, v in model.config.id2label.items()}
            return panoptic_seg, segments_info, id2label
        finally:
            del model, processor
            release_torch_memory()

    def _detect_and_segment_things(
        self,
        rgb: Image.Image,
        panoptic_seg: np.ndarray,
        segments_info: Sequence[Dict],
        id2label: Dict[int, str],
        queries: Optional[Sequence[str]],
    ) -> List[SemanticRegion]:
        import torch
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            SamModel,
            SamProcessor,
        )

        # 1. GroundingDINO open-vocab detection
        active_queries = list(queries) if queries else list(self.config.default_queries)
        prompt_text = ". ".join(q.strip().lower().rstrip(".") for q in active_queries if q.strip()) + "."

        gd_proc = AutoProcessor.from_pretrained(self.config.grounding_dino_model_id)
        gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.config.grounding_dino_model_id
        ).to(self.device)
        gd_model.eval()

        boxes: List[List[float]] = []
        labels: List[str] = []
        scores: List[float] = []
        try:
            inputs = gd_proc(images=rgb, text=prompt_text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = gd_model(**inputs)
            res = gd_proc.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=self.config.box_threshold,
                text_threshold=self.config.text_threshold,
                target_sizes=[rgb.size[::-1]],
            )[0]
            boxes = res["boxes"].detach().cpu().tolist()
            scores = [float(s) for s in res["scores"].detach().cpu().tolist()]
            labels = [str(lbl) for lbl in res["labels"]]
        finally:
            del gd_model, gd_proc
            release_torch_memory()

        regions: List[SemanticRegion] = []
        if boxes:
            sam_proc = SamProcessor.from_pretrained(self.config.sam_model_id)
            sam_model = SamModel.from_pretrained(self.config.sam_model_id).to(self.device)
            sam_model.eval()
            try:
                sam_inputs = sam_proc(rgb, input_boxes=[boxes], return_tensors="pt").to(self.device)
                with torch.no_grad():
                    sam_out = sam_model(**sam_inputs)
                masks_list = sam_proc.image_processor.post_process_masks(
                    sam_out.pred_masks.cpu(),
                    sam_inputs["original_sizes"].cpu(),
                    sam_inputs["reshaped_input_sizes"].cpu(),
                )[0]
                iou_scores = sam_out.iou_scores.cpu().numpy()[0]
                for idx in range(len(boxes)):
                    best_mask_idx = int(np.argmax(iou_scores[idx]))
                    mask_bool = masks_list[idx, best_mask_idx].numpy() > 0
                    regions.append(
                        SemanticRegion(
                            region_id=idx,
                            label=labels[idx],
                            category=LayerCategory.THING,
                            confidence=scores[idx],
                            mask=mask_bool,
                            source_model="grounding_dino+sam",
                        )
                    )
            finally:
                del sam_model, sam_proc
                release_torch_memory()

        # Also incorporate OneFormer panoptic 'things' not captured by GroundingDINO
        rid = len(regions)
        for seg in segments_info:
            if not seg.get("isthing", False):
                continue
            seg_mask = panoptic_seg == int(seg["id"])
            if not seg_mask.any():
                continue
            # Skip if already largely covered by a SAM detection
            overlaps = any(
                (np.logical_and(seg_mask, r.mask).sum() / max(int(seg_mask.sum()), 1)) > 0.5
                for r in regions
            )
            if overlaps:
                continue
            label_name = str(id2label.get(int(seg["label_id"]), "object"))
            regions.append(
                SemanticRegion(
                    region_id=rid,
                    label=label_name,
                    category=LayerCategory.THING,
                    confidence=float(seg.get("score", 0.85)),
                    mask=seg_mask,
                    source_model="oneformer_panoptic",
                )
            )
            rid += 1

        return regions
