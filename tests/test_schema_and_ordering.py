"""Unit tests for Stage 0 schema invariants, Stage 1 granularity, and Stage 2 depth ordering."""

from __future__ import annotations

import numpy as np
import pytest

from scene_layers.schema import (
    LayerCategory,
    LayerFiles,
    LayerMetadata,
    Manifest,
    OrderingConvention,
    reverse_back_to_front_stack,
)
from scene_layers.stages.depth import (
    normalize_inverse_depth_to_distance,
    order_regions_near_to_far,
)
from scene_layers.stages.semantic import (
    SemanticRegion,
    build_stuff_planes,
    merge_accessories_and_resolve_overlaps,
)


def test_manifest_requires_contiguous_near_to_far_z_index() -> None:
    layers = [
        LayerMetadata(
            z_index=0,
            label="person",
            category=LayerCategory.THING,
            confidence=0.95,
            bbox=(10, 10, 50, 90),
            median_depth=0.2,
            source_model="objectclear",
            files=LayerFiles(rgba="layer_00.png"),
        ),
        LayerMetadata(
            z_index=1,
            label="wall",
            category=LayerCategory.STUFF,
            confidence=0.9,
            bbox=(0, 0, 100, 100),
            median_depth=0.8,
            source_model="lama_background_plane",
            files=LayerFiles(rgba="layer_01.png"),
        ),
    ]
    manifest = Manifest(image_id="sample", width=100, height=100, layers=layers)
    assert manifest.rules.ordering_convention == OrderingConvention.NEAR_TO_FAR

    # Gap or reversed ordering must raise ValidationError
    bad_layers = [layers[1], layers[0]]
    with pytest.raises(ValueError, match="contiguous near->far"):
        Manifest(image_id="sample", width=100, height=100, layers=bad_layers)


def test_reverse_back_to_front_stack_for_qwen_baseline() -> None:
    far_to_near = [
        {"label": "sky", "z_index": 0},
        {"label": "car", "z_index": 1},
        {"label": "person", "z_index": 2},
    ]
    normalized = reverse_back_to_front_stack(far_to_near)
    assert [item["label"] for item in normalized] == ["person", "car", "sky"]
    assert [item["z_index"] for item in normalized] == [0, 1, 2]


def test_granularity_rule_merges_unqueried_accessory_and_keeps_queried() -> None:
    h, w = 100, 100
    person_mask = np.zeros((h, w), dtype=bool)
    person_mask[10:90, 20:80] = True

    hat_mask = np.zeros((h, w), dtype=bool)
    hat_mask[10:25, 35:65] = True

    regions = [
        SemanticRegion(0, "person", LayerCategory.THING, 0.95, person_mask),
        SemanticRegion(1, "hat", LayerCategory.THING, 0.88, hat_mask),
    ]

    # Default: unqueried 'hat' merges into parent 'person'
    merged = merge_accessories_and_resolve_overlaps(regions, explicit_queries=None, min_area_px=32)
    assert len(merged) == 1
    assert merged[0].label == "person"
    assert merged[0].mask[15, 50]

    # Explicit query: 'hat' stays an independent layer and claims its pixels cleanly
    split = merge_accessories_and_resolve_overlaps(
        regions, explicit_queries=["hat"], min_area_px=32
    )
    assert len(split) == 2
    labels = {r.label for r in split}
    assert labels == {"person", "hat"}
    # Disjoint ownership
    assert not np.logical_and(split[0].mask, split[1].mask).any()


def test_stuff_plane_grouping_and_residual() -> None:
    h, w = 40, 40
    panoptic = np.zeros((h, w), dtype=np.int32)
    panoptic[:20, :] = 1  # sky
    panoptic[20:35, :] = 2  # floor
    # rows 35..40 remain unclaimed residual
    claimed_thing = np.zeros((h, w), dtype=bool)
    claimed_thing[15:30, 15:25] = True

    seg_info = [
        {"id": 1, "label_id": 10, "isthing": False, "score": 0.9},
        {"id": 2, "label_id": 20, "isthing": False, "score": 0.85},
    ]
    id2label = {10: "sky-merged", 20: "floor"}

    planes = build_stuff_planes(
        panoptic, seg_info, id2label, claimed_thing, min_area_px=32, start_region_id=1
    )
    labels = {p.label for p in planes}
    assert labels == {"sky", "floor", "residual_bg"}
    for p in planes:
        assert not np.logical_and(p.mask, claimed_thing).any()


def test_depth_normalization_and_tie_resolution() -> None:
    # Larger inverse depth = closer object -> normalized distance must be smaller (near=0.0)
    inv_depth = np.full((80, 80), 10.0, dtype=np.float32)  # far background
    inv_depth[20:75, 10:45] = 80.0  # near person A (higher y_max=74)
    inv_depth[15:60, 35:70] = 79.5  # slightly farther / tied chair B

    dist = normalize_inverse_depth_to_distance(inv_depth)
    assert dist[40, 25] < dist[30, 55] < dist[5, 5]

    mask_a = np.zeros((80, 80), dtype=bool)
    mask_a[20:75, 10:38] = True
    mask_b = np.zeros((80, 80), dtype=bool)
    mask_b[15:60, 38:70] = True
    mask_bg = ~(mask_a | mask_b)

    regions = [
        SemanticRegion(0, "wall", LayerCategory.STUFF, 0.9, mask_bg),
        SemanticRegion(1, "chair", LayerCategory.THING, 0.85, mask_b),
        SemanticRegion(2, "person", LayerCategory.THING, 0.95, mask_a),
    ]
    ordered = order_regions_near_to_far(regions, dist, tie_tolerance=0.05, erode_px=2)
    assert [o.z_index for o in ordered] == [0, 1, 2]
    assert ordered[0].region.label == "person"
    assert ordered[1].region.label == "chair"
    assert ordered[2].region.label == "wall"


def test_residual_bg_and_stuff_always_after_things() -> None:
    # Even if residual_bg has a lower median depth than a thing, things must precede stuff
    # and residual_bg must be the farthest plane (z_index = K-1).
    depth = np.full((60, 60), 0.2, dtype=np.float32)  # residual_bg appears shallow
    depth[10:40, 10:40] = 0.7  # foreground thing farther in normalized depth
    depth[40:60, :] = 0.5      # floor stuff

    thing_mask = np.zeros((60, 60), dtype=bool)
    thing_mask[10:40, 10:40] = True
    floor_mask = np.zeros((60, 60), dtype=bool)
    floor_mask[40:60, :] = True
    residual_mask = ~(thing_mask | floor_mask)

    regions = [
        SemanticRegion(0, "residual_bg", LayerCategory.STUFF, 1.0, residual_mask),
        SemanticRegion(1, "floor", LayerCategory.STUFF, 0.9, floor_mask),
        SemanticRegion(2, "sofa", LayerCategory.THING, 0.8, thing_mask),
    ]
    ordered = order_regions_near_to_far(regions, depth, tie_tolerance=0.02, erode_px=2)
    assert [o.region.label for o in ordered] == ["sofa", "floor", "residual_bg"]
    assert [o.z_index for o in ordered] == [0, 1, 2]
