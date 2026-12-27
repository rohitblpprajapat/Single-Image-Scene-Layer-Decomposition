# Single-Image Scene Layer Decomposition

A modular, stage-isolated Python pipeline that decomposes a single raster RGB image into a structured, depth-ordered multi-layer RGBA representation with semantic labels, near-to-far depth ordering, occlusion-completed foreground/background layers, causal cast-shadow preservation, layered `.psd` export, and a Phase 3 linear-radiance intrinsic (albedo/shading) extension.

## Architecture & Stage Isolation

```
Input RGB
  ├─▶ Stage 1 (Semantic Grouping): OneFormer Panoptic + GroundingDINO + SAM + BiRefNet
  ├─▶ Stage 2 (Dense Depth & Ordering): Depth Anything V2 + Boundary Tie Resolver
  ▼
Ordered Plan (strictly near → far, z_index = 0..K-1)
  │
  ▼
Stage 3 (Amodal RGBA & Causal Shadows):
  ├─ Primary: ObjectClear Peel-and-Inpaint + Analytical Porter-Duff Shadow Extraction
  ├─ Baseline: BiRefNet Matting + LaMa Inpainting (`matte_inpaint`)
  └─ Optional Cloud/Future: Qwen-Image-Layered (reversed stack), LayerDecomp hook
  │
  ▼
Stage 5 [Phase 3 Feature Flag]: Linear-Radiance Marigold-IID (`I = A ⊙ S`)
  │
  ▼
Stage 4 (Recomposite & Export): Porter-Duff Over + PSNR/SSIM/LPIPS + output.psd + manifest.json
```

## Locked Schema Rules (`scene_layers/schema.py`)

- **Ordering Convention:** Strictly **near → far** (`z_index = 0` nearest foreground, `K-1` farthest background). Back-to-front baselines (such as `Qwen-Image-Layered`) automatically reverse their stack via `reverse_back_to_front_stack`.
- **Granularity Rule:** Foreground "things" receive individual instance layers (accessories stay merged with their parent instance unless explicitly queried via `--queries`); "stuff" (sky, walls, floor, ground) merges into depth-ordered background planes.
- **Shadow-Ownership Rule:** Causal cast shadows and reflections travel with the casting foreground object (`blend_mode = "normal"`) rather than being baked into the background plane.
- **Color Space Rule:** Intrinsic decomposition normalizes inputs/outputs toward linear radiance (`srgb_to_linear`) before `I = A ⊙ S` verification.

## Output Artifact Contract

```text
outputs/<image_id>/
├── layer_00.png              # Nearest foreground RGBA (with causal shadow/reflection)
├── layer_00_albedo.png       # Phase 3 (--intrinsic): diffuse albedo masked to alpha
├── layer_00_shading.png      # Phase 3 (--intrinsic): shading masked to alpha
├── ...
├── layer_K.png               # Farthest background plane RGBA
├── depth_map.npy             # Raw float32 dense depth map (0.0=near, 1.0=far)
├── preview_recomposite.png   # Forward alpha-composited verification render
├── output.psd                # Layered Photoshop export via psd-tools
└── manifest.json             # Validated schema metadata
```

## Quickstart

### Local Development & Unit Tests

```bash
pip install -e ".[dev]"
pytest -q
```

### Usage

```bash
# Decompose an image (MVP: ObjectClear + causal shadow extraction)
python -m scene_layers decompose path/to/image.jpg --backend objectclear --export-psd

# Query accessories explicitly as separate layers
python -m scene_layers decompose path/to/image.jpg --queries "person, backpack, chair"

# Downstream editability verification (delete, move, recolor)
python scripts/demo_edit.py outputs/image/manifest.json --op delete --z 0
python scripts/demo_edit.py outputs/image/manifest.json --op move --z 0 --dx 80 --dy 10

# Benchmark backends
python -m scene_layers eval path/to/dataset --backends objectclear,matte_inpaint
```

### Jetson AGX Orin Deployment (`robotics@100.71.104.18`)

See [scripts/orin_bootstrap.sh](scripts/orin_bootstrap.sh) and [scripts/orin_run.ps1](scripts/orin_run.ps1) for running GPU stages in an isolated Python 3.8 + PyTorch 2.1 NVMe environment under `/media/robotics/trinetra/scene_layers/`.
