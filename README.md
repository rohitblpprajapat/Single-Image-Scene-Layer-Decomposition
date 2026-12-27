# Single-Image Scene Layer Decomposition

A modular, stage-isolated Python pipeline that converts a single raster RGB image into a structured, editable, depth-ordered multi-layer RGBA representation with semantic labels, near-to-far `z_index` ordering, occlusion-completed layers, causal cast-shadow preservation, layered `.psd` export, and a Phase 3 linear-radiance intrinsic (albedo/shading) extension.

---

## Visual Results

### Interactive Layer Decomposition & Shadow-Preserving Edits (`cats_sofa`, `objectclear` backend)

![Cats Sofa Layer Decomposition and Downstream Edits Demo](docs/assets/cats_sofa_layers_demo.gif)

| Recomposite, Depth, Layer 00 + Cast Shadow, and Downstream Edits (`delete`, `move`, `recolor`) |
| :---: |
| ![Cats Sofa Comparison Grid](docs/assets/cats_sofa_comparison.png) |

### Multi-Instance Indoor Scene (`room_scene`, `matte_inpaint` baseline — 27 layers, 30.14 dB PSNR)

![Room Scene Summary](docs/assets/room_scene_summary.png)

> Notice how `objectclear` extracts `layer_00` (`cat`) **together with its cast shadows on the pink blanket**: deleting or translating `layer_00` cleanly removes or shifts the cat *and* its cast shadows while preserving the underlying blanket and occluded remote control.

---

## Approach & Methodology

No single open-weight model solves semantic grouping, strict near-to-far depth ordering, occlusion completion, and causal shadow extraction end-to-end across arbitrary photorealistic scenes. This repository implements a **stage-isolated hybrid pipeline** anchored on verified open-weight checkpoints.

### Locked Schema Rules (`scene_layers/schema.py`)

Every `manifest.json` explicitly codifies and validates four rules:

1. **Ordering Convention (`near_to_far`):**
   - `z_index = 0` is strictly the nearest foreground layer; `z_index = K-1` is the farthest background plane (`residual_bg` is always last).
   - Any back-to-front baseline (such as `Qwen-Image-Layered`) automatically reverses its stack via `reverse_back_to_front_stack(...)` before evaluation and export.
2. **Granularity Rule:**
   - Foreground **"things"** (people, animals, vehicles, furniture, distinct objects) receive individual instance layers.
   - Accessories (`hat`, `backpack`, `glasses`, `handbag`, etc.) automatically merge into their enclosing parent instance when `intersection / area(accessory) >= 0.75`, **unless explicitly queried** via `--queries`.
   - Background **"stuff"** (`sky`, `wall`, `floor`, `rug`, `grass`, `residual_bg`) merges into depth-ordered background planes behind foreground things.
3. **Shadow-Ownership Rule:**
   - Causal cast shadows and reflections travel with the casting foreground object using standard `blend_mode = "normal"` RGBA layers rather than being baked into the background plane.
4. **Color Space Rule:**
   - Phase 3 intrinsic decomposition normalizes inputs and outputs toward linear radiance (`srgb_to_linear` / `linear_to_srgb`, IEC 61966-2-1) before checking $I_{\text{linear}} \approx A \odot S$.

### Analytical Causal Shadow Extraction (`ObjectClearPeelAdapter`)

Because `Rayjryang/LayerDecomp` has not released public weights or inference code, the primary Stage 3 backend pairs **`jixin0101/ObjectClear`** (an SDXL-based object-and-effect removal model) with an exact **inverse Porter-Duff `over` shadow-skirt solver**:

1. During the **near → far peel loop** (`z = 0 .. M-1`), `ObjectClear` removes foreground object $i$ **along with its cast shadows and reflections** from `working_canvas` $I$ to yield `clean_bg` $B$.
2. In a spatial halo around the `BiRefNet`/SAM object core where luminance dropped ($B > I$), the solver computes a normal-blend shadow pixel $(F, \alpha_s)$:
   $$\alpha_s = 1 - \min_{c \in \{R,G,B\}} \frac{I_c}{\max(B_c, \epsilon)}, \qquad F_c = \frac{I_c - (1 - \alpha_s) B_c}{\alpha_s} \in [0, 1]$$
3. Compositing $(F, \alpha_s)$ over $B$ with standard Porter-Duff `over` recovers $I_c$ accurately (including ambient-tinted shadows) while keeping the shadow physically bound to the casting object when moved or deleted.
4. Setting `working_canvas = clean_bg` reveals previously occluded pixels of deeper objects (`z + 1`) before they are peeled.

---

## System Architecture

```mermaid
flowchart LR
    RGB["Input RGB Image"] --> S1["Stage 1: Semantic Grouping<br/>OneFormer Panoptic + GroundingDINO + SAM + Accessory Merge"]
    RGB --> S2["Stage 2: Dense Depth & Ordering<br/>Depth Anything V2 -> Normalized [0=near, 1=far] + Boundary Tie-Breaker"]
    S1 --> PLAN["OrderedLayerPlan (z_index = 0..K-1, near -> far)"]
    S2 --> PLAN
    RGB --> S3["Stage 3: Amodal RGBA & Causal Shadows<br/>ObjectClear Peel + Analytical Shadow Alpha<br/>(Baselines: BiRefNet+LaMa / Reversed Qwen-Image-Layered)"]
    PLAN --> S3
    S3 --> S5["Stage 5 [Phase 3 --intrinsic]<br/>Linear Radiance -> Marigold-IID (I = A * S)"]
    S3 --> S4["Stage 4: Recomposite & Export<br/>Porter-Duff Over, PSNR/SSIM/LPIPS, output.psd, manifest.json"]
    S5 -.-> S4
```

### Stage Isolation & Memory Management

On unified-memory devices such as the **NVIDIA Jetson AGX Orin (29 GiB shared CPU+GPU RAM, ~24 GiB available)**, CPU RAM and GPU VRAM share one physical pool, so CPU offloading does not free memory. `scene_layers/pipeline.py` enforces **strict sequential stage isolation**—each stage loads its checkpoints, runs inference, deletes model references, and calls `gc.collect()` + `torch.cuda.empty_cache()` before the next stage allocates memory.

### Verified Open-Weight Model Stack

| Stage | Purpose | Verified Checkpoint / Package | Notes |
| :--- | :--- | :--- | :--- |
| **1a. Panoptic** | Things vs Stuff partition | `shi-labs/oneformer_coco_swin_large` | Uses `metadata["thing_ids"]` for COCO things/stuff split |
| **1b. Open-Vocab** | Queryable object boxes | `IDEA-Research/grounding-dino-base` | Supports custom `--queries` |
| **1c. Instance Masks** | Crisp pixel masks | `facebook/sam-vit-huge` | Python 3.8 + PyTorch 2.1 compatible (`SAM2` hook optional for Py 3.10+) |
| **2. Depth** | Dense depth & ordering | `depth-anything/Depth-Anything-V2-Large-hf` | Converts disparity to `[0=near, 1=far]` + boundary occlusion tie-breaker |
| **3a. Amodal + Shadows** | Peel-and-inpaint + shadows | `jixin0101/ObjectClear` + `ZhengPeng7/BiRefNet` | Primary MVP backend (~8.1 GB peak VRAM in `fp16`) |
| **3b. Background Fill** | Stuff plane hole-filling | `simple-lama-inpainting` (`big-lama.pt`) | Also powers fast `matte_inpaint` baseline (~5.8 GB peak) |
| **5. Intrinsic (Phase 3)** | Albedo & shading (`--intrinsic`) | `prs-eth/marigold-iid-lighting-v1-1` | Deferred to Phase 3; normalizes in linear radiance |

---

## Repository File System & Output Artifact Contract

### Repository Tree

```text
Single-Image Scene Layer Decomposition - DL4CV/
├── configs/
│   └── default.yaml                 # Stage model IDs, thresholds, and runtime defaults
├── docs/
│   └── assets/                      # Tracked README GIF & visual verification grids
│       ├── cats_sofa_comparison.png
│       ├── cats_sofa_layers_demo.gif
│       └── room_scene_summary.png
├── scene_layers/
│   ├── __init__.py
│   ├── __main__.py                  # Enables `python -m scene_layers`
│   ├── cli.py                       # Typer CLI (`decompose`, `eval`)
│   ├── color.py                     # IEC 61966-2-1 sRGB <-> linear RGB + Porter-Duff over
│   ├── config.py                    # Pydantic configuration models & YAML loader
│   ├── pipeline.py                  # Stage-isolated orchestrator + timing/VRAM telemetry
│   ├── schema.py                    # Locked Manifest, LayerRules, and stack-reversal helpers
│   ├── utils.py                     # Device/dtype helpers, CUDA cleanup, morphology ops
│   ├── eval/
│   │   ├── __init__.py
│   │   └── benchmark.py             # Multi-backend evaluation (PSNR/SSIM/LPIPS, Kendall tau)
│   └── stages/
│       ├── __init__.py
│       ├── semantic.py              # Stage 1: OneFormer + GroundingDINO + SAM + accessory merge
│       ├── depth.py                 # Stage 2: Depth Anything V2 + near->far tie resolution
│       ├── amodal.py                # Stage 3: ObjectClear peel, BiRefNet+LaMa, Qwen/LayerDecomp hooks
│       ├── composite.py             # Stage 4a: Forward recomposition + PSNR/SSIM/LPIPS/RMSE
│       ├── export.py                # Stage 4b: PNG/NPY/PSD/manifest.json writer
│       └── intrinsic.py             # Stage 5 (Phase 3): Linear-radiance Marigold-IID albedo/shading
├── scripts/
│   ├── demo_edit.py                 # Downstream verification: delete, move, recolor from manifest.json
│   ├── orin_bootstrap.sh            # Provisions isolated Py3.8 + PyTorch 2.1 venv on Orin NVMe
│   └── orin_run.ps1                 # Syncs repo to Orin, runs remote inference, pulls outputs/ back
├── tests/
│   ├── test_color_and_intrinsic.py  # Linear radiance round-trip & I = A * S math
│   ├── test_composite_and_export.py # Shadow extraction, Porter-Duff, PSD, manifest, demo_edit
│   ├── test_git_hygiene.py          # Enforces .gitignore blocks agent/secret/output files
│   └── test_schema_and_ordering.py  # Contiguous z_index, stack reversal, accessory merge, depth ties
├── .gitignore                       # Blocks agent files, secrets, caches, weights, outputs/, samples/
├── LICENSE                          # MIT License
├── pyproject.toml                   # Package metadata & Py3.8/Py3.13 compatible dependencies
└── README.md
```

### Per-Image Output Artifact Contract (Gitignored in `outputs/`)

```text
outputs/<image_id>/
├── layer_00.png              # Nearest foreground RGBA (uint8 PNG with causal shadow/reflection)
├── layer_00_albedo.png       # Phase 3 (--intrinsic): diffuse albedo masked to layer alpha
├── layer_00_shading.png      # Phase 3 (--intrinsic): shading masked to layer alpha
├── ...
├── layer_K.png               # Farthest background plane RGBA (gap-free)
├── depth_map.npy             # Raw float32 dense depth map (0.0=near, 1.0=far)
├── preview_recomposite.png   # Forward alpha-composited verification render
├── output.psd                # Layered Photoshop export via psd-tools (bottom-to-top)
└── manifest.json             # Schema-validated metadata, rules, metrics, and per-layer records
```

---

## Verified Benchmark Results (NVIDIA Jetson AGX Orin)

Measured on `robotics@100.71.104.18` (Jetson AGX Orin `aarch64`, L4T R35.6.5, Python 3.8.10, PyTorch `2.1.0a0+41361538.nv23.06` CUDA):

| Scene | Backend | Layers | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | RMSE ↓ | Runtime (s) | Peak VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cats_sofa.jpg` (640×480) | **`objectclear`** (`jixin0101/ObjectClear` fp16) | 6 | **27.53** | 0.8753 | **0.0510** | **0.0420** | 106.77 | 8067.9 |
| `cats_sofa.jpg` (640×480) | `matte_inpaint` (`BiRefNet` + `LaMa`) | 6 | 26.41 | **0.9440** | 0.0661 | 0.0478 | **41.29** | **5798.9** |
| `room_scene.jpg` (640×426) | `matte_inpaint` (`BiRefNet` + `LaMa`) | 27 | **30.14** | **0.9588** | **0.0264** | **0.0311** | 88.03 | — |

> **Why `objectclear` is the default:** `objectclear` improves perceptual LPIPS (`0.0510` vs `0.0661`) and PSNR (`27.53` vs `26.41 dB`) while transporting cast shadows with foreground objects—critical for clean object deletion and relocation.

---

## Installation, Usage & Testing

### 1. Local Development & Unit Tests

```bash
pip install -e ".[dev]"
python -m pytest -v
```

### 2. Jetson AGX Orin Setup

On JetPack 5 (`L4T R35.6.5`), `scripts/orin_bootstrap.sh` provisions an isolated Python 3.8 + PyTorch 2.1 environment on `/media/robotics/trinetra/scene_layers/.venv` (avoiding the 4.5 GB root partition) and pins `transformers==4.46.3` and `diffusers>=0.30.2,<0.32.0`:

```powershell
# From Windows PowerShell, sync code, run remote command, and pull outputs/ back:
.\scripts\orin_run.ps1 -Command "scene_layers decompose samples/cats_sofa.jpg --backend objectclear --lpips"
```

### 3. CLI & Downstream Editing

```bash
# Decompose a single image or directory (default: objectclear + PSD export)
python -m scene_layers decompose path/to/image.jpg --backend objectclear --export-psd

# Explicitly split an accessory (e.g., backpack or hat) into its own layer
python -m scene_layers decompose path/to/image.jpg --queries "person, backpack, chair"

# Enable Phase 3 linear-radiance intrinsic albedo/shading decomposition
python -m scene_layers decompose path/to/image.jpg --intrinsic

# Downstream object move, delete, and recolor verification from manifest.json
python scripts/demo_edit.py outputs/cats_sofa/manifest.json --op delete --z 0
python scripts/demo_edit.py outputs/cats_sofa/manifest.json --op move --z 0 --dx -120 --dy 20
python scripts/demo_edit.py outputs/cats_sofa/manifest.json --op recolor --z 0 --hue-shift 0.45

# Benchmark multiple Stage 3 backends on a directory of test images
python -m scene_layers eval path/to/dataset --backends objectclear,matte_inpaint --lpips
```

---

## What's Next: Engineering Improvements & Research Roadmap

### Immediate Engineering Improvements (On Current Codebase)
1. **Untouched-Background Composite Guard (`amodal.py`):** Composite `ObjectClear`'s `clean_bg` back onto the original crisp `working_canvas` only within a feathered mask of `dilated_mask ∪ shadow_zone` so untouched pixels avoid cumulative SDXL VAE encode/decode softening (addressing the 27.53 dB multi-peel PSNR drop on `cats_sofa`).
2. **Chromaticity-Gated Shadow Extraction (`extract_shadow_aware_rgba`):** Add a color-angle / saturation consistency check in the shadow halo so subtle blanket-fold shading shifts do not create faint color fringes (`layer_00.png` on `cats_sofa`).
3. **Configurable Furniture-as-Stuff Override & Top-K Pruning (`semantic.py`):** Allow large background-anchoring objects (e.g., `sofa`, `bed`, `dining table`) to act as `stuff` planes unless explicitly queried, and bound small clutter layers (`room_scene` produced 27 layers).
4. **GT Depth & Phase 3 Intrinsic Benchmarking:** Run `scene_layers eval` on datasets with ground-truth depth/layers (**Hypersim**, **LayerFolio**) to measure real-scene Kendall's $\tau$, and benchmark `--intrinsic` (`prs-eth/marigold-iid-lighting-v1-1`) linear $I \approx A \odot S$ RMSE and relighting edits on GPU.

### Research Directions (Extending Toward a Research Paper)
1. **Single-Pass Depth-Conditioned Multi-Layer Diffusion (Edge-Scale):** Sequential $O(M)$ peel loops accumulate VAE drift and scale linearly with object count. Distilling or LoRA-adapting a joint RGBA-VAE + MMDiT architecture (similar in spirit to `Qwen-Image-Layered`) with explicit near-to-far depth conditioning at $\le 8\text{B}$ parameters would enable single-pass decomposition within 24 GB unified memory.
2. **Differentiable Intrinsic + Shadow Compositing Loss:** Train joint per-layer albedo, shading, and causal shadow alpha using linear-radiance recomposition loss $I_{\text{lin}} = \sum_z \alpha_z (A_z \odot S_z) \prod_{k < z}(1 - \alpha_k)$ on paired synthetic/real datasets (`DESOBA`, `LayerFolio`, `Hypersim`) so moved objects can **re-cast physically consistent shadows** onto new geometry.
3. **3D-Consistent RGB-D Amodal Completion:** Condition Stage 3 amodal inpainting on Stage 2 dense depth and surface normals so occluded object/background regions stay geometrically consistent under 2.5D parallax and large translations.
4. **Shared-Backbone & TensorRT Acceleration on Edge GPUs:** Share visual encoder features across panoptic/depth/matting heads and export `FP16`/`INT8` TensorRT engines to reduce Jetson AGX Orin latency from `106.8 s` toward interactive (`< 10 s`) throughput.

---

## License

MIT License — see [LICENSE](LICENSE).
