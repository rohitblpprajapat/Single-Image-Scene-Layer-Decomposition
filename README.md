<div align="center">

# Single-Image Scene Layer Decomposition

**Modular, stage-isolated RGB-to-RGBA scene decomposition with panoptic grouping, strict near-to-far depth ordering, occlusion completion, and causal shadow ownership.**

[![CI](https://github.com/rohitblpprajapat/Single-Image-Scene-Layer-Decomposition/actions/workflows/ci.yml/badge.svg)](https://github.com/rohitblpprajapat/Single-Image-Scene-Layer-Decomposition/actions/workflows/ci.yml)
[![Technical Report](https://img.shields.io/badge/Report-Technical_PDF-1A3B5D.svg)](docs/Technical_Report.pdf)
[![Python](https://img.shields.io/badge/Python-3.8%20%7C%203.13-3776AB.svg)](pyproject.toml)
[![Target Hardware](https://img.shields.io/badge/Verified-Jetson_AGX_Orin_CUDA-76B900.svg)](scripts/orin_bootstrap.sh)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Results](#visual-results) · [Approach](#approach--locked-contracts) · [Architecture](#system-architecture) · [Benchmarks](#verified-benchmarks-nvidia-jetson-agx-orin) · [Quickstart](#installation--cli-quickstart) · [Technical Report](docs/Technical_Report.pdf) · [Roadmap](#engineering-improvements--research-roadmap)

</div>

---

## Why This Pipeline Exists

Standard segmentation masks (`SAM` / panoptic models) isolate visible object pixels without recovering occluded regions or separating cast shadows from background surfaces; meanwhile, single-model generative layer decomposers either have not released open weights (`LayerDecomp`) or exceed edge GPU memory (`Qwen-Image-Layered`, ~20B MMDiT).

This codebase bridges that gap with a **stage-isolated hybrid architecture** built strictly on verified open-weight checkpoints (`OneFormer`, `GroundingDINO`, `SAM ViT-Huge`, `Depth Anything V2`, `BiRefNet`, `ObjectClear`, `LaMa`, and Phase 3 `Marigold-IID`), verified end-to-end on both desktop Python 3.13 and an **NVIDIA Jetson AGX Orin** (29 GiB unified memory, JetPack 5 / PyTorch 2.1).

---

## Visual Results

### 1. Shadow-Preserving Decomposition & Downstream Editing (`cats_sofa`, `objectclear`)

<p align="center">
  <img src="docs/assets/cats_sofa_layers_demo.gif" alt="Cats Sofa Layer Decomposition and Downstream Edits" width="680">
</p>

> **What to look at:** `layer_00` isolates the foreground cat **along with its soft cast shadows** on the pink blanket. Running `scripts/demo_edit.py` (`delete`, `move`, `recolor`) directly on `manifest.json` cleanly removes or translates **both the cat and its cast shadows** while revealing the previously occluded remote control.

<p align="center">
  <img src="docs/assets/cats_sofa_comparison.png" alt="Cats Sofa Comparison Grid" width="880">
</p>

### 2. Multi-Instance Indoor Scene (`room_scene`, `matte_inpaint` — 27 layers, 30.14 dB PSNR)

<p align="center">
  <img src="docs/assets/room_scene_summary.png" alt="Room Scene Summary" width="880">
</p>

---

## Approach & Locked Contracts

### Explicit Layer Schema (`scene_layers/schema.py`)

Every run validates and emits these four rules inside `manifest.json`:

| Contract | Rule | Enforcement |
| :--- | :--- | :--- |
| **Ordering Convention** | Strictly **near → far** (`z_index = 0` nearest camera, `K-1` farthest background) | Pydantic `Manifest.validate_z_order`; back-to-front baselines call `reverse_back_to_front_stack()` |
| **Granularity Rule** | Individual layers for foreground **"things"**; merged depth-ordered planes for **"stuff"** | Accessories (`hat`, `backpack`, `handbag`, etc.) merge into parent instances (`IoA >= 0.75`) unless queried via `--queries` |
| **Shadow Ownership** | Cast shadows & reflections travel with the casting foreground object | Encoded in standard `blend_mode = "normal"` RGBA layers via `extract_shadow_aware_rgba()` |
| **Color Space Rule** | Linear-radiance normalization for intrinsic decomposition | IEC 61966-2-1 `srgb_to_linear` / `linear_to_srgb` before $I_{\text{lin}} \approx A \odot S$ |

### Analytical Causal Shadow Extraction (`ObjectClearPeelAdapter`)

1. **Near → Far Peel-and-Inpaint:** Foreground objects ($z = 0 \dots M-1$) are peeled sequentially from `working_canvas` $I$ using **`jixin0101/ObjectClear`** (removing each object *and* its cast shadows/reflections to produce `clean_bg` $B$). Deeper occluded regions are revealed on `working_canvas = B` before subsequent layers are peeled.
2. **Exact Inverse Porter-Duff Shadow Solver:** In the proximity halo around the `BiRefNet`/SAM core where luminance drops ($B > I$), the solver computes a normal-blend RGBA shadow skirt $(F, \alpha_s)$:
   $$\alpha_s = 1 - \min_{c \in \{R,G,B\}} \frac{I_c}{\max(B_c, \epsilon)}, \qquad F_c = \frac{I_c - (1 - \alpha_s) B_c}{\alpha_s} \in [0, 1]$$
   so forward compositing $(F, \alpha_s) \text{ over } B$ reconstructs $I$ accurately—including ambient-tinted shadows—with zero custom blend modes required in `.psd` or downstream editors.

### Key Engineering Decisions

- **Primary Stage 3 Backend (`ObjectClear` vs `LayerDecomp` / `Qwen-Image-Layered`):** `Rayjryang/LayerDecomp` currently has no public weights or inference code, and `Qwen/Qwen-Image-Layered` (~20B) requires `transformers>=4.51.3`, Python $\ge 3.10$, and ~40 GB `bf16`. `ObjectClear` + analytical shadow extraction runs in `fp16` at **8.1 GB peak VRAM** on Python 3.8 / PyTorch 2.1, while `LayerDecompAdapter` and `QwenLayeredAdapter` (with mandatory stack reversal) remain wired behind the `AmodalDecomposer` protocol.
- **JetPack 5 Stack Isolation:** On Jetson AGX Orin (`L4T R35.6.5`), `SAM 2` is incompatible with Python 3.8 / PyTorch 2.1, and CPU offloading saves zero RAM on unified memory. The pipeline uses `facebook/sam-vit-huge` + `ZhengPeng7/BiRefNet`, unloads each stage via `gc.collect()` + `torch.cuda.empty_cache()`, and stores environments/caches on NVMe (`/media/robotics/trinetra`).
- **Resolved Cross-Stack Bugs:** Direct safetensors loading for `ObjectClear`'s `image_prompt_encoder` (`metadata: None` in `transformers 4.46.3`), removing `upcast_vae()`/`enable_attention_slicing()` mismatches, mapping COCO panoptic `thing_ids` from `OneFormerProcessor`, locking `residual_bg` at `z_index = K-1`, and supporting both `psd-tools 1.10.7` and `1.29.0`.

> For the complete decision log and equations, see [docs/Technical_Report.pdf](docs/Technical_Report.pdf).

---

## System Architecture

```mermaid
flowchart LR
    RGB["Input RGB Image"] --> S1["Stage 1: Semantic Grouping<br/>OneFormer + GroundingDINO + SAM + Accessory Merge"]
    RGB --> S2["Stage 2: Dense Depth & Ordering<br/>Depth Anything V2 -> [0=near, 1=far] + Boundary Tie-Breaker"]
    S1 --> PLAN["OrderedLayerPlan (z_index = 0..K-1, near -> far)"]
    S2 --> PLAN
    RGB --> S3["Stage 3: Amodal RGBA & Causal Shadows<br/>ObjectClear Peel + Shadow Alpha (or BiRefNet+LaMa)"]
    PLAN --> S3
    S3 -. "Phase 3 (--intrinsic)" .-> S5["Stage 5: Intrinsic Decomposition<br/>Linear Radiance -> Marigold-IID (I = A * S)"]
    S3 --> S4["Stage 4: Recomposite & Export<br/>Porter-Duff Over, PSNR/SSIM/LPIPS, output.psd, manifest.json"]
    S5 -.-> S4
```

### Repository Structure & Output Contract

<details>
<summary><strong>Click to expand repository tree & per-image output contract</strong></summary>

```text
Single-Image Scene Layer Decomposition - DL4CV/
├── .github/workflows/ci.yml         # Automated unit tests on Python 3.9 & 3.12
├── configs/default.yaml             # Stage model IDs, thresholds, and runtime defaults
├── docs/
│   ├── Technical_Report.pdf         # 4-page technical report (approach, decisions, benchmarks)
│   └── assets/                      # Tracked README GIF & visual verification grids
├── scene_layers/
│   ├── cli.py                       # Typer CLI (`decompose`, `eval`)
│   ├── color.py                     # IEC 61966-2-1 sRGB <-> linear RGB + Porter-Duff over
│   ├── config.py                    # Pydantic configuration models & YAML loader
│   ├── pipeline.py                  # Stage-isolated orchestrator + timing/VRAM telemetry
│   ├── schema.py                    # Locked Manifest, LayerRules, and stack-reversal helpers
│   ├── utils.py                     # Device/dtype helpers, CUDA cleanup, morphology ops
│   ├── eval/benchmark.py            # Multi-backend evaluation (PSNR/SSIM/LPIPS, Kendall tau)
│   └── stages/
│       ├── semantic.py              # Stage 1: OneFormer + GroundingDINO + SAM + accessory merge
│       ├── depth.py                 # Stage 2: Depth Anything V2 + near->far tie resolution
│       ├── amodal.py                # Stage 3: ObjectClear peel, BiRefNet+LaMa, Qwen/LayerDecomp hooks
│       ├── composite.py             # Stage 4a: Forward recomposition + PSNR/SSIM/LPIPS/RMSE
│       ├── export.py                # Stage 4b: PNG/NPY/PSD/manifest.json writer
│       └── intrinsic.py             # Stage 5 (Phase 3): Linear-radiance Marigold-IID albedo/shading
├── scripts/
│   ├── demo_edit.py                 # Downstream delete, move, recolor from manifest.json
│   ├── generate_report.py           # Reproducible builder for docs/Technical_Report.pdf
│   ├── orin_bootstrap.sh            # Provisions isolated Py3.8 + PyTorch 2.1 venv on Orin NVMe
│   └── orin_run.ps1                 # Syncs repo to Orin, runs inference, pulls outputs/ back
├── tests/                           # 11 unit tests covering schema, ordering, shadows, PSD, git hygiene
├── CITATION.cff                     # GitHub citation metadata
├── LICENSE                          # MIT License
└── pyproject.toml
```

Per-image exported directory (gitignored under `outputs/`):

```text
outputs/<image_id>/
├── layer_00.png              # Nearest foreground RGBA (with causal shadow/reflection)
├── layer_00_albedo.png       # Phase 3 (--intrinsic): diffuse albedo masked to layer alpha
├── layer_00_shading.png      # Phase 3 (--intrinsic): shading masked to layer alpha
├── ...
├── layer_K.png               # Farthest background plane RGBA (gap-free)
├── depth_map.npy             # Raw float32 dense depth map (0.0=near, 1.0=far)
├── preview_recomposite.png   # Forward alpha-composited verification render
├── output.psd                # Layered Photoshop export via psd-tools (bottom-to-top)
└── manifest.json             # Schema-validated metadata, rules, metrics, and per-layer records
```

</details>

---

## Verified Benchmarks (NVIDIA Jetson AGX Orin)

Measured on `robotics@100.71.104.18` (Jetson AGX Orin `aarch64`, L4T R35.6.5, Python 3.8.10, CUDA PyTorch `2.1.0a0+41361538.nv23.06`):

| Scene | Backend | Layers | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | RMSE ↓ | Runtime (s) | Peak VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cats_sofa.jpg` (640×480) | **`objectclear`** (`jixin0101/ObjectClear` fp16) | 6 | **27.53** | 0.8753 | **0.0510** | **0.0420** | 106.77 | 8067.9 |
| `cats_sofa.jpg` (640×480) | `matte_inpaint` (`BiRefNet` + `LaMa`) | 6 | 26.41 | **0.9440** | 0.0661 | 0.0478 | **41.29** | **5798.9** |
| `room_scene.jpg` (640×426) | `matte_inpaint` (`BiRefNet` + `LaMa`) | 27 | **30.14** | **0.9588** | **0.0264** | **0.0311** | 88.03 | — |

Unit tests pass **11/11** on both Windows (`Python 3.13.12`) and Jetson AGX Orin (`Python 3.8.10`).

---

## Installation & CLI Quickstart

### Local Development & Tests

```bash
pip install -e ".[dev]"
python -m pytest -v
```

### Inference & Downstream Editing

```bash
# Decompose a single image or folder (default: objectclear + PSD export)
python -m scene_layers decompose path/to/image.jpg --backend objectclear --export-psd

# Explicitly split an accessory (e.g., hat, backpack) into its own layer
python -m scene_layers decompose path/to/image.jpg --queries "person, backpack, chair"

# Enable Phase 3 linear-radiance intrinsic albedo/shading decomposition
python -m scene_layers decompose path/to/image.jpg --intrinsic

# Downstream move / delete / recolor directly from manifest.json
python scripts/demo_edit.py outputs/cats_sofa/manifest.json --op delete --z 0
python scripts/demo_edit.py outputs/cats_sofa/manifest.json --op move --z 0 --dx -120 --dy 20
python scripts/demo_edit.py outputs/cats_sofa/manifest.json --op recolor --z 0 --hue-shift 0.45

# Benchmark backends
python -m scene_layers eval path/to/dataset --backends objectclear,matte_inpaint --lpips
```

### Jetson AGX Orin Execution

```powershell
# Provisions isolated NVMe environment and syncs/runs remotely from Windows:
.\scripts\orin_run.ps1 -Command "scene_layers decompose samples/cats_sofa.jpg --backend objectclear --lpips"
```

---

## Engineering Improvements & Research Roadmap

### Immediate Engineering Improvements
1. **Untouched-Background Composite Guard (`amodal.py`):** Composite `ObjectClear`'s `clean_bg` back onto the crisp `working_canvas` only inside a feathered mask of `dilated_mask ∪ shadow_zone` to eliminate cumulative SDXL VAE softening on untouched pixels.
2. **Chromaticity-Gated Shadow Extraction (`extract_shadow_aware_rgba`):** Gate halo pixels by color-angle consistency against `clean_bg` so subtle fabric-fold shading differences do not produce tinted fringes.
3. **Configurable Furniture-as-Stuff Override & Top-K Pruning (`semantic.py`):** Support `stuff_override_labels` (e.g., treating unqueried large furniture like `sofa` as background planes) and clutter caps on dense scenes.
4. **Ground-Truth Depth & Phase 3 GPU Benchmarks:** Measure real-scene Kendall's $\tau$ on **Hypersim** / **LayerFolio** and benchmark `--intrinsic` (`prs-eth/marigold-iid-lighting-v1-1`) linear $I \approx A \odot S$ RMSE and relighting edits.

### Research Directions
1. **Single-Pass Depth-Conditioned Multi-Layer Diffusion ($\le 8\text{B}$):** Distill/LoRA-adapt a depth-ordered RGBA-VAE + MMDiT model to fit $\le 24\text{ GB}$ edge GPUs, eliminating sequential $O(M)$ peel runtime and VAE drift.
2. **Differentiable Intrinsic + Shadow Compositing Loss:** Jointly supervise albedo, shading, and shadow alpha via linear-radiance recomposition $I_{\text{lin}} = \sum_z \alpha_z (A_z \odot S_z) \prod_{k < z}(1 - \alpha_k)$ on paired datasets (`DESOBA`, `LayerFolio`, `Hypersim`) to enable physical shadow re-casting when objects move.
3. **3D-Consistent RGB-D Amodal Completion & Edge TensorRT Distillation:** Condition amodal completion on Stage 2 depth/normals for 2.5D parallax consistency, and share visual encoder features with `FP16`/`INT8` TensorRT export toward interactive (`< 10 s`) Orin inference.

---

## Citation & License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) (or GitHub's **Cite this repository** sidebar) for citation metadata.
