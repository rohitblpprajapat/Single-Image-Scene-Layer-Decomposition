"""Generate a comprehensive PDF technical report in docs/Technical_Report.pdf."""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _make_architecture_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 3.3), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#EEF3FA", ec="#2B5B84"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=8.8, fontweight="bold", color="#112233")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=7.2, color="#334455")

    def arrow(x1, y1, x2, y2, style="-|>", ls="-", color="#2B5B84"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=color, lw=1.4, linestyle=ls))

    box(0.15, 1.25, 1.25, 0.9, "Input RGB", "Raster Image\n(sRGB uint8)", fc="#F4F6F8", ec="#556677")
    box(1.85, 2.05, 2.15, 0.95, "Stage 1: Semantics", "OneFormer + GroundingDINO\n+ SAM + Accessory Merge")
    box(1.85, 0.45, 2.15, 0.95, "Stage 2: Depth & Order", "Depth Anything V2\nBoundary Tie-Breaker")
    box(4.45, 1.25, 1.65, 0.95, "Ordered Plan", "Near -> Far z_index\nThings before Stuff", fc="#FFF7E6", ec="#B26B00")
    box(6.50, 1.25, 2.00, 0.95, "Stage 3: Amodal RGBA", "ObjectClear Peel + Shadow\nAlpha (or BiRefNet+LaMa)", fc="#EAF7EE", ec="#1E7E45")
    box(8.85, 1.25, 1.50, 0.95, "Stage 4: Export", "Porter-Duff Over\nPSD + manifest.json", fc="#F2EEFA", ec="#5E3C99")
    box(6.50, 0.10, 2.00, 0.72, "Stage 5: Phase 3 (--intrinsic)", "Linear Radiance -> Marigold-IID\n(Feature Flagged)", fc="#F9F9FB", ec="#777788")

    arrow(1.42, 1.85, 1.83, 2.50)
    arrow(1.42, 1.55, 1.83, 0.92)
    arrow(4.02, 2.50, 4.43, 1.85)
    arrow(4.02, 0.92, 4.43, 1.58)
    arrow(6.12, 1.72, 6.48, 1.72)
    arrow(8.52, 1.72, 8.83, 1.72)
    arrow(7.50, 1.23, 7.50, 0.84, ls="--", color="#666677")
    arrow(8.52, 0.46, 9.60, 1.23, ls="--", color="#666677")

    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _make_benchmark_chart(out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 2.9), dpi=300)

    backends = ["objectclear\n(cats_sofa)", "matte_inpaint\n(cats_sofa)", "matte_inpaint\n(room_scene)"]
    psnrs = [27.53, 26.41, 30.14]
    lpips_vals = [0.0510, 0.0661, 0.0264]
    runtimes = [106.77, 41.29, 88.03]
    bar_colors = ["#2B5B84", "#4D8FAC", "#6FB39C"]

    axes[0].bar(backends, psnrs, color=bar_colors, width=0.55)
    axes[0].set_title("Recomposition PSNR (dB, higher better)", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, 36)
    axes[0].tick_params(axis="x", labelsize=7.5)
    for i, v in enumerate(psnrs):
        axes[0].text(i, v + 0.8, f"{v:.2f}", ha="center", fontsize=8, fontweight="bold")

    axes[1].bar(backends, lpips_vals, color=bar_colors, width=0.55)
    axes[1].set_title("Perceptual LPIPS (lower better)", fontsize=9, fontweight="bold")
    axes[1].set_ylim(0, 0.085)
    axes[1].tick_params(axis="x", labelsize=7.5)
    for i, v in enumerate(lpips_vals):
        axes[1].text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=8, fontweight="bold")

    axes[2].bar(backends, runtimes, color=bar_colors, width=0.55)
    axes[2].set_title("Orin Total Runtime (seconds)", fontsize=9, fontweight="bold")
    axes[2].set_ylim(0, 130)
    axes[2].tick_params(axis="x", labelsize=7.5)
    for i, v in enumerate(runtimes):
        axes[2].text(i, v + 3.0, f"{v:.1f}s", ha="center", fontsize=8, fontweight="bold")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(pad=0.8)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def build_report(pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        arch_png = tmp_dir / "arch.png"
        chart_png = tmp_dir / "bench.png"
        _make_architecture_diagram(arch_png)
        _make_benchmark_chart(chart_png)

        doc = SimpleDocTemplate(
            str(pdf_path),
            pagesize=letter,
            leftMargin=0.65 * inch,
            rightMargin=0.65 * inch,
            topMargin=0.48 * inch,
            bottomMargin=0.48 * inch,
            title="Single-Image Scene Layer Decomposition - Technical Report",
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ReportTitle", parent=styles["Title"], fontSize=18, leading=22,
            textColor=colors.HexColor("#112233"), spaceAfter=4, alignment=0
        )
        subtitle_style = ParagraphStyle(
            "SubTitle", parent=styles["Normal"], fontSize=9.5, leading=13,
            textColor=colors.HexColor("#445566"), spaceAfter=12
        )
        h1 = ParagraphStyle(
            "H1", parent=styles["Heading1"], fontSize=13, leading=16,
            textColor=colors.HexColor("#1A3B5D"), spaceBefore=10, spaceAfter=5
        )
        h2 = ParagraphStyle(
            "H2", parent=styles["Heading2"], fontSize=10.5, leading=13.5,
            textColor=colors.HexColor("#2B5B84"), spaceBefore=7, spaceAfter=3
        )
        body = ParagraphStyle(
            "Body", parent=styles["Normal"], fontSize=9.2, leading=13.2,
            textColor=colors.HexColor("#1F2933"), spaceAfter=5
        )
        bullet = ParagraphStyle(
            "BulletBody", parent=body, leftIndent=14, firstLineIndent=-8, spaceAfter=3.5
        )
        small_cell = ParagraphStyle(
            "Cell", parent=styles["Normal"], fontSize=8.0, leading=10.5,
            textColor=colors.HexColor("#1F2933")
        )
        header_cell = ParagraphStyle(
            "HeaderCell", parent=small_cell, fontName="Helvetica-Bold",
            textColor=colors.white
        )

        story = []
        story.append(Paragraph("Single-Image Scene Layer Decomposition", title_style))
        story.append(Paragraph(
            "Technical Approach, Architectural Decisions, and Jetson AGX Orin Benchmark Report | "
            "Repo: github.com/rohitblpprajapat/Single-Image-Scene-Layer-Decomposition | December 2026",
            subtitle_style,
        ))

        story.append(Paragraph("1. Executive Summary", h1))
        story.append(Paragraph(
            "We designed, implemented, and benchmarked a reproducible, stage-isolated Python pipeline "
            "(<b>scene_layers</b>) that converts a single photorealistic RGB image into an editable, "
            "depth-ordered multi-layer RGBA representation. Each run produces per-layer RGBA PNGs "
            "(preserving causal cast shadows on foreground objects), a raw float32 <b>depth_map.npy</b>, "
            "a forward-composited <b>preview_recomposite.png</b>, a layered Photoshop <b>output.psd</b>, "
            "and a Pydantic-validated <b>manifest.json</b>. All code, tests, and scripts reside inside "
            "the single workspace repository, and GPU verification was executed on an NVIDIA Jetson AGX Orin "
            "(29 GiB unified memory, L4T R35.6.5, Python 3.8.10, PyTorch 2.1.0 CUDA).",
            body,
        ))

        story.append(Paragraph("2. Pipeline Approach & Stage-Isolated Architecture", h1))
        story.append(RLImage(str(arch_png), width=7.1 * inch, height=2.05 * inch))
        story.append(Spacer(1, 4))

        story.append(Paragraph("Stage 0: Locked Contracts & Ordering Rules (scene_layers/schema.py, color.py)", h2))
        story.append(Paragraph(
            "- <b>Near-to-Far Convention:</b> z_index = 0 is strictly the closest layer to camera and "
            "z_index = K-1 is the farthest background plane. Back-to-front baselines (such as Qwen-Image-Layered) "
            "reverse indices via <i>reverse_back_to_front_stack()</i> before evaluation and export.", bullet
        ))
        story.append(Paragraph(
            "- <b>Granularity Rule:</b> Foreground 'things' get individual instance layers; unqueried accessories "
            "(e.g., hat, backpack, handbag) merge into enclosing parent instances when intersection/area >= 0.75 "
            "unless explicitly queried via <i>--queries</i>; 'stuff' merges into ordered background planes.", bullet
        ))
        story.append(Paragraph(
            "- <b>Shadow-Ownership & Color Rules:</b> Causal cast shadows travel with their casting foreground "
            "layer using standard <i>blend_mode='normal'</i> RGBA PNGs. Phase 3 intrinsic albedo/shading "
            "normalizes radiance via IEC 61966-2-1 <i>srgb_to_linear</i> / <i>linear_to_srgb</i>.", bullet
        ))

        story.append(Paragraph("Stage 1: Semantic Grouping (scene_layers/stages/semantic.py)", h2))
        story.append(Paragraph(
            "Combines <b>shi-labs/oneformer_coco_swin_large</b> panoptic segmentation with "
            "<b>IDEA-Research/grounding-dino-base</b> open-vocabulary detection and <b>facebook/sam-vit-huge</b> "
            "masking. Explicitly queried accessories claim pixels before parent instances so queried items are "
            "not swallowed during disjoint pixel assignment.",
            body,
        ))

        story.append(Paragraph("Stage 2: Dense Depth & Tie Resolution (scene_layers/stages/depth.py)", h2))
        story.append(Paragraph(
            "Predicts dense disparity using <b>depth-anything/Depth-Anything-V2-Large-hf</b> and normalizes "
            "to [0.0 = near, 1.0 = far] distance. Evaluates median depth on a 4-pixel eroded core mask, "
            "resolves close ties (|d_i - d_j| <= 0.02) via shared boundary depth gradients and ground-plane "
            "y_max contact, and guarantees 'things' sort before 'stuff' with <i>residual_bg</i> always last.",
            body,
        ))

        story.append(Paragraph("Stage 3: Amodal Peel & Analytical Shadow Extraction (scene_layers/stages/amodal.py)", h2))
        story.append(Paragraph(
            "In the primary <b>objectclear</b> backend, foreground objects are peeled sequentially near -> far "
            "using <b>jixin0101/ObjectClear</b> (which removes both the object and its cast shadows/reflections "
            "to yield clean background <i>B</i>) paired with <b>ZhengPeng7/BiRefNet</b> soft object alpha. "
            "In the surrounding halo where luminance drops (<i>B > I</i>), an inverse Porter-Duff solver computes "
            "alpha_s = 1 - min_c(I_c / max(B_c, eps)) and F_c = (I_c - (1 - alpha_s) B_c) / alpha_s in [0, 1], "
            "encoding cast shadows in standard normal-blend RGBA. Deeper occluded regions are revealed on the "
            "working canvas before subsequent objects are peeled, and remaining 'stuff' planes are hole-filled "
            "via <b>simple-lama-inpainting</b> (cropped to undo modulo-8 padding).",
            body,
        ))

        story.append(Spacer(1, 4))
        story.append(Paragraph("3. Key Engineering Decisions & Rationale", h1))
        story.append(Paragraph(
            "Every major model, compatibility, and systems decision was driven by verified checkpoint "
            "availability and the measured hardware constraints of the Jetson AGX Orin target:",
            body,
        ))

        decisions = [
            [
                Paragraph("Decision Area", header_cell),
                Paragraph("Choice Taken", header_cell),
                Paragraph("Alternative Considered & Why Rejected / Deferred", header_cell),
            ],
            [
                Paragraph("<b>Causal Shadow & Amodal Peel</b>", small_cell),
                Paragraph("<b>jixin0101/ObjectClear</b> + inverse Porter-Duff shadow-alpha solver", small_cell),
                Paragraph("<b>Rayjryang/LayerDecomp</b> repo is a placeholder shell without public code or weights; hook left in LayerDecompAdapter.", small_cell),
            ],
            [
                Paragraph("<b>JetPack 5 Stack Compatibility</b>", small_cell),
                Paragraph("Meta <b>SAM ViT-Huge</b> + <b>BiRefNet</b>; pin transformers==4.46.3, diffusers==0.31.0", small_cell),
                Paragraph("<b>SAM 2</b> requires Python >=3.10 & PyTorch >=2.3.1, incompatible with JetPack 5 Python 3.8.10 & PyTorch 2.1.0.", small_cell),
            ],
            [
                Paragraph("<b>20B Native Layer Baseline</b>", small_cell),
                Paragraph("Optional <b>QwenLayeredAdapter</b> (with stack reversal) for >=48 GB cloud hosts", small_cell),
                Paragraph("<b>Qwen/Qwen-Image-Layered</b> (~20B MMDiT) requires transformers>=4.51.3, Py>=3.10, and ~40 GB bf16 (>24 GiB Orin pool).", small_cell),
            ],
            [
                Paragraph("<b>Unified Memory & Disk</b>", small_cell),
                Paragraph("Sequential stage unloading + NVMe venv/cache on /media/robotics/trinetra", small_cell),
                Paragraph("Root / has only 4.5 GB free (vs 82 GB on NVMe); CPU offloading saves zero RAM on Jetson unified memory.", small_cell),
            ],
            [
                Paragraph("<b>ObjectClear fp16 Fixes</b>", small_cell),
                Paragraph("Direct safetensors load for CLIPImageEncoder; disable attention slicing & upcast_vae()", small_cell),
                Paragraph("ObjectClear image_prompt_encoder lacked metadata header in transformers 4.46; attention slicing broke head reshape; upcast_vae caused Half/float encode crash.", small_cell),
            ],
            [
                Paragraph("<b>Ordering & Panoptic Fixes</b>", small_cell),
                Paragraph("Use OneFormer metadata['thing_ids']; force residual_bg always at z_index = K-1", small_cell),
                Paragraph("segments_info omitted 'isthing' (mislabeling tv/vase as stuff); residual_bg had shallow median depth and occluded deeper cats on cats_sofa.", small_cell),
            ],
            [
                Paragraph("<b>PSD Cross-Version Export</b>", small_cell),
                Paragraph("Explicit layer.name = name and explicit psd.append(layer) check", small_cell),
                Paragraph("psd-tools 1.10.7 (Py3.8) neither auto-appended PixelLayer.frompil nor preserved name=, unlike 1.29.0 (Py3.13).", small_cell),
            ],
            [
                Paragraph("<b>Phase 3 Intrinsics & Git</b>", small_cell),
                Paragraph("Defer Marigold-IID behind --intrinsic; single-folder repo + strict .gitignore", small_cell),
                Paragraph("Verified MVP delivery first; public GitHub repo blocks all agent files, secrets, weights, and outputs/.", small_cell),
            ],
        ]
        dec_table = Table(decisions, colWidths=[1.35 * inch, 2.35 * inch, 3.45 * inch], repeatRows=1)
        dec_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A3B5D")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FC")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(dec_table)

        story.append(Spacer(1, 10))
        story.append(Paragraph("4. Verification, Benchmarks & Visual Results", h1))
        story.append(Paragraph(
            "- <b>Automated Unit Tests:</b> <b>11/11 passed</b> locally on Windows Python 3.13.12 (1.56s) and "
            "<b>11/11 passed</b> on Jetson AGX Orin Python 3.8.10 (1.24s), covering schema invariants, stack "
            "reversal, accessory merging, depth tie-breaking, analytical shadow extraction, PSD round-trip, "
            "linear-radiance math, and .gitignore hygiene.",
            body,
        ))

        bench_rows = [
            [
                Paragraph("Scene", header_cell),
                Paragraph("Backend", header_cell),
                Paragraph("Layers", header_cell),
                Paragraph("PSNR (dB)", header_cell),
                Paragraph("SSIM", header_cell),
                Paragraph("LPIPS", header_cell),
                Paragraph("RMSE", header_cell),
                Paragraph("Time (s)", header_cell),
                Paragraph("Peak VRAM", header_cell),
            ],
            [
                Paragraph("cats_sofa (640x480)", small_cell),
                Paragraph("<b>objectclear</b>", small_cell),
                Paragraph("6", small_cell),
                Paragraph("<b>27.53</b>", small_cell),
                Paragraph("0.8753", small_cell),
                Paragraph("<b>0.0510</b>", small_cell),
                Paragraph("<b>0.0420</b>", small_cell),
                Paragraph("106.77", small_cell),
                Paragraph("8067.9 MB", small_cell),
            ],
            [
                Paragraph("cats_sofa (640x480)", small_cell),
                Paragraph("matte_inpaint", small_cell),
                Paragraph("6", small_cell),
                Paragraph("26.41", small_cell),
                Paragraph("<b>0.9440</b>", small_cell),
                Paragraph("0.0661", small_cell),
                Paragraph("0.0478", small_cell),
                Paragraph("<b>41.29</b>", small_cell),
                Paragraph("<b>5798.9 MB</b>", small_cell),
            ],
            [
                Paragraph("room_scene (640x426)", small_cell),
                Paragraph("matte_inpaint", small_cell),
                Paragraph("27", small_cell),
                Paragraph("<b>30.14</b>", small_cell),
                Paragraph("<b>0.9588</b>", small_cell),
                Paragraph("<b>0.0264</b>", small_cell),
                Paragraph("<b>0.0311</b>", small_cell),
                Paragraph("88.03", small_cell),
                Paragraph("—", small_cell),
            ],
        ]
        bench_table = Table(
            bench_rows,
            colWidths=[1.14*inch, 0.95*inch, 0.56*inch, 0.68*inch, 0.58*inch, 0.58*inch, 0.58*inch, 0.62*inch, 0.76*inch],
        )
        bench_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A3B5D")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FC")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("ALIGN", (2, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(bench_table)
        story.append(Spacer(1, 4))
        story.append(RLImage(str(chart_png), width=6.9 * inch, height=1.72 * inch))

        story.append(Spacer(1, 4))
        story.append(Paragraph("5. Qualitative Visual Verification & Downstream Editability", h1))
        story.append(Paragraph(
            "Below: <b>cats_sofa</b> decomposed via <i>objectclear</i> (6 layers) and edited using "
            "<i>scripts/demo_edit.py</i> directly from <i>manifest.json</i>. Layer 00 isolates the foreground "
            "cat together with its cast shadows on the pink blanket; deleting or shifting z=00 removes or "
            "translates both the cat and its cast shadows cleanly while uncovering the occluded remote.",
            body,
        ))
        story.append(RLImage(str(Path("docs/assets/cats_sofa_comparison.png")), width=5.9 * inch, height=3.18 * inch))
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            "Below: <b>room_scene</b> (COCO val2017) decomposed via <i>matte_inpaint</i> into 27 depth-ordered "
            "layers (PSNR 30.14 dB, SSIM 0.9588, LPIPS 0.0264), isolating the nearest foreground vase (layer 00) "
            "ahead of midground furniture and background walls/windows.",
            body,
        ))
        story.append(RLImage(str(Path("docs/assets/room_scene_summary.png")), width=5.9 * inch, height=1.48 * inch))
        story.append(Spacer(1, 4))
        story.append(Paragraph("6. Observed Limitations, Improvements & Research Roadmap", h1))
        story.append(Paragraph("6.1 Immediate Engineering Improvements", h2))
        story.append(Paragraph(
            "- <b>Untouched-Pixel Composite Guard:</b> Running 5 sequential ObjectClear peels at short-side 512 "
            "introduced mild VAE softness (27.53 dB PSNR). Compositing <i>clean_bg</i> onto the crisp input "
            "canvas only inside a feathered <i>dilated_mask U shadow_zone</i> preserves untouched background sharpness.", bullet
        ))
        story.append(Paragraph(
            "- <b>Chromaticity-Gated Shadow Extraction:</b> Adding a normalized color-angle check inside the "
            "48 px shadow halo prevents subtle fabric-fold shading shifts from appearing as faint tinted fringes "
            "(seen around the blanket crease in <i>cats_sofa</i> layer 00).", bullet
        ))
        story.append(Paragraph(
            "- <b>Granularity Controls & GT Evaluation:</b> Adding configurable <i>stuff_override_labels</i> (e.g., "
            "treating unqueried large furniture like <i>sofa</i> as background planes), benchmarking Kendall's tau "
            "on ground-truth depth datasets (Hypersim / LayerFolio), and running Phase 3 <i>Marigold-IID</i> "
            "(<i>--intrinsic</i>) GPU relighting benchmarks.", bullet
        ))

        story.append(Paragraph("6.2 Future Research Directions", h2))
        story.append(Paragraph(
            "- <b>Single-Pass Depth-Conditioned Multi-Layer Diffusion (<=8B):</b> Replace sequential O(M) peels "
            "with a depth-ordered RGBA-VAE + Diffusion Transformer distilled/LoRA-adapted to fit <=24 GB edge GPUs, "
            "eliminating cumulative VAE drift and linear peel runtime.", bullet
        ))
        story.append(Paragraph(
            "- <b>Differentiable Linear-Radiance + Shadow Compositing Loss:</b> Jointly supervise per-layer "
            "albedo, shading, and causal shadow alpha via linear compositing "
            "<i>I_lin = sum_z alpha_z (A_z * S_z) prod_{k&lt;z}(1 - alpha_k)</i> on paired datasets (DESOBA, "
            "LayerFolio, Hypersim) to support physical shadow re-casting after object relocation.", bullet
        ))
        story.append(Paragraph(
            "- <b>RGB-D Amodal Completion & Edge TensorRT Distillation:</b> Condition amodal completion on Stage 2 "
            "depth/normals for 2.5D parallax consistency, and share visual backbone features with TensorRT FP16/INT8 "
            "export to lower Jetson AGX Orin latency from 106.8s toward interactive (<10s) rates.", bullet
        ))

        doc.build(story)


if __name__ == "__main__":
    build_report(Path("docs/Technical_Report.pdf"))
    print("Generated docs/Technical_Report.pdf")
