#!/usr/bin/env bash
# Provision isolated Python 3.8 + CUDA PyTorch 2.1 environment on Jetson AGX Orin NVMe SSD.
# Never writes caches or venvs to root `/` (which only has ~4.5 GB free).
set -euo pipefail

SSD="/media/robotics/trinetra"
PROJ_DIR="$SSD/scene_layers"
VENV_DIR="$PROJ_DIR/.venv"
BASE_GPU_ENV="$SSD/gpu-env"

export TMPDIR="$SSD/opt/tmp"
export PIP_CACHE_DIR="$SSD/opt/cache/pip"
export HF_HOME="$SSD/opt/cache/huggingface"
export TORCH_HOME="$SSD/opt/cache/torch"
export XDG_CACHE_HOME="$SSD/opt/cache"

mkdir -p "$PROJ_DIR" "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME"

if [ ! -d "$VENV_DIR" ]; then
  echo "[orin_bootstrap] Creating isolated venv at $VENV_DIR inheriting CUDA torch from $BASE_GPU_ENV..."
  "$BASE_GPU_ENV/bin/python" -m venv --system-site-packages "$VENV_DIR"
fi

cat > "$VENV_DIR/bin/orin-python" <<'EOF'
#!/usr/bin/env bash
SSD="/media/robotics/trinetra"
export LD_LIBRARY_PATH="$SSD/opt/libs/root/usr/lib/aarch64-linux-gnu/openblas-pthread${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME="$SSD/opt/cache/huggingface"
export TORCH_HOME="$SSD/opt/cache/torch"
export TMPDIR="$SSD/opt/tmp"
exec /media/robotics/trinetra/scene_layers/.venv/bin/python "$@"
EOF
chmod +x "$VENV_DIR/bin/orin-python"

PY="$VENV_DIR/bin/orin-python"
$PY -m pip install -U "pip<25" wheel setuptools

# Install repo + JetPack 5 (Python 3.8 + PyTorch 2.1) pinned vision stack without touching torch/torchvision
$PY -m pip install --no-deps -e "$PROJ_DIR/repo"
$PY -m pip install \
  "pydantic>=2.7,<2.11" "psd-tools>=1.9.28" "typer>=0.12.0" "pyyaml>=6.0" "typing-extensions>=4.7.0" \
  "transformers==4.46.3" "diffusers>=0.30.2,<0.32.0" "accelerate>=0.30.0,<1.1.0" \
  "huggingface-hub>=0.23.0,<0.26.0" "safetensors>=0.4.0" "einops>=0.7.0" \
  "simple-lama-inpainting==0.1.0" "lpips>=0.1.4" "scikit-image>=0.21.0" \
  "timm==0.9.16" "opencv-python-headless<4.10" "pytest>=7.4" "numpy<1.25" "pillow<11"

# Clone ObjectClear custom SDXL pipeline (weights come from jixin0101/ObjectClear on HF)
mkdir -p "$PROJ_DIR/third_party"
if [ ! -d "$PROJ_DIR/third_party/ObjectClear" ]; then
  git clone --depth 1 https://github.com/zjx0101/ObjectClear.git "$PROJ_DIR/third_party/ObjectClear"
fi
echo "$PROJ_DIR/third_party/ObjectClear" > "$VENV_DIR/lib/python3.8/site-packages/objectclear.pth"

$PY -c "import torch, torchvision, transformers, diffusers, pydantic, psd_tools; \
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), \
'transformers:', transformers.__version__, 'diffusers:', diffusers.__version__, \
'psd_tools:', psd_tools.__version__)"
echo "[orin_bootstrap] Complete."
