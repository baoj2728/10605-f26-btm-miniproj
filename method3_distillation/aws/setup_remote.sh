#!/bin/bash
# One-time setup on a fresh g5.xlarge (Deep Learning Base OSS Nvidia Driver AMI, Ubuntu 22.04), run from the
# repo root after it is rsynced to ~/btm: a venv with the README's pinned torch, then the models and pool.
set -euo pipefail
cd "$(dirname "$0")/../.."
if ! command -v uv >/dev/null && [ ! -x ~/.local/bin/uv ]; then
  python3 -m pip install --user -q uv 2>/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV=$(command -v uv || echo ~/.local/bin/uv)
$UV venv -q --python 3.12 .venv
$UV pip install -q --python .venv/bin/python torch==2.10.0 numpy huggingface_hub
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
.venv/bin/python code/download_data.py
