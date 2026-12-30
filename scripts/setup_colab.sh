#!/usr/bin/env bash
# Colab / Linux setup for Qwen4-Video-Decision.
# Installs ONLY the packages this project needs WITHOUT replacing Colab's
# preinstalled CUDA-enabled PyTorch/torchvision (so no multi-GB torch download).
set -euo pipefail

python - <<'PY'
import sys
print("python:", sys.version)
try:
    import torch, torchvision
    print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
    print("torchvision:", torchvision.__version__)
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
        print("vram_gb:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
except Exception as exc:
    print("[warn] torch check failed:", exc)
PY

# NOTE: do NOT run `uv sync` / `pip install torch` on Colab: the preinstalled
# torch already matches the A100 driver.  Only add missing packages.
#
# `datasets>=5.2` is required on Colab: the preinstalled datasets 5.0.x pins
# huggingface-hub<2.0, which conflicts with transformers 5.x (needs >=2.4).
# Upgrading datasets together with transformers/hub lets pip resolve cleanly.
pip install -q --upgrade \
  "transformers>=5.0,<6" \
  "datasets>=5.2" \
  "huggingface-hub>=2.4,<3" \
  "peft>=0.15" \
  "accelerate>=1.4" \
  "qwen-vl-utils>=0.0.14" \
  "eva-decord>=0.6.1" \
  "opencv-python-headless>=4.10" \
  "pyyaml>=6.0" \
  "safetensors>=0.5" \
  "einops>=0.8" \
  "tiktoken>=0.9" \
  "xgrammar>=0.2"

python - <<'PY'
import importlib.metadata as md
import transformers, peft, qwen_vl_utils, decord, cv2, torch, datasets
print("transformers:", transformers.__version__)
print("datasets:", datasets.__version__)
print("huggingface-hub:", md.version("huggingface-hub"))
print("peft:", peft.__version__)
print("qwen_vl_utils:", getattr(qwen_vl_utils, "__version__", "ok"))
print("decord:", decord.__version__)
print("cv2:", cv2.__version__)
PY

echo "setup done. Now run:  python -m qwen_video_decision.train --train-config configs/train_colab.yaml --resume"
