"""Pretrained networks used by the garment pipeline, downloaded once by scripts/download_models.py.

All run with onnxruntime on the CPU; no deep-learning framework is needed.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "models"

# name -> (url, sha256). U^2-Net: Qin et al. 2020, Apache-2.0, the ONNX export that rembg uses.
# CLIP ViT-B/32 (OpenAI, MIT), image tower only, 8-bit quantised ONNX export by Xenova, pinned commit.
CLIP_REPO = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/d15189d7028b43f1d3e65039190477f6af591c2a"
MODELS = {
    "u2net.onnx": ("https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
                   "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491"),
    "clip-vit-b32-vision-q.onnx": (f"{CLIP_REPO}/onnx/vision_model_quantized.onnx",
                                   "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"),
    # LaMa (Suvorov et al. 2022, Apache-2.0): big-lama, ONNX export by Carve, pinned commit
    "lama_fp32.onnx": ("https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/"
                       "lama_fp32.onnx", "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"),
}


@lru_cache(maxsize=None)
def session(name: str):
    """An onnxruntime session for a downloaded model, or None if the file is missing."""
    path = MODEL_DIR / name
    if not path.exists():
        return None
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
