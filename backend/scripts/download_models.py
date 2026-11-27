"""Download the pretrained networks used by the garment pipeline (about 475 MB, once).

  u2net.onnx                  176 MB  garment segmentation (U^2-Net)
  clip-vit-b32-vision-q.onnx   89 MB  zero-shot garment type and fabric (CLIP image encoder)
  lama_fp32.onnx              208 MB  generative fill of texture gaps (LaMa inpainting)

All are checked against pinned SHA-256 hashes. Without them the app still runs:
segmentation falls back to a background-colour method, the garment type is
chosen by hand and texture gaps are filled by classical inpainting.

Usage (from the backend/ folder):
    python scripts/download_models.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tryon.garment.models import MODEL_DIR, MODELS  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in MODELS.items():
        dest = MODEL_DIR / name
        if dest.exists() and sha256(dest) == expected:
            print(f"  {name}: already there")
            continue
        print(f"  {name}: downloading {url.split('/')[2]} ...")
        part = dest.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=600) as resp, part.open("wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        if sha256(part) != expected:
            part.unlink()
            raise RuntimeError(f"{name}: SHA-256 mismatch, download corrupted - run again")
        part.replace(dest)
        print(f"  {name}: ok ({dest.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
