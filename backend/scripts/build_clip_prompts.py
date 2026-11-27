"""Embed the zero-shot class prompts with CLIP's text encoder, once.

Zero-shot classification compares an image embedding with one embedding per class.
The classes are fixed, so their text embeddings are computed here and committed
(data/clip_prompts.json); the viewer's backend then only needs CLIP's image encoder.
Prompt ensembling as in the CLIP paper: every class is described in several ways,
each inside several templates, and the normalised embeddings are averaged.

Usage (from the backend/ folder):
    python scripts/build_clip_prompts.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from tryon.garment.models import CLIP_REPO  # noqa: E402

RAW = BACKEND / "data" / "raw" / "clip"
OUT_FILE = BACKEND / "data" / "clip_prompts.json"
FILES = {
    "text_model_quantized.onnx": ("onnx/text_model_quantized.onnx",
                                  "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a"),
    "tokenizer.json": ("tokenizer.json", "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd"),
}
TEMPLATES = ["a photo of {}.", "a product photo of {}.", "{} on a mannequin.", "a flat lay photo of {}.",
             "a museum photo of {}.", "a close-up photo of {}."]
CLASSES = {
    "kind": {
        "tshirt": ["a t-shirt", "a short-sleeved t-shirt", "a tee shirt", "a short-sleeved top"],
        "tanktop": ["a tank top", "a sleeveless top", "a camisole", "a sleeveless blouse"],
        "peplum": ["a peplum top", "a peplum blouse", "a fitted top with a flared ruffle below the waist",
                   "a short-sleeved peplum top", "a sleeveless peplum top"],
        "shirt": ["a long-sleeved shirt", "a blouse", "a button-down shirt", "a long-sleeved top",
                  "a long-sleeved blouse"],
        "dress": ["a dress", "a gown", "a sundress", "a long dress", "a short-sleeved dress", "a sleeveless dress"],
        "skirt": ["a skirt", "a pleated skirt", "a pencil skirt", "a long skirt"],
        "shorts": ["shorts", "a pair of shorts", "denim shorts", "bermuda shorts"],
        "pants": ["trousers", "a pair of pants", "jeans", "suit trousers", "track pants"],
        "kurta": ["a kurta", "an indian kurta", "a long tunic with long sleeves", "a kurti", "a men's kurta"],
        "straight_pants": ["straight-leg trousers", "straight cut pants", "classic straight-leg suit trousers"],
        "palazzo": ["palazzo pants", "flowy palazzo trousers", "very wide flowing palazzo pants", "loose palazzo pants for women"],
    },
    "fabric": {
        "cotton": ["a cotton garment", "plain woven cotton fabric", "a linen garment"],
        "denim": ["a denim garment", "blue jeans fabric", "denim fabric"],
        "satin": ["a shiny satin garment", "a silk garment", "glossy satin fabric"],
        "knit": ["a knitted garment", "a wool sweater fabric", "a jersey knit garment"],
    },
}


def fetch(name: str) -> Path:
    path, sha256 = FILES[name]
    dest = RAW / name
    if not dest.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {name}")
        with urllib.request.urlopen(f"{CLIP_REPO}/{path}", timeout=300) as resp:
            dest.write_bytes(resp.read())
    if hashlib.sha256(dest.read_bytes()).hexdigest() != sha256:
        raise RuntimeError(f"{dest} has the wrong SHA-256 - delete it and retry")
    return dest


def main() -> int:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(fetch("tokenizer.json")))
    text = ort.InferenceSession(str(fetch("text_model_quantized.onnx")), providers=["CPUExecutionProvider"])

    def embed(sentence: str) -> np.ndarray:
        ids = np.array([tokenizer.encode(sentence).ids], np.int64)   # one at a time: no padding
        e = text.run(None, {"input_ids": ids})[0][0]
        return e / np.linalg.norm(e)

    out = {"model": "CLIP ViT-B/32 (OpenAI), quantised ONNX export by Xenova", "templates": TEMPLATES,
           "classes": {}}
    for group, classes in CLASSES.items():
        out["classes"][group] = {}
        for name, phrases in classes.items():
            mean = np.mean([embed(t.format(p)) for p in phrases for t in TEMPLATES], axis=0)
            out["classes"][group][name] = np.round(mean / np.linalg.norm(mean), 6).tolist()
            print(f"  {group}/{name}: {len(phrases) * len(TEMPLATES)} prompts")
    out["descriptions"] = CLASSES
    OUT_FILE.write_text(json.dumps(out))
    print(f"wrote {OUT_FILE.relative_to(BACKEND)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
