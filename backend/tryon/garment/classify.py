"""Zero-shot garment type and fabric from the photo (AI): CLIP (Radford et al. 2021).

CLIP maps images and sentences into one embedding space where matching pairs point
the same way. Zero-shot classification: embed the photo, embed a description of
each class (prompt ensembles, pre-computed by scripts/build_clip_prompts.py), and
take the softmax of 100 x cosine similarity (CLIP's learned logit scale).

The photo is shown to CLIP the way it was trained: the garment cut out on white
(using our segmentation mask), padded to a square, resized to 224 x 224 (bicubic),
normalised with CLIP's mean/std.

Shape prior. CLIP looks at the style (a collar and buttons say "shirt") more than the
proportions, so a knee-length kurta can come out as a shirt. The garment's length over
its body width (bounding-box height over the narrowest row between 45 % and 75 % of the
height, below the sleeves) is about 1.2-1.8 for t-shirts and shirts and 2 or more for
kurtas and dresses. Each kind's CLIP probability is multiplied by a soft (logistic)
likelihood of that length and renormalised: posterior ~ CLIP x prior(length | kind). shape_prior
adds two more outline cues where CLIP is close to a coin toss (peplum vs dress, trouser cuts).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .landmarks import armholes
from .models import session

PROMPTS_FILE = Path(__file__).resolve().parents[2] / "data" / "clip_prompts.json"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073])
STD = np.array([0.26862954, 0.26130258, 0.27577711])
LOGIT_SCALE = 100.0


@lru_cache(maxsize=1)
def class_embeddings() -> dict[str, tuple[list[str], np.ndarray]]:
    classes = json.loads(PROMPTS_FILE.read_text())["classes"]
    return {group: (list(c), np.array(list(c.values()))) for group, c in classes.items()}


def clip_input(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x, y, w, h = cv2.boundingRect(mask)
    pad = int(0.06 * max(w, h))
    cut = np.where(mask[..., None] > 0, image, 255).astype(np.uint8)[y:y + h, x:x + w]
    side = max(w, h) + 2 * pad
    square = np.full((side, side, 3), 255, np.uint8)
    square[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = cut
    rgb = cv2.cvtColor(cv2.resize(square, (224, 224), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    return (((rgb / 255.0) - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


SHORT_TOPS = ("tshirt", "tanktop", "shirt")   # (a peplum top can be tunic length: no length prior)
LONG_TOPS = ("kurta", "dress")


def length_ratio(mask: np.ndarray) -> float:
    """Garment height over its body width (the narrowest row between 45 % and 75 % of the height)."""
    rows = np.flatnonzero(mask.any(axis=1))
    top, bottom = rows[0], rows[-1]
    h = bottom - top
    widths = (mask[top + int(0.45 * h): top + int(0.75 * h)] > 0).sum(axis=1)
    return h / max(int(widths[widths > 0].min()) if (widths > 0).any() else 1, 1)


def length_prior(kind: str, ratio: float) -> float:
    if kind in SHORT_TOPS:
        return float(1 / (1 + np.exp((ratio - 1.95) / 0.08)))
    if kind in LONG_TOPS:
        return float(1 / (1 + np.exp((1.6 - ratio) / 0.1)))
    return 1.0


def _runs(row: np.ndarray) -> list[np.ndarray]:
    xs = np.flatnonzero(row)
    return [] if len(xs) == 0 else np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)


def shape_prior(mask: np.ndarray) -> dict[str, float]:
    """Soft multipliers for kinds CLIP confuses, from the outline (1 = no opinion).

    Peplum vs dress: a narrow waist (narrowest row of 25-65 % of the height) with a flared part below it
    (hem > 1.25 x the waist) that is short (waist -> hem < 1.4 x top -> waist) is a peplum top; a dress
    is longer below the waist. Trouser cuts: where both legs are clearly separate at 60 % and 95 % of
    the height, hem width / knee width < 0.8 is tapered, >= 0.85 not tapered, > 1.1 flared (palazzo).
    Leg width against the waistband did not separate palazzos from straight-cut trousers (0.49 vs 0.47).
    Sleeves: armholes below straps on both sides (landmarks.armholes) make a tank top (x2.5) rather than a
    t-shirt or shirt (x0.4); a sleeve sticking out makes it unlikely (x0.4). A men's singlet was called a
    t-shirt (0.38 vs 0.34) and came out with its straps read as elbow-length sleeves."""
    rows = np.flatnonzero(mask.any(axis=1))
    top, bottom = rows[0], rows[-1]
    h = bottom - top
    width = (mask > 0).sum(axis=1)
    prior: dict[str, float] = {}
    band = np.arange(top + int(0.25 * h), top + int(0.65 * h))
    waist = band[np.argmin(width[band])]
    flare = width[top + int(0.95 * h)] / max(width[waist], 1)
    below = (bottom - waist) / max(waist - top, 1)
    if flare > 1.25 and below < 1.4:
        prior.update(peplum=3.0, dress=0.5)
    legs = [_runs(mask[top + int(f * h)] > 0) for f in (0.6, 0.95)]
    if all(len(r) == 2 for r in legs):
        knee, hem = (np.mean([len(x) for x in r]) for r in legs)
        r = hem / max(knee, 1)
        prior.update(skirt=0.3, dress=0.3)    # two separate legs: trousers, not a skirt
        if r < 0.8:                       # narrowing to the hem: tapered
            prior.update(pants=2.0, straight_pants=0.5, palazzo=0.5)
        elif r >= 0.85:                   # straight or flaring: not tapered (wide straight legs and
            prior.update(pants=0.5)       # palazzos look alike in outline: CLIP decides between them)
            if r > 1.1:
                prior.update(palazzo=2.0)
    sleeveless = armholes(mask)
    if sleeveless:
        prior.update(tanktop=2.5, tshirt=0.4, shirt=0.4)
    elif sleeveless is False:
        prior.update(tanktop=0.4)
    return prior


def classify(image: np.ndarray, mask: np.ndarray) -> dict[str, dict[str, float]] | None:
    """{"kind": {class: probability}, "fabric": {...}}, or None if the CLIP model is not downloaded."""
    sess = session("clip-vit-b32-vision-q.onnx")
    if sess is None or not PROMPTS_FILE.exists():
        return None
    e = sess.run(None, {"pixel_values": clip_input(image, mask)})[0][0]
    e /= np.linalg.norm(e)
    out = {}
    for group, (names, embeddings) in class_embeddings().items():
        logits = LOGIT_SCALE * embeddings @ e
        p = np.exp(logits - logits.max())
        if group == "kind":
            ratio = length_ratio(mask)
            shape = shape_prior(mask)
            p = p * np.array([length_prior(n, ratio) * shape.get(n, 1.0) for n in names]) + 1e-9
        out[group] = {n: round(float(v), 4) for n, v in zip(names, p / p.sum())}
    return out


# ---------------------------------------------------------------- orientation
# Which way up is the photo? A linear probe on the CLIP image embedding (scripts/train_orientation.py)
# gives the probability of each clockwise quarter turn away from upright. The upload is shown to it
# in all 4 turns; hypothesis "the upload is turned by o" predicts turn (o + j) mod 4 for the view
# turned by a further j, and the hypothesis with the highest joint log-likelihood wins.
ORIENTATION_FILE = PROMPTS_FILE.with_name("orientation_probe.json")
ROTATIONS = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}
UPRIGHT_CONFIDENCE = 0.4        # turn the photo only when the vote is this sure (cross-validated: 93 % decided, all right)


def clip_embedding(image: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    sess = session("clip-vit-b32-vision-q.onnx")
    if sess is None:
        return None
    e = sess.run(None, {"pixel_values": clip_input(image, mask)})[0][0]
    return e / np.linalg.norm(e)


@lru_cache(maxsize=1)
def orientation_probe() -> tuple[np.ndarray, np.ndarray] | None:
    if not ORIENTATION_FILE.exists():
        return None
    d = json.loads(ORIENTATION_FILE.read_text())
    return np.array(d["W"]), np.array(d["b"])


def rotate(img: np.ndarray, turns: int) -> np.ndarray:
    """Turn an image by `turns` clockwise quarter turns."""
    turns %= 4
    return img if turns == 0 else cv2.rotate(img, ROTATIONS[turns])


def vote_rotation(E: np.ndarray, W: np.ndarray, b: np.ndarray, confidence: bool = False):
    """Clockwise quarter turns that make the upload upright, from the embeddings E[j] of the upload turned
    by j; with confidence=True also the vote's probability."""
    Z = np.asarray(E) @ W + b
    logp = Z - Z.max(axis=1, keepdims=True)
    logp -= np.log(np.exp(logp).sum(axis=1, keepdims=True))
    score = np.array([sum(logp[j, (o + j) % 4] for j in range(4)) for o in range(4)])
    o = int(np.argmax(score))
    turns = (4 - o) % 4
    if not confidence:
        return turns
    p = np.exp(score - score.max())
    return turns, float(p[o] / p.sum())


def upright_turns(image: np.ndarray, mask: np.ndarray) -> tuple[int, float] | None:
    """(clockwise quarter turns that make the garment upright, confidence), or None without the models."""
    probe = orientation_probe()
    if probe is None or session("clip-vit-b32-vision-q.onnx") is None:
        return None
    E = np.array([clip_embedding(rotate(image, j), rotate(mask, j)) for j in range(4)])
    return vote_rotation(E, *probe, confidence=True)
