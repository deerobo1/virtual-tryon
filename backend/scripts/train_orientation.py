"""Train the photo-orientation probe: which way up is a garment photo? (AI)

Phones and scanners sometimes store a garment photo sideways or upside down. CLIP's
zero-shot prompts are poor at this ("an upside-down photo of a shirt" scores about
the same either way), but its image embedding does encode orientation, so a linear
probe (multinomial logistic regression) on the embedding learns it from very little data.

Training data: every garment photo we have (the museum evaluation set, the samples,
and any extra folders given on the command line), each cut out on white as CLIP sees it,
shown in the 4 orientations (0, 90, 180, 270 degrees clockwise) and also mirrored
left-right (mirroring a 90-degree turn makes it a 270-degree one), labelled by the turn.
Accuracy is estimated by 5-fold cross-validation over photos (all versions of a photo in
the same fold), for the single view and for the 4-view vote that classify.py uses.

Writes data/orientation_probe.json. Usage (from backend/):
    python scripts/train_orientation.py [more photo folders ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from tryon.garment.classify import ORIENTATION_FILE, clip_embedding, rotate, vote_rotation  # noqa: E402
from tryon.garment.segment import load_image, segment  # noqa: E402

L2 = 1e-2
FOLDS = 5


def photos(extra: list[str]) -> list[Path]:
    folders = [BACKEND / "data" / "raw" / "eval", BACKEND / "data" / "samples", *map(Path, extra)]
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted(p for f in folders if f.exists() for p in f.rglob("*") if p.suffix.lower() in exts)



def fit(X: np.ndarray, y: np.ndarray, iters: int = 500, lr: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial logistic regression by gradient descent (features are unit vectors, so it is well scaled)."""
    W, b = np.zeros((X.shape[1], 4)), np.zeros(4)
    Y = np.eye(4)[y]
    for _ in range(iters):
        Z = X @ W + b
        P = np.exp(Z - Z.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / len(X)
        W -= lr * (X.T @ G + L2 * W)
        b -= lr * G.sum(axis=0)
    return W, b


def main() -> int:
    files = photos(sys.argv[1:])
    print(f"{len(files)} photos")
    X, y, group, views = [], [], [], []
    for gi, path in enumerate(files):
        img = load_image(path.read_bytes())
        mask = segment(img).mask
        per_photo = []
        for mirror in (False, True):
            im0, m0 = (cv2.flip(img, 1), cv2.flip(mask, 1)) if mirror else (img, mask)
            for k in range(4):
                X.append(clip_embedding(rotate(im0, k), rotate(m0, k)))
                y.append(k)
                group.append(gi)
            per_photo.append(len(X) - 4)
        views.append(per_photo)
        print(f"  {path.name}")
    X, y, group = np.array(X), np.array(y), np.array(group)

    # cross-validation over photos
    rng = np.random.default_rng(0)
    fold_of = rng.permutation(len(files)) % FOLDS
    single = vote_ok = vote_n = 0
    votes = []
    for f in range(FOLDS):
        test = fold_of[group] == f
        W, b = fit(X[~test], y[~test])
        single += ((X[test] @ W + b).argmax(axis=1) == y[test]).sum()
        for gi in np.flatnonzero(fold_of == f):
            for start in views[gi]:               # the 4 turns of one (mirrored) photo
                E = X[start:start + 4]
                for k in range(4):                # pretend the upload came in turned by k
                    seen = E[[(k + j) % 4 for j in range(4)]]    # its 4 turns, as classify.py makes them
                    turns, conf = vote_rotation(seen, W, b, confidence=True)
                    vote_n += 1
                    vote_ok += turns == (4 - k) % 4
                    votes.append((conf, turns == (4 - k) % 4, k != 0))
    print(f"cross-validated accuracy: single view {single / len(X):.3f}, 4-view vote {vote_ok / vote_n:.3f}")
    votes = np.array(votes)
    for th in (0.3, 0.35, 0.4, 0.45, 0.5, 0.6):
        sure = votes[:, 0] >= th
        print(f"  confidence >= {th}: {sure.mean():.0%} of uploads decided, {votes[sure, 1].mean():.1%} of those right; "
              f"upright uploads turned wrongly: {((votes[:, 2] == 0) & sure & (votes[:, 1] == 0)).sum()}")

    W, b = fit(X, y)
    ORIENTATION_FILE.write_text(json.dumps({
        "model": "linear probe on CLIP ViT-B/32 image embeddings, classes = clockwise quarter turns",
        "photos": len(files), "examples": int(len(X)),
        "cv_accuracy_single": round(float(single / len(X)), 4), "cv_accuracy_vote": round(float(vote_ok / vote_n), 4),
        "W": np.round(W, 5).tolist(), "b": np.round(b, 5).tolist()}))
    print(f"wrote {ORIENTATION_FILE.relative_to(BACKEND)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
