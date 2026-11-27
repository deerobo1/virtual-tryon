"""Generative fill of texture gaps (AI): LaMa (Suvorov et al. 2022, "Resolution-robust Large
Mask Inpainting with Fourier Convolutions").

The garment photo never covers the whole texture panel: where the 3D cloth has no
counterpart in the photo (an underarm hidden by a hanging sleeve, the inside of a
neckline, a stand that was cut out, the fringe at the outline) the warp has no pixels.
Averaging the neighbours (pull-push) fills such holes with a smooth blur, which shows
as smeared patches on a printed or checked fabric. LaMa is a generative inpainting
network: trained adversarially on millions of photos with large masked regions, it
continues stripes, checks and weaves into the hole. Its fast Fourier convolutions see
the whole image in every layer, so a repeating pattern far from the hole still guides
the fill.

The ONNX export (big-lama, Apache-2.0) takes a fixed 512 x 512 RGB image in 0..1 and a
binary mask (1 = fill) and returns RGB in 0..255, on the CPU in a few seconds. The
region around the holes is cropped, scaled to 512, filled, scaled back, and only the hole
pixels are replaced (with a soft edge), so the photo's own pixels keep their resolution.

Without the model file, OpenCV's Telea inpainting (fast marching, a classical method)
is used instead.

The same network also makes the fabric tile for the back seamless (seamless_tile).
"""

from __future__ import annotations

import cv2
import numpy as np

from .models import session

LAMA = "lama_fp32.onnx"
LAMA_SIZE = 512
ENABLED = True          # False: always the classical fill (the test suite, for speed)


def available() -> bool:
    return ENABLED and session(LAMA) is not None


def inpaint(img: np.ndarray, hole: np.ndarray, context: int = 48) -> tuple[np.ndarray, str]:
    """(img with the `hole` pixels (uint8 mask > 0) filled, method). BGR uint8 in and out."""
    hole = (hole > 0).astype(np.uint8)
    if not hole.any():
        return img, "none"
    sess = session(LAMA) if ENABLED else None
    if sess is None:
        return cv2.inpaint(img, hole * 255, 5, cv2.INPAINT_TELEA), "telea"

    # crop: the holes' bounding box plus context, as a square
    ys, xs = np.nonzero(hole)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = int(max(xs.max() - xs.min(), ys.max() - ys.min()) + 2 * context)
    side = min(max(side, 128), max(img.shape[:2]))
    x0 = int(np.clip(cx - side / 2, 0, max(img.shape[1] - side, 0)))
    y0 = int(np.clip(cy - side / 2, 0, max(img.shape[0] - side, 0)))
    crop = img[y0:y0 + side, x0:x0 + side]
    m = hole[y0:y0 + side, x0:x0 + side]
    h, w = crop.shape[:2]

    rgb = cv2.cvtColor(cv2.resize(crop, (LAMA_SIZE, LAMA_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    m512 = cv2.resize(m, (LAMA_SIZE, LAMA_SIZE), interpolation=cv2.INTER_NEAREST)
    m512 = cv2.dilate(m512, np.ones((5, 5), np.uint8))          # LaMa prefers a little margin
    out = sess.run(None, {"image": (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None],
                          "mask": m512.astype(np.float32)[None, None]})[0][0]
    fill = cv2.cvtColor(np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    fill = cv2.resize(fill, (w, h), interpolation=cv2.INTER_CUBIC)

    # replace the hole pixels, blending over a few pixels at the hole's edge
    soft = cv2.GaussianBlur(cv2.dilate(m, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)
    soft = np.maximum(soft, m.astype(np.float32))[..., None]
    result = img.copy()
    result[y0:y0 + h, x0:x0 + w] = (soft * fill + (1 - soft) * crop).astype(np.uint8)
    return result, "lama"


def seamless_tile(patch: np.ndarray, seam: float = 0.12) -> np.ndarray:
    """A tileable texture from a square photo patch: roll it by half its size (the wrap-around edges now
    meet in a cross through the middle, everything at its border continues across the tile boundary)
    and inpaint a band of `seam` x size around that cross."""
    p = patch.shape[0]
    rolled = np.roll(patch, (p // 2, p // 2), axis=(0, 1))
    band = max(4, int(seam * p / 2))
    hole = np.zeros((p, p), np.uint8)
    hole[p // 2 - band: p // 2 + band] = 1
    hole[:, p // 2 - band: p // 2 + band] = 1
    return inpaint(rolled, hole, context=p)[0]


def warm_up() -> None:
    """Load LaMa and run it once (the first run of an onnxruntime session is several times slower)."""
    if available():
        img = np.full((LAMA_SIZE, LAMA_SIZE, 3), 128, np.uint8)
        hole = np.zeros((LAMA_SIZE, LAMA_SIZE), np.uint8)
        hole[200:300, 200:300] = 1
        inpaint(img, hole)
