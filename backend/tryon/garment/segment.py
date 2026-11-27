"""Garment segmentation: which pixels of the photo are the garment.

AI: U^2-Net (Qin et al. 2020), a salient-object segmentation network, predicts a
per-pixel foreground probability. We run its ONNX export ourselves with the same
preprocessing rembg uses: resize to 320 x 320, scale by the image maximum,
normalise with the ImageNet mean/std; the output is min-max normalised and
resized back.

Fallback without the model: the background is estimated from the image border
(median colour) and pixels far from it in CIE Lab are foreground (Otsu threshold).
Fine for product photos on a plain backdrop.

CV clean-up of either probability map: threshold, morphological opening (removes
specks and thin protrusions), closing (bridges small gaps), keep the largest
connected component, fill interior holes.

Dress forms: a salient-object network keeps a mannequin's torso below the hem as
part of the object. If the mask runs off the bottom of the photo and its width
steps down sharply in its lower part, the narrower part below the step is
re-classified pixel by pixel: kept if its colour (CIE Lab) is closer to the
garment above the step than to the stand at the bottom.

Hangers and the neck of a dress form stick out of the top of the garment (and fill
its neckline). A form standing out of a strapless dress is told apart by its smoothness
(_remove_form). The garment's colours are a k-means palette of the mask's middle band
(prints included) at the centre of the torso; in the top quarter, pixels far from every palette colour form
blobs, and blobs that touch the top of the outline are dropped from the mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .models import session

MAX_SIDE = 1024
U2NET_SIZE = 320
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


@dataclass
class Segmentation:
    image: np.ndarray        # BGR uint8, at most MAX_SIDE px
    mask: np.ndarray         # uint8 0 / 255
    probability: np.ndarray  # float32 0..1 before clean-up
    method: str              # "u2net" | "border"
    occluder: np.ndarray | None = None   # bool: hanger / stand pixels (not fabric, even inside the outline)


def load_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a readable image (JPEG, PNG, WebP ...)")
    scale = MAX_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def u2net_probability(img: np.ndarray, sess) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(img, (U2NET_SIZE, U2NET_SIZE), interpolation=cv2.INTER_LANCZOS4),
                       cv2.COLOR_BGR2RGB).astype(np.float32)
    x = ((rgb / max(rgb.max(), 1.0) - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    pred = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    pred = (pred - pred.min()) / max(pred.max() - pred.min(), 1e-6)
    return cv2.resize(pred, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


def border_probability(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(2, min(img.shape[:2]) // 50)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    dist = cv2.GaussianBlur(dist, (0, 0), 1.5)
    return (dist / max(dist.max(), 1e-6)).astype(np.float32)


def clean_mask(probability: np.ndarray, threshold: float | None = 0.5) -> np.ndarray:
    """Binary garment mask from a probability map (threshold None = Otsu)."""
    p8 = (probability * 255).astype(np.uint8)
    if threshold is None:
        _, mask = cv2.threshold(p8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        mask = np.where(p8 >= threshold * 255, 255, 0).astype(np.uint8)
    k = max(3, int(round(0.012 * min(mask.shape))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        raise ValueError("no garment found in the photo")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = np.where(labels == largest, 255, 0).astype(np.uint8)
    # Fill holes: whatever background the border cannot reach is inside the garment.
    flood = np.pad(255 - mask, 1, constant_values=255)
    cv2.floodFill(flood, None, (0, 0), 0)
    return mask | flood[1:-1, 1:-1]


def remove_stand(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Drop a dress form / stand showing below the garment (see the module docstring)."""
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) == 0 or rows[-1] < mask.shape[0] - 2:
        return mask                                            # does not reach the bottom edge
    top, bottom = rows[0], rows[-1]
    width = (mask > 0).sum(axis=1).astype(float)
    smooth = np.convolve(width, np.ones(9) / 9, mode="same")
    lower = np.arange(int(top + 0.6 * (bottom - top)), bottom - 22)
    if len(lower) == 0:
        return mask
    # relative width lost over 40 rows (a curved hem narrows the outline gradually)
    drop = (smooth[lower - 20] - smooth[lower + 20]) / np.maximum(smooth[lower - 20], 1)
    steps = np.flatnonzero(drop > 0.08)
    if len(steps) == 0:
        return mask
    k = steps[0] + int(np.argmax(drop[steps[0]: steps[0] + 30]))   # the first narrowing: the hem

    step = int(lower[k])
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    garment = np.median(lab[max(top, step - 60):step - 6][mask[max(top, step - 60):step - 6] > 0], axis=0)
    stand = np.median(lab[bottom - 15:bottom + 1][mask[bottom - 15:bottom + 1] > 0], axis=0)
    if np.linalg.norm(garment - stand) < 25:                   # same colour: probably not a stand
        return mask
    below = np.zeros_like(mask, bool)
    below[step - 6:] = mask[step - 6:] > 0
    closer_to_stand = np.linalg.norm(lab - stand, axis=2) < np.linalg.norm(lab - garment, axis=2)
    out = mask.copy()
    out[below & closer_to_stand] = 0
    return clean_mask(out.astype(np.float32) / 255.0)


def remove_hanger(img: np.ndarray, mask: np.ndarray, palette_k: int = 5, far: float = 28.0,
                  return_occluder: bool = False):
    """Drop a hanger or a dress form's neck at the top of the garment (see the module docstring).
    With return_occluder, also the dropped pixels (bool), which may lie inside the final outline."""
    mask, hook = _trim_hook(mask)
    mask, form = _remove_form(img, mask)
    if return_occluder:
        out, drop = _remove_hanger(img, mask, palette_k, far)
        return out, drop | hook | form
    return _remove_hanger(img, mask, palette_k, far)[0]


FORM_NECK_WIDTH = 0.3      # a dress form's neck: one centred run at most this fraction of the widest row ...
FORM_NECK_ROWS = 0.03      # ... for at least this fraction of the outline's height
FORM_SMOOTH = 0.4          # the form is this much smoother (edge energy) than the garment, or less
FORM_TEXTURED = 40.0       # only garments with at least this median edge energy can be told apart from a form
FORM_NECK_SMOOTH = 0.35    # a form's neck column is mostly smooth (0.5-0.75); a shirt's collar is not (0.13)
HANGER_MIN_AREA = 0.01     # a hanger shows as at least this share of the garment's area (2.5 %); smaller dark
                           # or bright blobs at the top are its own parts (a collar's shadow 0.4 %, a drawstring
                           # 0.5 %, a label 0.65 %)


def _remove_form(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A dress form showing above a strapless or low-cut garment: its neck is a narrow centred column at
    the top of the outline, and the form (neck, shoulders, chest) is a smooth surface, where a printed,
    woven or lace garment has texture. Colour alone cannot tell a white form from white lace. The smooth
    region connected to the neck column, in the outline's top 30 %, is dropped. A plain garment is as
    smooth as a form, so nothing is dropped then. A shirt's collar is a narrow centred column too, but
    woven: only a column that is mostly smooth (FORM_NECK_SMOOTH) is a form's neck (a chambray shirt lost
    its collar and the tops of its shoulders over one smooth label on its collar)."""
    none = np.zeros(mask.shape, bool)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if len(rows) < 20:
        return mask, none
    top, h = rows[0], rows[-1] - rows[0]
    cx, w = (cols[0] + cols[-1]) / 2, cols[-1] - cols[0]
    widest = (mask > 0).sum(axis=1).max()
    neck = 0
    for y in rows:
        xs = np.flatnonzero(mask[y])
        runs = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
        if len(runs) != 1 or len(xs) > FORM_NECK_WIDTH * widest or abs(xs.mean() - cx) > 0.1 * w:
            break
        neck += 1
    if neck < FORM_NECK_ROWS * h:
        return mask, none
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    energy = cv2.boxFilter(cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)), -1, (9, 9))
    middle = (slice(top + int(0.4 * h), top + int(0.8 * h)), slice(cols[0] + int(0.3 * w), cols[0] + int(0.7 * w)))
    garment = np.median(energy[middle][mask[middle] > 0]) if (mask[middle] > 0).any() else 0.0
    if garment < FORM_TEXTURED:
        return mask, none
    column = (mask > 0) & (np.arange(mask.shape[0])[:, None] < top + neck)
    if (energy[column] < FORM_SMOOTH * garment).mean() < FORM_NECK_SMOOTH:
        return mask, none                                       # a textured column: a collar, not a form
    smooth = ((energy < FORM_SMOOTH * garment) & (mask > 0)).astype(np.uint8)
    smooth[top + int(0.3 * h):] = 0
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, _, _ = cv2.connectedComponentsWithStats(smooth, connectivity=8)
    in_column = labels[top: top + neck]
    keep = np.unique(in_column[in_column > 0])
    form = np.isin(labels, keep) if len(keep) else none
    if not form.any():
        return mask, none
    form |= (mask > 0) & (np.arange(mask.shape[0])[:, None] < top + neck)     # the whole neck column
    out = np.where(form, 0, mask).astype(np.uint8)
    # the form's outline is not smooth (it contrasts with the backdrop): thin slivers of it remain along
    # its edge; an opening a few % of the garment's width wide clears them from the top of the outline
    k = max(3, int(0.04 * widest) | 1)
    upper = slice(0, top + int(0.3 * h))
    opened = cv2.morphologyEx(out[upper], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    form[upper] |= (out[upper] > 0) & (opened == 0)
    out[upper] = opened
    return clean_mask(out.astype(np.float32) / 255.0), form


def _trim_hook(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A hanger's hook: rows at the top of the outline that are one narrow run near the centre
    (a camisole's two straps are two runs, off-centre). Whatever its colour."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    hook = np.zeros(mask.shape, bool)
    if len(rows) == 0:
        return mask, hook
    w = cols[-1] - cols[0]
    cx = (cols[0] + cols[-1]) / 2
    widest = (mask > 0).sum(axis=1).max()
    out = mask.copy()
    for y in rows:
        xs = np.flatnonzero(mask[y])
        runs = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
        if len(runs) != 1 or len(xs) > 0.06 * widest or abs(xs.mean() - cx) > 0.15 * w:
            break
        hook[y, xs] = True
        out[y] = 0
    if hook.sum() < 0.002 * (mask > 0).sum():         # a few rows of a rounded shoulder, not a hook
        return mask, np.zeros(mask.shape, bool)
    return clean_mask(out.astype(np.float32) / 255.0), hook


def _remove_hanger(img: np.ndarray, mask: np.ndarray, palette_k: int, far: float) -> tuple[np.ndarray, np.ndarray]:
    none = np.zeros(mask.shape, bool)
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) == 0:
        return mask, none
    top, bottom = rows[0], rows[-1]
    h = bottom - top
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    cols = np.flatnonzero(mask.any(axis=0))
    left, w = cols[0], cols[-1] - cols[0]
    middle = (slice(top + int(0.3 * h), top + int(0.7 * h)), slice(left + int(0.3 * w), left + int(0.7 * w)))
    px = lab[middle][mask[middle] > 0]     # the torso's centre: no background trapped beside the sleeves
    if len(px) < 100:
        return mask, none
    palette = _palette(px, palette_k)
    upper = slice(top, top + int(0.25 * h))
    dist = np.min(np.linalg.norm(lab[upper][..., None, :] - palette[None, None], axis=3), axis=2)
    foreign = ((dist > far) & (mask[upper] > 0)).astype(np.uint8)
    foreign = cv2.morphologyEx(foreign, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(foreign, connectivity=8)
    drop = np.zeros_like(foreign, bool)
    area = (mask > 0).sum()
    cols = np.flatnonzero(mask.any(axis=0))
    cx, width = (cols[0] + cols[-1]) / 2, cols[-1] - cols[0]
    for i in range(1, n):
        x, y, w, hh, a = stats[i]
        centred = abs(centroids[i][0] - cx) < 0.2 * width   # hangers and stands are; embroidered sleeves are not
        if y <= 0.03 * h and a > HANGER_MIN_AREA * area and centred:  # reaches the top of the outline
            drop |= labels == i
    if not drop.any():
        return mask, none
    out = mask.copy()
    sub = out[upper]
    grown = cv2.dilate(drop.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    sub[grown] = 0
    occluder = none.copy()
    occluder[upper] = grown
    return clean_mask(out.astype(np.float32) / 255.0), occluder


def fabric_mask(img: np.ndarray, mask: np.ndarray, near: float = 20.0,
                occluder: np.ndarray | None = None) -> np.ndarray:
    """The mask without the background showing through inside the outline (the gap between a hanging
    sleeve and the body, a neckline): pixels close in colour (CIE Lab) to the photo's background
    (the median just outside the mask) and far from the garment's own palette; and without the
    `occluder` pixels (a hanger in front of the collar). The texture fill paints fabric there.
    Backdrop in a gap is often in shadow (a wooden floor between a folded sleeve and the body: 25 from the
    floor's median, nearly all of it lightness). On a coloured backdrop (chroma over 0.75 x `near`) its
    shadow counts too: its hue (a, b within `near` / 2) at up to 3 x `near` darker (54 deep in a gap),
    where far from every garment colour. Not on white, grey or black: a shadow there is grey, like pale
    petals of a print. Deepest in a gap, at its edges, the backdrop is too dark to tell by colour (77 darker
    and 24 off its hue): there a gap found so far grows into the pixels next to it that are no garment
    colour, up to 1.5 % of the garment's size (again on a coloured backdrop only)."""
    if occluder is not None and occluder.any():
        mask = np.where(cv2.dilate(occluder.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0, 0, mask).astype(np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = (cv2.dilate(mask, np.ones((25, 25), np.uint8)) > 0) & (mask == 0)
    if ring.sum() < 50:
        return mask
    background = np.median(lab[ring], axis=0)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    h, w = rows[-1] - rows[0], cols[-1] - cols[0]
    middle = (slice(rows[0] + int(0.3 * h), rows[0] + int(0.7 * h)),
              slice(cols[0] + int(0.3 * w), cols[0] + int(0.7 * w)))
    px = lab[middle][mask[middle] > 0]
    if len(px) < 100:
        return mask
    garment_dist = np.min(np.linalg.norm(lab[..., None, :] - _palette(px)[None, None], axis=3), axis=2)
    shade = background[0] - lab[..., 0]                                     # how much darker than the backdrop
    shadow = (np.linalg.norm(lab[..., 1:] - background[1:], axis=2) < near / 2) & (shade > 0) & (shade < 3 * near)
    coloured = np.linalg.norm(background[1:] - 128.0) > 0.75 * near        # a coloured backdrop
    shadow &= coloured
    see_through = ((np.linalg.norm(lab - background, axis=2) < near) | shadow) & (garment_dist > near) & (mask > 0)
    see_through = cv2.morphologyEx(see_through.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if coloured and see_through.any():
        r = max(2, int(0.015 * min(h, w)))
        reach = cv2.dilate(see_through, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        grown = (((garment_dist > near) & (mask > 0) & reach) | (see_through > 0)).astype(np.uint8)
        _, labels = cv2.connectedComponents(grown, connectivity=8)
        see_through = np.isin(labels, np.unique(labels[see_through > 0])).astype(np.uint8) * (grown > 0)
    return np.where(see_through > 0, 0, mask).astype(np.uint8)


def _palette(px: np.ndarray, k: int = 5) -> np.ndarray:
    """k-means colour palette (CIE Lab) of some garment pixels."""
    if len(px) > 20000:
        px = px[np.random.default_rng(0).choice(len(px), 20000, replace=False)]
    cv2.setRNGSeed(0)              # k-means++ draws from OpenCV's global generator: the same photo, the same palette
    _, _, centres = cv2.kmeans(px.astype(np.float32), k, None,
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3,
                               cv2.KMEANS_PP_CENTERS)
    return centres


def open_leg_gap(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Trouser legs that touch in the photo leave only a thin line of backdrop between them, which the
    mask clean-up closes: the outline then has no crotch until the hem. Such a line (backdrop-coloured,
    near the centre, tall and thin, reaching the gap at the bottom of the outline) is cut open again."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if len(rows) < 20:
        return mask
    top, bottom, h = rows[0], rows[-1], rows[-1] - rows[0]
    cx, w = (cols[0] + cols[-1]) / 2, cols[-1] - cols[0]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = (cv2.dilate(mask, np.ones((25, 25), np.uint8)) > 0) & (mask == 0)
    if ring.sum() < 50:
        return mask
    backdrop = np.linalg.norm(lab - np.median(lab[ring], axis=0), axis=2) < 20
    line = (backdrop & (mask > 0)).astype(np.uint8)
    line = cv2.morphologyEx(line, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))       # bridge JPEG breaks
    n, labels, stats, cent = cv2.connectedComponentsWithStats(line, connectivity=8)
    out = mask.copy()
    for i in range(1, n):
        x, y, ww, hh, a = stats[i]
        if hh > 0.2 * h and ww < 0.08 * w and abs(cent[i][0] - cx) < 0.1 * w and y + hh > bottom - 0.12 * h:
            gap = cv2.dilate((labels == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            gap[y + hh:bottom + 1, x:x + ww] = True          # down to the gap between the hems
            out[gap] = 0
    if (out != mask).any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        out = np.where(labels == largest, 255, 0).astype(np.uint8)
    return out


def segment(img: np.ndarray, use_model: bool = True) -> Segmentation:
    sess = session("u2net.onnx") if use_model else None
    if sess is not None:
        prob, method, threshold = u2net_probability(img, sess), "u2net", 0.5
    else:
        prob, method, threshold = border_probability(img), "border", None
    mask, occluder = remove_hanger(img, remove_stand(img, clean_mask(prob, threshold)), return_occluder=True)
    mask = open_leg_gap(img, mask)
    return Segmentation(img, mask, prob, method, occluder)
