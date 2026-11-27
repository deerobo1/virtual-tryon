"""Garment landmarks from a silhouette mask (CV).

The same detector runs on the photo's mask and on a rendered front view of the
3D shell, so both get landmarks with the same meaning, and the pairs drive the
warp of the photo onto the shell (texture.py).

From the outer contour and its convex hull:
  * convexity defects (where the contour leaves the hull) are concavities: the
    deepest one at the top centre is the neckline, its two hull ends are the
    neck points where the shoulders begin; the deepest one on each side below
    them is an armpit (or the armhole of a sleeveless dress);
  * extreme points: sleeve ends are the outermost points at or above armpit
    level; hem corners maximise depth +/- sideways position, skirt waistband
    corners minimise it;
  * the waist of a dress is the narrowest mask row between armpits and hem;
  * trousers and shorts: waistband corners, the crotch (deepest concavity at the
    bottom centre) and an outer and inner hem corner per leg.
width_profile() measures the garment's width row by row (the silhouette that
process.py turns into the 3D cloth's flare or taper).
Left and right are image left and right; image right is the wearer's left.
"""

from __future__ import annotations

import cv2
import numpy as np

SLEEVED = {"tshirt", "shirt", "kurta"}
SKIRT_LIKE = ("skirt",)
HIDDEN_UNDERARM_LIMIT = 0.75    # neck -> underarm drop over torso width beyond which the underarm is hidden
HIDDEN_UNDERARM_DROP = 0.5      # ... and where it is put instead


def outer_contour(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("empty mask")
    return max(contours, key=cv2.contourArea)[:, 0, :]


HOLLOW_DEPTH = 0.04     # a hollow at a side of the outline's upper half at least this deep (x its width) ...
SLEEVE_REACH = 0.46     # ... starting at least this far out from the centre (x width): under a sleeve
STRAP_REACH = 0.43      # ... starting at most this far out: an armhole below a strap


def armholes(mask: np.ndarray) -> bool | None:
    """Sleeveless (True), sleeved (False) or can't tell (None), from the hollows at the sides of the
    outline's upper half (concavities off the centre). Under a sleeve, the hollow starts at the sleeve's
    end, at the garment's full width (0.49-0.51 of it from the centre on every sleeved field-test top,
    oversized and dropped-shoulder ones included); an armhole starts at a strap, inside it (0.32-0.40 on
    both singlets). A strapless top or sleeves laid along the sides leave no such hollows on both sides.
    Outline widths alone could not tell a singlet from an oversized tee."""
    c = outer_contour(mask)
    x0, y0, w, h = cv2.boundingRect(c)
    m = cv2.moments(mask, binaryImage=True)
    cx = m["m10"] / m["m00"]
    hull = cv2.convexHull(c, returnPoints=False)
    defects = cv2.convexityDefects(c, np.sort(hull, axis=0))
    defects = [] if defects is None else defects.reshape(-1, 4)
    reach = []
    for side in (-1, 1):
        best = None
        for s, e, f, d in defects:
            depth, (xf, yf) = d / 256.0, c[f]
            if side * (xf - cx) < 0.12 * w or not 0.03 < (yf - y0) / h < 0.55 or depth < HOLLOW_DEPTH * w:
                continue
            if best is None or depth > best[0]:
                upper = s if c[s][1] < c[e][1] else e
                best = (depth, abs(c[upper][0] - cx) / w)
        if best is not None:
            reach.append(best[1])
    if any(r >= SLEEVE_REACH for r in reach):
        return False
    if len(reach) == 2 and all(r <= STRAP_REACH for r in reach):
        return True
    return None


def detect_landmarks(mask: np.ndarray, kind: str, sleeves: bool | None = None,
                     strapless: bool = False) -> dict[str, tuple[float, float]]:
    """Named landmarks in pixel coordinates (x right, y down). `sleeves` defaults to the kind's usual.
    A strapless top has no neckline or underarms: its top edge's corners stand in for both, and its
    waist is the narrowest row of its upper half."""
    if strapless:
        return _strapless_landmarks(mask, kind)
    sleeves = kind in SLEEVED if sleeves is None else sleeves
    c = outer_contour(mask)
    x0, y0, w, h = cv2.boundingRect(c)
    xs, ys = c[:, 0].astype(float), c[:, 1].astype(float)
    m = cv2.moments(mask, binaryImage=True)
    cx = m["m10"] / m["m00"]
    u, v = (xs - x0) / w, (ys - y0) / h                         # contour in its bounding box, 0..1
    pt = lambda i: (float(xs[i]), float(ys[i]))                 # noqa: E731
    out: dict[str, tuple[float, float]] = {}

    def corner(sx: float, sy: float, keep: np.ndarray) -> int:
        """Index of the contour point furthest in direction (sx, sy) (in box units) among `keep`."""
        score = np.where(keep, sx * u + sy * v, -np.inf)
        return int(np.argmax(score))

    if kind in SKIRT_LIKE:
        out["top_l"], out["top_r"] = pt(corner(-1, -1, v < 0.5)), pt(corner(1, -1, v < 0.5))
        out["hem_l"], out["hem_r"] = pt(corner(-1, 1, v > 0.5)), pt(corner(1, 1, v > 0.5))
        return out

    hull = cv2.convexHull(c, returnPoints=False)
    defects = cv2.convexityDefects(c, np.sort(hull, axis=0))
    defects = [] if defects is None else defects.reshape(-1, 4)          # (N, 4) in OpenCV 5, (N, 1, 4) before
    found = [(s, e, f, d / 256.0) for s, e, f, d in defects]

    if kind in ("pants", "straight_pants", "palazzo", "shorts"):
        # Waistband corners; the crotch is the deepest concavity at the bottom centre (between the
        # legs); each leg's hem has an outer and an inner corner in that leg's bottom band.
        out["top_l"], out["top_r"] = pt(corner(-1, -1, v < 0.3)), pt(corner(1, -1, v < 0.3))
        crotch = [(d, f) for s, e, f, d in found if abs(xs[f] - cx) < 0.2 * w and v[f] > 0.15]
        out["crotch"] = pt(max(crotch)[1]) if crotch else (cx, y0 + 0.35 * h)
        split = out["crotch"][0]
        for side, name in ((-1, "l"), (1, "r")):
            leg = (side * (xs - split) > 0) & (ys > out["crotch"][1])
            if not leg.any():
                raise ValueError("could not find the legs on the garment outline")
            band = leg & (ys > ys[leg].max() - 0.06 * h)
            outer = int(np.argmax(np.where(band, side * xs + 0.25 * ys, -np.inf)))   # ties: the lowest
            inner = int(np.argmin(np.where(band, side * xs - 0.25 * ys, np.inf)))
            out[f"hem_{name}o"], out[f"hem_{name}i"] = pt(outer), pt(inner)
        return out

    # The neckline: a concavity at the top centre whose two hull ends are both at the top (an
    # underarm concavity of a wide dress can also lie near the centre, but it ends at the hem).
    neck = [(d, s, e, f) for s, e, f, d in found        # (a dip, not a pixel step of a slanted collar's edge)
            if abs(xs[f] - cx) < 0.2 * w and v[f] < 0.3 and v[s] < 0.15 and v[e] < 0.15 and d > 0.01 * w]
    if neck:
        _, s, e, f = max(neck)
        neck_idx = sorted([s, e], key=lambda i: xs[i])
        out["neck"] = pt(f)
        # A shirt laid flat with its arms straight out has one shallow dip across its whole top edge; its
        # ends are the sleeve tops, not the neck. A neckline is narrow: farther out, use the fallback below.
        if max(abs(xs[i] - cx) for i in neck_idx) > 0.25 * w:
            neck = []
            del out["neck"]                 # (kept, it pulled a shoulder onto the panel's centre front)
    if not neck:
        # No dip. A shirt laid flat has its collar standing up between the shoulders: the neckline is where
        # the collar meets them, the hollow on each side of it (the topmost outline points beside the centre
        # put one on top of a tilted collar, the other on a shoulder: a skewed front). Otherwise the topmost
        # points beside the centre.
        bases = []
        for side in (-1, 1):
            hollows = [(d, f) for s, e, f, d in found
                       if 0.02 * w < side * (xs[f] - cx) < 0.3 * w and v[f] < 0.25 and d > 0.02 * w]
            if hollows:
                bases.append(int(max(hollows)[1]))
        neck_idx = bases if len(bases) == 2 else []
    if not neck and not neck_idx:                               # no dip, no collar: beside the centre
        for side in (-1, 1):
            near = np.flatnonzero(np.abs(xs - (cx + side * 0.12 * w)) < 0.03 * w)
            neck_idx.append(int(near[np.argmin(ys[near])]))
    out["neck_l"], out["neck_r"] = pt(neck_idx[0]), pt(neck_idx[1])
    neck_y = (out["neck_l"][1] + out["neck_r"][1]) / 2

    for name, side, n_i in (("armpit_l", -1, neck_idx[0]), ("armpit_r", 1, neck_idx[1])):
        if sleeves:   # the concavity between sleeve and body
            cands = [(d, f) for s, e, f, d in found
                     if side * (xs[f] - cx) > 0.08 * w and ys[f] > neck_y + 0.05 * h and v[f] < 0.75]
            if cands:
                # The underarm is the topmost sharp concave corner of the concavity: on a peplum or
                # belted top the waist notch below it is deeper and can share the same concavity.
                _, f = max(cands)
                s, e = next((s, e) for s, e, ff, _ in found if ff == f)
                corners = _concave_corners(mask, xs, ys, s, e, h)
                out[name] = pt(corners[0] if corners else f)
                continue
            # no clear notch (lace, soft fabric): fall through to the outline walk below
        if not sleeves:
            # Sleeveless: the armhole's bottom is a notch in the side, below which the side seam runs on
            # (a singlet that widens towards its hem never stops moving outwards, so the walk below
            # would overshoot): the deepest concavity on this side in the upper half.
            notch = [(d, f) for s, e, f, d in found
                     if side * (xs[f] - cx) > 0.15 * w and 0.08 < v[f] < 0.5 and d > 0.01 * w]
            if notch:
                out[name] = pt(max(notch)[1])
                continue
        # Otherwise walk along the outline from the strap top (the neck point) away from the
        # neckline. The armhole curves outwards; the underarm is the first point where the outline
        # stops moving outwards and turns down the side seam (first local maximum of the extent).
        out[name] = pt(_underarm(xs, ys, n_i, side, cx, w, h))
    # Sleeveless garments are symmetric: if the two armpits disagree in height, trust the higher one (an armhole
    # comes before the waist) and put the other at the same row, on the outline of its own side.
    (lx, ly), (rx, ry) = out["armpit_l"], out["armpit_r"]
    if not sleeves and abs(ly - ry) > 0.08 * h:
        row = int(min(ly, ry))
        cols = np.flatnonzero(mask[row])
        if ly > ry:
            out["armpit_l"] = (float(cols[0]), float(row))
        else:
            out["armpit_r"] = (float(cols[-1]), float(row))
    if sleeves:
        # Long sleeves hanging over the body hide the underarm: the first visible gap between sleeve and
        # body is then far down (near the elbow). Dropped shoulders (an oversized tee) put the sleeve's
        # seam far down the arm, and the corner as low. Sewn tops have their underarm about half the
        # torso's width below the neck; much lower means one of these, so it is put at that height on
        # the side (lengths are measured from there). Where the sleeve meets the body is kept as
        # underarm_l / underarm_r: above it the body's own outline is not seen.
        width = abs(out["armpit_r"][0] - out["armpit_l"][0])
        expected = neck_y + HIDDEN_UNDERARM_DROP * width
        on_outline = {name: out[name] for name in ("armpit_l", "armpit_r")}     # where the sleeve meets the body
        if max(y for _, y in on_outline.values()) - neck_y > HIDDEN_UNDERARM_LIMIT * width:
            for name in ("armpit_l", "armpit_r"):
                x, y = out[name]
                out[name] = (x, float(min(y, expected)))
                out[name.replace("armpit", "underarm")] = (x, y)
    pit_y = max(out["armpit_l"][1], out["armpit_r"][1])

    if sleeves:
        # The sleeve is the outline from the neck point over the shoulder to the armpit (the short
        # way round); its cuff is the point of that path that sticks out farthest sideways. This
        # holds for short sleeves sticking out and for long ones hanging below the hem.
        n = len(xs)
        for name, n_i, pit in (("sleeve_l", neck_idx[0], on_outline["armpit_l"]),
                               ("sleeve_r", neck_idx[1], on_outline["armpit_r"])):
            p_i = int(np.argmin(np.hypot(xs - pit[0], ys - pit[1])))
            forward = (p_i - n_i) % n
            path = (n_i + np.arange(forward + 1)) % n if forward <= n - forward else (n_i - np.arange(n - forward + 1)) % n
            out[name] = pt(int(path[np.argmax(np.abs(xs[path] - cx))]))

    # Hem corners: the outermost points of the outline's bottom band, below the armpits and, with
    # sleeves, between them (long cuffs can hang lower than the hem).
    below = ys > pit_y + 0.1 * h
    if sleeves:
        margin = 0.15 * w
        below &= (xs > out["armpit_l"][0] - margin) & (xs < out["armpit_r"][0] + margin)
    band = below & (ys > ys[below].max() - 0.06 * h)
    lower = 0.25 * ys                                       # among equally outer points, the lowest
    out["hem_l"] = pt(int(np.argmin(np.where(band, xs - lower, np.inf))))
    out["hem_r"] = pt(int(np.argmax(np.where(band, xs + lower, -np.inf))))

    if kind in ("dress", "kurta", "peplum"):
        hem_y = min(out["hem_l"][1], out["hem_r"][1])
        rows = np.arange(int(pit_y + 0.05 * h), int(pit_y + 0.6 * (hem_y - pit_y)))
        widths = [(np.count_nonzero(mask[r]), r) for r in rows if np.count_nonzero(mask[r])]
        if widths:
            _, r = min(widths)
            cols = np.flatnonzero(mask[r])
            out["waist_l"], out["waist_r"] = (float(cols[0]), float(r)), (float(cols[-1]), float(r))
            if kind == "peplum":
                out.update(_seam(mask, r, hem_y))
    return out


def _seam(mask: np.ndarray, waist_row: int, hem_y: float) -> dict[str, tuple[float, float]]:
    """Where a peplum's flare starts: the first row below the waist 10 % wider than the waist."""
    w0 = np.count_nonzero(mask[waist_row])
    for r in range(waist_row, int(hem_y)):
        if np.count_nonzero(mask[r]) > 1.1 * w0:
            cols = np.flatnonzero(mask[r])
            return {"seam_l": (float(cols[0]), float(r)), "seam_r": (float(cols[-1]), float(r))}
    return {}


def _strapless_landmarks(mask: np.ndarray, kind: str) -> dict[str, tuple[float, float]]:
    c = outer_contour(mask)
    x0, y0, w, h = cv2.boundingRect(c)
    xs, ys = c[:, 0].astype(float), c[:, 1].astype(float)
    u, v = (xs - x0) / w, (ys - y0) / h
    pt = lambda i: (float(xs[i]), float(ys[i]))                 # noqa: E731

    def corner(sx: float, sy: float, keep: np.ndarray) -> int:
        return int(np.argmax(np.where(keep, sx * u + sy * v, -np.inf)))

    out = {"neck_l": pt(corner(-1, -1, v < 0.15)), "neck_r": pt(corner(1, -1, v < 0.15))}
    top_y = (out["neck_l"][1] + out["neck_r"][1]) / 2
    out["neck"] = ((out["neck_l"][0] + out["neck_r"][0]) / 2, top_y)
    out["armpit_l"], out["armpit_r"] = out["neck_l"], out["neck_r"]
    band = v > 0.94
    out["hem_l"], out["hem_r"] = pt(corner(-1, 0.25, band)), pt(corner(1, 0.25, band))
    if kind in ("dress", "kurta", "peplum"):
        hem_y = min(out["hem_l"][1], out["hem_r"][1])
        rows = np.arange(int(top_y + 0.06 * h), int(top_y + 0.55 * (hem_y - top_y)))
        widths = [(np.count_nonzero(mask[r]), r) for r in rows if np.count_nonzero(mask[r])]
        if widths:
            _, r = min(widths)
            cols = np.flatnonzero(mask[r])
            out["waist_l"], out["waist_r"] = (float(cols[0]), float(r)), (float(cols[-1]), float(r))
    return out


def _concave_corners(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray, start: int, end: int, h: float) -> list[int]:
    """Sharp concave corners of the outline between two contour indices, topmost first.

    At point i the outline turns by the angle between the chords to i - k and i + k; a corner is
    concave (a notch, not a hem corner) when the middle of p(i-k) and p(i+k) lies outside the mask."""
    n = len(xs)
    k = max(3, int(0.03 * h))
    span = (start + np.arange(((end - start) % n) + 1)) % n
    out = []
    for i in span[k:-k] if len(span) > 2 * k else []:
        a = np.array([xs[i - k] - xs[i], ys[i - k] - ys[i]])
        b = np.array([xs[(i + k) % n] - xs[i], ys[(i + k) % n] - ys[i]])
        cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        mx = int(round((xs[i - k] + xs[(i + k) % n]) / 2))
        my = int(round((ys[i - k] + ys[(i + k) % n]) / 2))
        inside = 0 <= my < mask.shape[0] and 0 <= mx < mask.shape[1] and mask[my, mx] > 0
        if cos > -0.6 and not inside:     # turns by more than ~53 degrees, into a notch
            out.append((cos, int(i)))
    # keep the sharpest point of each corner, then order by height
    out.sort(reverse=True)
    picked: list[int] = []
    for _, i in out:
        if all(abs(ys[i] - ys[j]) + abs(xs[i] - xs[j]) > 2 * k for j in picked):
            picked.append(i)
    return sorted(picked, key=lambda i: ys[i])


def _underarm(xs: np.ndarray, ys: np.ndarray, start: int, side: int, cx: float, w: float, h: float) -> int:
    n = len(xs)
    step = max(1, n // 400)
    ahead = max(3, n // 100)
    # walk in the direction in which the outline moves outwards from the strap top
    direction = 1 if side * (xs[(start + ahead) % n] - xs[(start - ahead) % n]) > 0 else -1
    path = (start + direction * np.arange(0, n // 2, step)) % n
    path = path[ys[path] < ys[start] + 0.45 * h]
    extent = np.convolve(side * (xs[path] - cx), np.ones(5) / 5, mode="same")
    for k in range(2, len(path) - 2):
        rest = extent[k:k + max(3, len(path) // 10)]
        if extent[k] >= rest.max() and extent[k] - rest.min() > 0.02 * w and ys[path[k]] > ys[start] + 0.03 * h:
            return int(path[k])
    return int(path[np.argmax(extent)])


def draw_landmarks(image: np.ndarray, mask: np.ndarray, points: dict[str, tuple[float, float]]) -> np.ndarray:
    """The photo with the garment outline and its landmarks, for the UI."""
    out = image.copy()
    dim = mask == 0
    out[dim] = (out[dim] * 0.35 + 255 * 0.65).astype(np.uint8)
    cv2.drawContours(out, [outer_contour(mask)[:, None, :]], -1, (60, 160, 40), max(2, out.shape[0] // 300))
    r = max(4, out.shape[0] // 120)
    for name, (x, y) in points.items():
        cv2.circle(out, (int(x), int(y)), r, (40, 40, 220), -1, cv2.LINE_AA)
        cv2.circle(out, (int(x), int(y)), r, (255, 255, 255), max(1, r // 4), cv2.LINE_AA)
    return out


SLEEVE_TS = (0.15, 0.5, 0.8)    # where along the sleeve its width is measured (shoulder 0 -> cuff 1)


def sleeve_widths(mask: np.ndarray, p: dict, ts=SLEEVE_TS) -> np.ndarray | None:
    """Width of the sleeves at fractions `ts` along them (mean of both sides), or None.

    A sleeve is the garment beyond the body's side (outside the underarm, above the hem). Its axis runs
    from its root (the pixels along the side line) to its tip (the farthest pixels from the root);
    along it the sleeve is cut into bins and each bin's width across the axis is measured (a robust
    percentile range). Holds for sleeves sticking
    out and hanging down alike."""
    if not all(k in p for k in ("armpit_l", "armpit_r", "hem_l", "hem_r")):
        return None
    ys, xs = np.nonzero(mask)
    hem_y = min(p["hem_l"][1], p["hem_r"][1])
    out = []
    for s, side in (("l", -1), ("r", 1)):
        x_side = p[f"armpit_{s}"][0]
        keep = (side * (xs - x_side) > 2) & (ys < hem_y)
        if keep.sum() < 200:
            return None
        P = np.column_stack([xs[keep], ys[keep]]).astype(float)
        out_x = side * (P[:, 0] - x_side)
        root = P[out_x < np.percentile(out_x, 5) + 3].mean(axis=0)       # where the sleeve leaves the body
        d = np.linalg.norm(P - root, axis=1)
        tip = P[d > np.percentile(d, 95)].mean(axis=0)                     # the cuff end
        u = (tip - root) / max(np.linalg.norm(tip - root), 1e-6)
        c = root
        a = (P - c) @ u
        v = (P - c) @ np.array([-u[1], u[0]])
        lo, hi = np.percentile(a, 1), np.percentile(a, 99)
        widths = []
        for t in ts:
            band = np.abs(a - (lo + t * (hi - lo))) < 0.06 * (hi - lo)
            if band.sum() < 10:
                return None
            widths.append(np.percentile(v[band], 98) - np.percentile(v[band], 2))
        out.append(widths)
    return np.mean(out, axis=0)


def sleeve_fullness(mask: np.ndarray, p: dict) -> float | None:
    """How much fabric the sleeves have: their area (beyond the body's side, above the hem; mean of
    both) over the squared distance between the underarms, which cancels the photo's scale."""
    if not all(k in p for k in ("armpit_l", "armpit_r", "hem_l", "hem_r")):
        return None
    ys, xs = np.nonzero(mask)
    hem_y = min(p["hem_l"][1], p["hem_r"][1])
    width = abs(p["armpit_r"][0] - p["armpit_l"][0])
    areas = [((side * (xs - p[f"armpit_{s}"][0]) > 2) & (ys < hem_y)).sum() for s, side in (("l", -1), ("r", 1))]
    return float(np.mean(areas) / max(width, 1) ** 2)


def width_profile(mask: np.ndarray, top_y: float, bottom_y: float, n: int = 24) -> np.ndarray:
    """Width of the garment's body at n heights from top_y to bottom_y (pixels): in each mask row,
    the run of garment pixels around the centre line (so sleeves hanging beside the body don't count)."""
    m = cv2.moments(mask, binaryImage=True)
    cx = int(round(m["m10"] / m["m00"]))
    out = np.zeros(n)
    for k, y in enumerate(np.linspace(top_y, bottom_y, n)):
        row = mask[int(np.clip(round(y), 0, mask.shape[0] - 1))] > 0
        if not row.any():
            continue
        on = np.flatnonzero(row)
        c = cx if row[cx] else on[np.argmin(np.abs(on - cx))]
        left, right = c, c
        while left > 0 and row[left - 1]:
            left -= 1
        while right < len(row) - 1 and row[right + 1]:
            right += 1
        out[k] = right - left + 1
    return out
