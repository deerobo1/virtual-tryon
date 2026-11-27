"""Texture placement: from the garment photo to the shell's textures (CV + CG).

UV layout. The shell gets a planar front projection on the canonical body: u from
x, v from y (glTF convention, v down), one scale for both so the print keeps its
aspect. A planar projection stretches wherever the surface turns away from the
viewer, so the photo is only used on the front: a per-vertex `front` weight,
smoothstep of the canonical normal's z, blends it into the plain fabric tile,
which the shader maps triplanarly (three axis-aligned projections of the rest
pose, blended by the rest normal), so the sides and the back never stretch.

Photo -> panel. Rasterising the canonical shell's front view gives a silhouette
in UV space; the landmark detector runs on it exactly as on the photo, so
landmark pairs correspond by construction. A thin-plate spline through the pairs
(bending-energy minimising, lightly regularised; an affine map as fallback)
maps every UV pixel to a photo pixel, and cv2.remap pulls the colours.
Panel pixels that land outside the photographed garment (or on background showing
through inside its outline) are gaps. Inside the garment's silhouette they are filled
generatively (LaMa, inpaint.py); outside it, where only texture filtering at the edge
samples, by pull-push (Gortler et al. 1996): average down a pyramid using only valid
pixels, then fill the holes from the coarser levels on the way back up.

Back. A plain, typical square of fabric (low Sobel edge energy, close to the median
colour, found with box filters over the eroded mask). With LaMa it is a large square
(pattern repeats included) made tileable generatively: shifted by half its size, so its
opposite edges meet in a cross through the middle, and the cross is inpainted. Without
LaMa a small square is mirror-tiled, seamless by construction but with visible mirror
symmetry on checks and prints.

Normal maps (fabric relief): luminance, high-passed to drop the large-scale shading
and print, Sobel gradients g, normal = normalize(-k g_x, -k g_y, 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..body_model import BodyModel
from .landmarks import detect_landmarks, outer_contour
from .shell import Shell, triangle_normals

PANEL = 1024
DM_TO_M = 0.1


@dataclass
class Panel:
    uv: np.ndarray          # (G, 2) in [0, 1], v down
    front: np.ndarray       # (G,) 1 = front texture, 0 = back texture
    mask: np.ndarray        # (PANEL, PANEL) uint8 front-view silhouette in UV space
    landmarks: dict         # detected on the silhouette, pixel coordinates
    metres_per_uv: float    # size of the UV square on the canonical body
    rest: np.ndarray        # (G, 3) canonical shell positions, metres (triplanar fabric mapping)
    rest_normals: np.ndarray  # (G, 3) canonical shell normals


def make_panel(model: BodyModel, shell: Shell, canonical: np.ndarray | None = None, detect: bool = True) -> Panel:
    G = shell.canonical(model) if canonical is None else canonical
    lo, hi = G[:, :2].min(axis=0), G[:, :2].max(axis=0)
    centre, size = (lo + hi) / 2, (hi - lo).max() * 1.08
    uv = np.column_stack([(G[:, 0] - centre[0]) / size + 0.5, (centre[1] - G[:, 1]) / size + 0.5])
    pix = np.round(uv * PANEL).astype(np.int32)
    mask = np.zeros((PANEL, PANEL), np.uint8)
    for tri in shell.triangles:
        cv2.fillConvexPoly(mask, pix[tri], 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    normals = triangle_normals(G, shell.triangles)
    front = np.clip((normals[:, 2] - 0.15) / 0.35, 0, 1)
    front = front * front * (3 - 2 * front)                        # smoothstep(0.15, 0.5, n_z)
    landmarks = (detect_landmarks(mask, shell.cut.kind, sleeves=shell.cut.sleeve > 0,
                                  strapless=shell.cut.neckline == "strapless") if detect else {})
    return Panel(uv, front, mask, landmarks, size * DM_TO_M, G * DM_TO_M, normals)


# ---------------------------------------------------------------- warping
class ThinPlateSpline:
    """f(p) = a0 + a1 x + a2 y + sum_i w_i U(|p - c_i|), U(r) = r^2 log r, fitted through the control
    points c_i -> targets; `smoothing` trades exact interpolation for less bending."""

    def __init__(self, controls: np.ndarray, targets: np.ndarray, smoothing: float = 1e-3):
        self.c = controls
        n = len(controls)
        K = self._U(np.linalg.norm(controls[:, None] - controls[None], axis=2)) + smoothing * np.eye(n)
        P = np.column_stack([np.ones(n), controls])
        L = np.block([[K, P], [P.T, np.zeros((3, 3))]])
        sol = np.linalg.solve(L, np.vstack([targets, np.zeros((3, 2))]))
        self.w, self.a = sol[:n], sol[n:]

    @staticmethod
    def _U(r: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(r > 0, r * r * np.log(r), 0.0)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        U = self._U(np.linalg.norm(p[:, None] - self.c[None], axis=2))
        return self.a[0] + p @ self.a[1:] + U @ self.w


def fit_affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares 2x3 affine map src -> dst."""
    X = np.column_stack([src, np.ones(len(src))])
    return np.linalg.lstsq(X, dst, rcond=None)[0].T


def outline_points(mask: np.ndarray, landmarks: dict, names: list[str], per_segment: int) -> tuple[dict, list[str]]:
    """Points at equal arc-length fractions along the outline between consecutive landmarks, and the
    landmarks' order along the outline.

    Named "a>b:i" after the landmarks they lie between, so the same name on two outlines (whose
    landmarks come in the same order) is a correspondence."""
    c = outer_contour(mask).astype(float)
    seg = np.linalg.norm(np.diff(c, axis=0, append=c[:1]), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])                       # arc length at each contour point
    total = arc[-1]
    where = {n: int(np.argmin(np.linalg.norm(c - landmarks[n], axis=1))) for n in names}
    order = sorted(names, key=lambda n: where[n])
    out = {}
    for a, b in zip(order, order[1:] + order[:1]):
        s0, s1 = arc[where[a]], arc[where[b]]
        if s1 <= s0:
            s1 += total
        for i in range(1, per_segment + 1):
            s = (s0 + (s1 - s0) * i / (per_segment + 1)) % total
            k = int(np.searchsorted(arc, s, side="right") - 1) % len(c)
            out[f"{a}>{b}:{i}"] = tuple(c[k])
    return out, order


def warp_to_panel(photo: np.ndarray, photo_mask: np.ndarray, photo_pts: dict, panel: Panel,
                  method: str = "tps", per_segment: int = 4,
                  colour_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """The photo pulled into UV space: (texture, valid mask, UV pixels per photo pixel).

    Correspondences are the shared landmarks plus points spaced along the outline between
    them, so the whole silhouette of the photo lands on the silhouette of the shell.
    `colour_mask` (default: the outline's mask) marks the pixels whose colours may be used."""
    names = sorted(set(photo_pts) & set(panel.landmarks))
    if len(names) < 3:
        raise ValueError("not enough landmarks in common between the photo and the garment shell")
    pairs = {n: (panel.landmarks[n], photo_pts[n]) for n in names}
    on_panel, order_panel = outline_points(panel.mask, panel.landmarks, names, per_segment)
    on_photo, order_photo = outline_points(photo_mask, photo_pts, names, per_segment)
    if _same_cycle(order_panel, order_photo):
        pairs.update({k: (on_panel[k], on_photo[k]) for k in on_panel if k in on_photo})
    uv_pts = np.array([p for p, _ in pairs.values()]) / PANEL            # 0..1
    ph_pts = np.array([q for _, q in pairs.values()], float)
    M = fit_affine(uv_pts, ph_pts)
    scale = 1.0 / (np.sqrt(abs(np.linalg.det(M[:, :2]))) / PANEL)       # UV px per photo px
    coarse = 256
    g = (np.indices((coarse, coarse))[::-1].reshape(2, -1).T + 0.5) / coarse
    if method == "tps" and len(uv_pts) >= 5:
        mapped = ThinPlateSpline(uv_pts, ph_pts, smoothing=1e-3)(g)
    else:
        mapped = g @ M[:, :2].T + M[:, 2]
    maps = [cv2.resize(mapped[:, k].reshape(coarse, coarse).astype(np.float32), (PANEL, PANEL),
                       interpolation=cv2.INTER_LINEAR) for k in range(2)]
    tex = cv2.remap(photo, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.remap(photo_mask if colour_mask is None else colour_mask, maps[0], maps[1], cv2.INTER_NEAREST,
                      borderValue=0)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8))                 # drop the background fringe
    return tex, valid, scale


def _same_cycle(a: list[str], b: list[str]) -> bool:
    """Do two orderings describe the same cyclic order (outlines may start anywhere, run either way)?"""
    if sorted(a) != sorted(b):
        return False
    k = b.index(a[0])
    rotated = b[k:] + b[:k]
    return rotated == a or [rotated[0]] + rotated[1:][::-1] == a


def pull_push(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill the pixels where `valid` is 0 with a smooth extension of the valid ones."""
    w = (valid > 0).astype(np.float32)
    levels = [(img.astype(np.float32) * w[..., None], w)]
    while min(levels[-1][1].shape) > 1:
        c, cw = levels[-1]
        h, wd = max(1, cw.shape[0] // 2), max(1, cw.shape[1] // 2)
        levels.append((cv2.resize(c, (wd, h), interpolation=cv2.INTER_AREA),
                       cv2.resize(cw, (wd, h), interpolation=cv2.INTER_AREA)))
    filled = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)[..., None]
    for c, cw in reversed(levels[:-1]):
        up = cv2.resize(filled, (cw.shape[1], cw.shape[0]), interpolation=cv2.INTER_LINEAR)
        mine = c / np.maximum(cw, 1e-6)[..., None]
        a = np.clip(cw, 0, 1)[..., None]
        filled = a * mine + (1 - a) * up
    return np.clip(np.rint(filled), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- fabric
PURITY_WEIGHT = 10.0   # how strongly the other fabric (a yoke, a placket, a print's second colour) is avoided
WEAVE_BLUR = 0.004     # edges are measured after a blur of this x the garment's size: seams, folds, print
SEAMS = 90             # percentile of the garment's (blurred) edge energy above which a pixel is a seam or fold
SEAM_FREE = 0.02       # a window with less than this share of such pixels is plain ...
SEAM_PRINT = 0.12      # ... and one with more is a print or lace all over (a smaller window would find a trim)


def fabric_patch(photo: np.ndarray, mask: np.ndarray, size_frac: float = 0.16,
                 mirror: bool = True) -> tuple[np.ndarray, int]:
    """Seamless tile from a plain, typical square of fabric: (tile = 2p x 2p mirrored patch, p);
    with mirror=False the p x p patch itself (inpaint.seamless_tile makes it tile).

    A window scores low when it has little edge energy (no print, seams, folds or cuffs: measured after a
    slight blur, so a weave's own fine texture does not hide them), its mean colour is close to the
    garment's main fabric (the larger of its two colour groups; not a shadow or a highlight), and it holds
    little of the other group. With the median colour and raw edges, a chambray shirt with a denim yoke
    and placket got a tile of placket, snap and folded cuff, which its back and sleeves repeated. When the
    best window still crosses a few seams or folds (between SEAM_FREE and SEAM_PRINT) and a smaller one does
    not, the smaller is used. A print or lace, with edges everywhere, keeps the first size: smaller, a lace
    gown's window slid onto its smooth sash."""
    x, y, w, h = cv2.boundingRect(mask)
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), max(1.0, WEAVE_BLUR * min(w, h)))
    energy = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    seams = (energy > np.percentile(energy[mask > 0], SEAMS)).astype(np.float32)
    lab = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB).astype(np.float32)
    main_colour, main = _main_fabric(lab, mask)
    choices = []                                  # (size, flat index, share of seams in the window)
    for frac in (size_frac, 0.65 * size_frac, 0.4 * size_frac):
        p = max(16, int(frac * min(w, h)))
        inside = cv2.erode(mask, np.ones((p + 2, p + 2), np.uint8)) > 0
        if not inside.any():
            break
        mean_energy = cv2.boxFilter(energy, -1, (p, p))
        off_colour = np.linalg.norm(cv2.boxFilter(lab, -1, (p, p)) - main_colour, axis=2)
        purity = cv2.boxFilter(main, -1, (p, p))
        score = (mean_energy / (np.median(mean_energy[inside]) + 1e-6) + off_colour / 10.0
                 + PURITY_WEIGHT * (1.0 - purity))
        i = int(np.argmin(np.where(inside, score, np.inf)))
        choices.append((p, i, float(cv2.boxFilter(seams, -1, (p, p)).flat[i])))
        if choices[-1][2] < SEAM_FREE or choices[0][2] >= SEAM_PRINT:
            break
    if choices:
        p, i, _ = next((c for c in choices if c[2] < SEAM_FREE), choices[0])
        cy, cx = np.unravel_index(i, gray.shape)
    else:                                         # too small for any window: the plainest 16 px
        p = 16
        inside = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
        cy, cx = np.unravel_index(np.argmin(np.where(inside, cv2.boxFilter(energy, -1, (p, p)), np.inf)), gray.shape)
    y0, x0 = max(0, cy - p // 2), max(0, cx - p // 2)
    patch = photo[y0:y0 + p, x0:x0 + p]
    if not mirror:
        return patch.copy(), p
    tile = np.vstack([np.hstack([patch, patch[:, ::-1]]), np.hstack([patch[::-1], patch[::-1, ::-1]])])
    return tile, p


def _main_fabric(lab: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Lab colour of the garment's main fabric, float mask of the pixels nearer it than the other colour):
    the larger of two k-means colour groups of the garment's pixels."""
    px = lab[mask > 0]
    if len(px) > 20000:
        px = px[np.random.default_rng(0).choice(len(px), 20000, replace=False)]
    cv2.setRNGSeed(0)
    _, labels, centres = cv2.kmeans(px.astype(np.float32), 2, None,
                                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3,
                                    cv2.KMEANS_PP_CENTERS)
    k = int(np.argmax(np.bincount(labels.ravel(), minlength=2)))
    nearer = np.linalg.norm(lab - centres[k], axis=2) <= np.linalg.norm(lab - centres[1 - k], axis=2)
    return centres[k], (nearer & (mask > 0)).astype(np.float32)


def normal_map(bgr: np.ndarray, strength: float = 3.0, highpass_sigma: float = 4.0) -> np.ndarray:
    """Tangent-space normal map (BGR uint8, as cv2 writes it) treating fine luminance detail as height."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    height = gray - cv2.GaussianBlur(gray, (0, 0), highpass_sigma)
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3)
    n = np.dstack([-strength * gx, -strength * gy, np.ones_like(gx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    rgb = ((n + 1) * 127.5).astype(np.uint8)
    return rgb[..., ::-1]


def dominant_colour(photo: np.ndarray, mask: np.ndarray, k: int = 3) -> tuple[int, int, int]:
    """Centre of the largest k-means cluster of the garment's pixels (RGB)."""
    px = photo[mask > 0].reshape(-1, 3).astype(np.float32)
    if len(px) > 20000:
        px = px[np.random.default_rng(0).choice(len(px), 20000, replace=False)]
    _, labels, centres = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
                                    3, cv2.KMEANS_PP_CENTERS)
    b, g, r = centres[np.bincount(labels.ravel(), minlength=k).argmax()]
    return int(r), int(g), int(b)
