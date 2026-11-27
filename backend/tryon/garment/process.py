"""One garment, from its photo to a textured shell that fits any body.

  photo --segment--> mask --classify (CLIP)--> kind, fabric
        --cut_from_photo--> Cut --build_shell--> Shell --make_panel--> UVs + panel landmarks
        --fit_silhouette--> flare / taper of the cloth to match the photo's outline, new panel
        --warp_to_panel + inpaint (LaMa)--> front texture;  fabric_patch--> back tile;  normal maps

Silhouette. The cut gives lengths, not shape: a peplum top and a t-shirt of the same
length would get the same cloth. So we compare the photo's width, row by row from
the armpits (a skirt's waistband) to the hem, with the width of the shell's own
rendered front view at the same relative heights. Both profiles are divided by their
width just below the armpits, which cancels the constant factor between a garment
laid flat (half its girth wide) and one seen worn (girth / pi). The ratio, smoothed
and clamped, scales each horizontal slice of cloth about its centre (Shell.radial):
a peplum flares below the waist, a fitted top narrows, an A-line widens. Widened cloth
also hangs more freely (Shell.drape), so one ratio overshoots: a straight singlet on a
curvy body ballooned at the waist. The reshaped cloth is therefore drawn and measured
again, and the scale corrected, for a few damped steps (analysis by synthesis).

Sizes and layers (garment_positions): a garment can be worn in a standard size
(sizing.py), and on top of other garments, which it then clears like skin.

Underwear (bra, briefs) is built from the same shells with plain knit textures.

The photo analysis (mask, CLIP scores, fabric patch) is kept, so changing the
garment type or the cut only redoes the part after it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .. import sizing
from ..body_model import BodyModel, ShapeParams
from ..export import DM_TO_M, RenderMesh, glb_bytes
from ..measure import measure
from .classify import UPRIGHT_CONFIDENCE, classify, rotate, upright_turns
from .cut import cut_from_photo, sleeve_style
from .inpaint import available as inpaint_available
from .inpaint import inpaint, seamless_tile
from .landmarks import HIDDEN_UNDERARM_DROP, draw_landmarks, width_profile
from .segment import fabric_mask, load_image, segment
from .shell import DEFAULT_CUTS, KINDS, UNDERWEAR, Cut, Shell, build_shell, surface_samples, triangle_normals
from .texture import PANEL, Panel, dominant_colour, fabric_patch, make_panel, normal_map, pull_push, warp_to_panel

FABRIC_DEFAULT = "cotton"
PROFILE_KINDS = ("tshirt", "tanktop", "shirt", "dress", "skirt")   # not kurtas: sleeves hang over the sides
PROFILE_SAMPLES = 24
PROFILE_RANGE = (0.8, 1.8)             # how much the outline may narrow / flare the cloth
# A singlet is knit: laid flat it is straight, worn it clings, stretched over the chest and relaxed at the waist.
# Widened to the flat photo's straight outline on a body that narrows below the chest (a man's especially), it
# fell straight from the chest and flared at the hem, a box.
PROFILE_RANGE_KIND = {"tanktop": (0.8, 1.0)}     # (the Fit menu's loose and oversized still give a roomy one)
HEM_ROWS = 3                           # the last profile rows may widen but not narrow (see fit_silhouette)
PROFILE_STEPS = 3                      # measure-and-correct rounds of the reshaped cloth
PROFILE_DAMPING = 0.7                  # each round applies (photo / cloth) ** this
# A skirt's scale grows at most this much per profile sample (~4 cm) below the waist: about 20 degrees from
# vertical, as a full skirt hangs on its own. A gown photographed on a dress form often has a petticoat dome
# under the waist (0.2 per sample copied it): on a body it looked inflated around the hips and seat.
SKIRT_FLARE_STEP = 0.07


@dataclass
class GarmentPhoto:
    image: np.ndarray            # BGR
    mask: np.ndarray
    method: str                  # segmentation method
    scores: dict | None          # CLIP {"kind": {...}, "fabric": {...}} or None without the model
    colour: tuple[int, int, int]
    tile: np.ndarray             # seamless back-fabric tile (BGR)
    tile_px: int                 # size of one tile repeat (the source patch), photo pixels
    fabric: np.ndarray | None = None   # the mask without background showing through (texture source)
    seconds: dict = field(default_factory=dict)
    occluder: np.ndarray | None = None  # hanger / stand pixels found by segmentation
    turned: int = 0                     # degrees the upload was turned clockwise to stand upright
    upright_confidence: float | None = None   # the orientation vote's confidence (None: not checked)
    outline: str = "auto"               # "auto" (segmentation) or "edited" (drawn by the user)
    orientation: str = "unchecked"      # "upright", "turned", "uncertain" (maybe sideways) or "unchecked"


@dataclass
class Garment:
    photo: GarmentPhoto | None   # None for built-in garments (underwear)
    kind: str
    kind_source: str             # "clip", "user" or "default"
    cut: Cut
    landmarks: dict              # on the photo
    shell: Shell
    panel: Panel
    back_repeat: float           # how often the back tile repeats across the UV square
    textures: dict[str, bytes]
    seconds: dict = field(default_factory=dict)
    profile: list | None = None  # the silhouette ratio photo / shell, armpits (0) -> hem (1)
    colour: tuple[int, int, int] = (128, 128, 128)
    fill: str = "none"           # how texture gaps were filled: "lama", "telea", "pull-push"

    def summary(self) -> dict:
        photo = self.photo
        scores = (photo.scores if photo else None) or {}
        if scores:
            fabric = max(scores["fabric"], key=scores["fabric"].get)
        else:
            fabric = FABRIC_DEFAULT if photo else "knit"
        return {
            "kind": self.kind, "kind_source": self.kind_source, "scores": scores or None,
            "sleeve_style": sleeve_style(self.cut),
            "fabric": fabric, "cut": self.cut.to_dict(),
            "colour": "#%02x%02x%02x" % (photo.colour if photo else self.colour),
            "landmarks": {k: [round(x, 1), round(y, 1)] for k, (x, y) in self.landmarks.items()},
            "photo_size": [photo.image.shape[1], photo.image.shape[0]] if photo else None,
            "turned": photo.turned if photo else 0,
            "upright_confidence": (round(photo.upright_confidence, 3)
                                   if photo and photo.upright_confidence is not None else None),
            "outline": photo.outline if photo else None,
            "orientation": photo.orientation if photo else None,
            "segmentation": photo.method if photo else None, "back_repeat": round(self.back_repeat, 3),
            "profile": self.profile, "fill": self.fill,
            "tile_m": round(self.panel.metres_per_uv / self.back_repeat, 4),
            "vertices": self.shell.n, "triangles": len(self.shell.triangles),
            "seconds": {k: round(v, 3) for k, v in {**(photo.seconds if photo else {}), **self.seconds}.items()},
        }


def analyse_photo(data: bytes) -> GarmentPhoto:
    """Load, turn upright if needed (orientation vote on CLIP features), segment and analyse a photo."""
    t = time.perf_counter()
    image = load_image(data)
    seg = segment(image)
    turned, confidence, check = 0, None, "unchecked"
    up = upright_turns(image, seg.mask)
    if up is not None:
        turns, confidence = up
        if confidence < UPRIGHT_CONFIDENCE:
            check = "uncertain" if turns else "upright"
        elif turns:                       # turn it and segment again (hangers are at the top)
            image = rotate(image, turns)
            seg = segment(image)
            turned, check = 90 * turns, "turned"
        else:
            check = "upright"
    photo = analyse_image(image, seg.mask, seg.method, seg.occluder)
    photo.turned, photo.upright_confidence, photo.orientation = turned, confidence, check
    photo.seconds = {"segment": photo.seconds.pop("start") - t, **photo.seconds}
    return photo


def analyse_image(image: np.ndarray, mask: np.ndarray, method: str, occluder: np.ndarray | None = None,
                  outline: str = "auto") -> GarmentPhoto:
    """Everything after segmentation: CLIP scores, colour, back-fabric tile and texture source."""
    t = time.perf_counter()
    scores = classify(image, mask)
    t_clip = time.perf_counter()
    if inpaint_available():               # a large patch, made tileable generatively
        patch, p = fabric_patch(image, mask, size_frac=0.3, mirror=False)
        tile = seamless_tile(patch)
    else:                                 # a small mirrored patch
        tile, p = fabric_patch(image, mask)
    t_tile = time.perf_counter()
    return GarmentPhoto(image, mask, method, scores, dominant_colour(image, mask), tile, p,
                        fabric_mask(image, mask, occluder=occluder),
                        {"start": t, "classify": t_clip - t, "tile": t_tile - t_clip}, occluder, outline=outline)


def turn_photo(photo: GarmentPhoto, turns: int) -> GarmentPhoto:
    """The photo turned by more clockwise quarter turns (the user's correction), segmented again."""
    t = time.perf_counter()
    image = rotate(photo.image, turns)
    seg = segment(image)
    out = analyse_image(image, seg.mask, seg.method, seg.occluder)
    out.turned, out.orientation = (photo.turned + 90 * turns) % 360, "by hand"
    out.seconds = {"segment": out.seconds.pop("start") - t, **out.seconds}
    return out


def edit_outline(photo: GarmentPhoto, mask: np.ndarray) -> GarmentPhoto:
    """The photo with the user's outline (uint8, same size as the photo) instead of the segmentation's."""
    if mask.shape != photo.mask.shape:
        raise ValueError(f"the outline must be {photo.mask.shape[1]} x {photo.mask.shape[0]} pixels")
    mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    if (mask > 0).sum() < 0.01 * mask.size:
        raise ValueError("the outline is (almost) empty")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    mask = np.where(labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), 255, 0).astype(np.uint8)
    out = analyse_image(photo.image, mask, photo.method, None, outline="edited")
    out.turned, out.upright_confidence, out.orientation = photo.turned, photo.upright_confidence, photo.orientation
    out.seconds.pop("start")
    return out


def choose_kind(photo: GarmentPhoto, kind: str | None) -> tuple[str, str]:
    if kind:
        if kind not in KINDS:
            raise ValueError(f"unknown garment kind {kind!r}; expected one of {KINDS}")
        return kind, "user"
    if photo.scores:
        k = photo.scores["kind"]
        return max(k, key=k.get), "clip"
    return "tshirt", "default"


def make_garment(model: BodyModel, photo: GarmentPhoto, kind: str | None = None, neckline: str | None = None,
                 overrides: dict | None = None) -> Garment:
    """Cut, shell and textures for the photo. `overrides` sets Cut fields directly (e.g. from sliders)."""
    t0 = time.perf_counter()
    kind, source = choose_kind(photo, kind)
    cut, landmarks = cut_from_photo(model, kind, photo.mask, neckline)
    if overrides:
        cut = replace(cut, **{k: v for k, v in overrides.items() if k in Cut.__dataclass_fields__ and k != "kind"})
    t1 = time.perf_counter()
    shell = build_shell(model, cut)
    panel = make_panel(model, shell)
    # Sleeves the outline does not show (lying along the sides, folded over the front): only the torso is
    # mapped from the photo, and the cloth's sleeves get the photo's fabric (see _torso_only).
    unseen = _sleeves_unseen(cut, landmarks)
    mask, colour, points = _torso_only(photo, landmarks) if unseen else (photo.mask, photo.fabric, landmarks)
    profile = None
    if kind in PROFILE_KINDS:
        profile, panel = fit_silhouette(model, shell, panel, mask, points)
    t2 = time.perf_counter()
    if unseen:
        sleeves = _sleeve_pixels(shell, panel)
        torso_panel = replace(panel, mask=np.where(sleeves > 0, 0, panel.mask).astype(np.uint8))
        front, valid, scale = warp_to_panel(photo.image, mask, points, torso_panel, colour_mask=colour)
        front, valid = _fabric_on(front, valid, (sleeves > 0) & (panel.mask > 0), photo.tile, scale)
    else:
        front, valid, scale = warp_to_panel(photo.image, mask, points, panel, colour_mask=colour)
    t_fill = time.perf_counter()
    front, fill = fill_panel(front, valid, panel.mask)
    t_fill = time.perf_counter() - t_fill
    back = cv2.resize(photo.tile, (512, 512), interpolation=cv2.INTER_AREA)
    back_repeat = PANEL / max(photo.tile.shape[0] * scale, 1.0)
    textures = {
        "front.jpg": _jpg(front),
        "front_n.png": _png(normal_map(front)),
        "back.jpg": _jpg(back),
        "back_n.png": _png(normal_map(back, highpass_sigma=3.0)),
        # the garment's whole outline (with sleeves the outline does not show, only its torso is mapped,
        # but drawn as that band it looked like a failed outline cutting through the sleeves)
        "photo.jpg": _jpg(_fit(draw_landmarks(photo.image, photo.mask, points), 640)),
        "uv.jpg": _jpg(_uv_layout(front, shell, panel)),
        **_outline_files(photo),
    }
    t3 = time.perf_counter()
    return Garment(photo, kind, source, cut, landmarks, shell, panel, back_repeat, textures,
                   {"cut": t1 - t0, "shell": t2 - t1, "texture": t3 - t2 - t_fill, "fill": t_fill}, profile,
                   fill=fill)


def _sleeves_unseen(cut: Cut, landmarks: dict) -> bool:
    """cut_from_photo drops the cuff points of sleeves the outline does not show."""
    return (cut.sleeve > 0 and "sleeve_l" not in landmarks
            and all(n in landmarks for n in ("neck_l", "neck_r", "hem_l", "hem_r")))


def _torso_only(photo: GarmentPhoto, landmarks: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """(outline mask, colour mask, landmarks) of the photo's torso alone, for sleeves the outline does not
    show. A shirt laid flat with its sleeves down its sides has an outline that is torso and sleeves
    together, and its "armpits" are the outer edges of the sleeves: mapped whole onto the cloth's front,
    the yoke and placket came out skewed and the sleeves covered its sides. The torso is the band between
    the hem corners (a shirt falls about straight), with its underarms a sewn top's depth below the neck."""
    x0, x1 = int(round(landmarks["hem_l"][0])), int(round(landmarks["hem_r"][0]))
    band = np.zeros_like(photo.mask)
    band[:, x0:x1 + 1] = 255
    neck_y = (landmarks["neck_l"][1] + landmarks["neck_r"][1]) / 2
    pit_y = float(neck_y + HIDDEN_UNDERARM_DROP * (x1 - x0))
    points = {n: p for n, p in landmarks.items() if not n.startswith("underarm")}
    points["armpit_l"], points["armpit_r"] = (float(x0), pit_y), (float(x1), pit_y)
    colour = photo.mask if photo.fabric is None else photo.fabric
    return cv2.bitwise_and(photo.mask, band), cv2.bitwise_and(colour, band), points


def _sleeve_pixels(shell: Shell, panel: Panel) -> np.ndarray:
    """The cloth's sleeves in UV space (triangles more sleeve than body)."""
    out = np.zeros((PANEL, PANEL), np.uint8)
    pix = np.round(panel.uv * PANEL).astype(np.int32)
    for tri in shell.triangles[shell.sleeve_w[shell.triangles].mean(axis=1) > 0.5]:
        cv2.fillConvexPoly(out, pix[tri], 255)
    return out


def _fabric_on(front: np.ndarray, valid: np.ndarray, where: np.ndarray, tile: np.ndarray,
               scale: float) -> tuple[np.ndarray, np.ndarray]:
    """The photo's seamless fabric tile, repeated at the photo's scale, on `where`: the same weave as the
    body (a generative fill there came out smooth, a different-looking cloth beside it)."""
    size = max(int(round(tile.shape[0] * scale)), 8)                 # one repeat, UV pixels
    reps = PANEL // size + 1
    tiled = np.tile(cv2.resize(tile, (size, size), interpolation=cv2.INTER_AREA), (reps, reps, 1))[:PANEL, :PANEL]
    front = front.copy()
    front[where] = tiled[where]
    return front, np.where(where, 255, valid).astype(np.uint8)


def fill_panel(front: np.ndarray, valid: np.ndarray, silhouette: np.ndarray) -> tuple[np.ndarray, str]:
    """The warped photo with its gaps filled: generatively (LaMa) inside the garment's silhouette,
    smoothly (pull-push) outside it, where only texture filtering at the outline ever samples."""
    smooth = pull_push(front, valid)
    holes = (silhouette > 0) & (valid == 0)
    holes = cv2.morphologyEx(holes.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if holes.sum() < 50:                      # nothing worth a network run
        return smooth, "pull-push"
    filled, method = inpaint(smooth, holes)
    return pull_push(filled, ((valid > 0) | (holes > 0)).astype(np.uint8)), method


def _profile_span(kind: str, pts: dict) -> tuple[float, float]:
    """Heights (pixels) where the silhouette is compared: armpits (a skirt's waistband) -> hem."""
    top = ("top_l", "top_r") if kind == "skirt" else ("armpit_l", "armpit_r")
    return (pts[top[0]][1] + pts[top[1]][1]) / 2, (pts["hem_l"][1] + pts["hem_r"][1]) / 2


def _width_ratios(mask: np.ndarray, pts: dict, kind: str) -> np.ndarray | None:
    """Widths at PROFILE_SAMPLES heights from the armpits to the hem, over the width just below the
    armpits (None if the outline is too small or has no width there)."""
    try:
        a, b = _profile_span(kind, pts)
    except KeyError:
        return None
    if b - a < 10:
        return None
    # the outline's width: holes inside it (a folded sleeve erased in the outline editor) do not narrow it
    flood = np.pad(255 - mask, 1, constant_values=255)
    cv2.floodFill(flood, None, (0, 0), 0)
    w = width_profile(mask | flood[1:-1, 1:-1], a, b, PROFILE_SAMPLES)
    if "underarm_l" in pts:               # hidden / dropped underarms: down to where the sleeves leave the
        seen = np.linspace(a, b, PROFILE_SAMPLES) >= max(pts["underarm_l"][1], pts["underarm_r"][1])
        if seen.any():                    # body, rows hold sleeve too: take the body as straight there
            w = np.where(seen, w, w[np.argmax(seen)])
    ref = w[1:5]                          # just below the armpits / waistband
    return None if ref.min() <= 0 else w / ref.mean()


def fit_silhouette(model: BodyModel, shell: Shell, panel: Panel, photo_mask: np.ndarray, photo_pts: dict):
    """Scale the cloth's slices (shell.radial) until its front view has the photo's width profile.
    Returns (the scale per height, or None if the photo gave none; the panel of the reshaped cloth)."""
    kind = shell.cut.kind
    wp = _width_ratios(photo_mask, photo_pts, kind)
    wq = _width_ratios(panel.mask, panel.landmarks, kind)
    if wp is None or wq is None:
        return None, panel
    q0, q1 = _profile_span(kind, panel.landmarks)
    t = np.clip((panel.uv[:, 1] * PANEL - q0) / (q1 - q0), 0, 1)     # heights on the cloth as cut
    ts = np.linspace(0, 1, PROFILE_SAMPLES)
    skirts = [idx for idx, mode in shell.groups if mode == "skirt" and len(idx)]
    if skirts:
        seam_t = min(t[idx].min() for idx in skirts)                    # where a (dress's) skirt starts
        seam = int(np.searchsorted(ts, seam_t))
        # the photo's waist: its narrowest row above the skirt (a skirt's waistband: the first row)
        waist = int(np.argmin(wp[1:seam + 1])) + 1 if seam >= 1 else 0
        # a skirt does not narrow going down (the hem's rounded corners would say so): a target that
        # did would make a balloon
        wp = np.concatenate([wp[:waist], np.maximum.accumulate(wp[waist:])])
    ratio = np.ones(PROFILE_SAMPLES)
    for step in range(PROFILE_STEPS):
        corr = np.where((wp > 0) & (wq > 0), wp / np.maximum(wq, 1e-6), 1.0)
        # The armpit / waistband row (sleeves, corners) is noisy. So are the hem rows when they narrow: rounded
        # corners, a shirt's curved tails, cuffs of sleeves folded down over the hem; our hem is level, and
        # narrowing it pulled it in like a band. A widening hem (a flared top) is kept.
        corr[0] = corr[1]
        corr[-HEM_ROWS:] = np.maximum(corr[-HEM_ROWS:], corr[-HEM_ROWS - 1])
        corr = np.convolve(np.pad(corr, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        if step == 0 and np.abs(corr - 1).max() < 0.05:
            break                         # the shapes already agree
        ratio = np.clip(ratio * corr ** PROFILE_DAMPING, *PROFILE_RANGE_KIND.get(kind, PROFILE_RANGE))
        bodice, skirt = ratio, ratio
        if skirts:
            # A dress flares from the photo's waist down. Our skirt piece starts lower, at the hips, so
            # the bodice between the waist and the skirt flares with it (both widen round, and the
            # bodice does not hang from the bust there: Shell._drape's round_flare). Flared from the
            # skirt's top instead, a gown's dome sat at the hips: a bulge there from the side. The
            # flare grows gradually going down: matching the photo's width at once made a shelf.
            flare = ratio.copy()
            flare[waist] = min(flare[waist], 1.0 + SKIRT_FLARE_STEP)
            for k in range(waist + 1, PROFILE_SAMPLES):
                flare[k] = min(flare[k], flare[k - 1] + SKIRT_FLARE_STEP)
            bodice = np.where(np.arange(PROFILE_SAMPLES) > waist, flare, ratio)
            skirt = flare
        radial = np.ones(shell.n)
        for idx, mode in shell.groups:    # sleeves keep their shape
            radial[idx] = np.interp(t[idx], ts, skirt if mode == "skirt" else bodice)
        shell.radial = radial
        panel = make_panel(model, shell)  # draw the reshaped cloth again and measure it
        wq = _width_ratios(panel.mask, panel.landmarks, kind)
        if wq is None:
            break
    return [round(float(r), 3) for r in ratio], panel


def plain_garment(model: BodyModel, kind: str, colour: tuple[int, int, int]) -> Garment:
    """A built-in garment without a photo (underwear): a plain coloured fine-rib knit (colour is RGB)."""
    if kind not in UNDERWEAR:
        raise ValueError(f"unknown built-in garment {kind!r}")
    t0 = time.perf_counter()
    cut = DEFAULT_CUTS[kind]
    shell = build_shell(model, cut)
    panel = make_panel(model, shell, detect=False)
    bgr = np.array(colour[::-1], np.float32)
    front = np.empty((64, 64, 3), np.uint8)
    front[:] = bgr.astype(np.uint8)
    ribs = 0.92 + 0.08 * np.sin(np.arange(64) / 64 * 2 * np.pi * 8)    # 8 vertical ribs per tile
    tile = np.clip(bgr[None, None] * ribs[None, :, None], 0, 255).repeat(64, axis=0).astype(np.uint8)
    flat = np.full((4, 4, 3), (255, 128, 128), np.uint8)               # BGR of the normal (0, 0, 1)
    tile_m = 0.012                                                      # 1.2 cm per tile
    textures = {"front.jpg": _jpg(front), "front_n.png": _png(flat), "back.jpg": _jpg(tile),
                "back_n.png": _png(normal_map(tile, strength=6.0, highpass_sigma=8.0))}
    return Garment(None, kind, "builtin", cut, {}, shell, panel, panel.metres_per_uv / tile_m, textures,
                   {"shell": time.perf_counter() - t0}, colour=colour)


def garment_glb(model: BodyModel, garment: Garment) -> bytes:
    """The shell as a morphable glTF mesh: UVs, the `_FRONT` blend weight, the rest pose (`_REST`,
    `_RESTNORMAL`) for triplanar fabric mapping, and one morph target per body target (A Delta_k),
    so the viewer moves it with the body's sliders on the GPU."""
    shell, A = garment.shell, garment.shell.A
    base = (A @ model.base) * DM_TO_M
    d_pos = [(A @ model.deltas[k].reshape(-1, 3) * DM_TO_M).astype(np.float32) for k in range(len(model.target_names))]
    mesh = RenderMesh(name="garment", positions=base.astype(np.float32), normals=np.zeros_like(base, np.float32),
                      uvs=garment.panel.uv.astype(np.float32), indices=shell.triangles.ravel().astype(np.uint32),
                      color=(1.0, 1.0, 1.0, 1.0), roughness=0.9, target_names=list(model.target_names),
                      morph_positions=d_pos,
                      extra_attributes={"_FRONT": garment.panel.front.astype(np.float32),
                                        "_REST": garment.panel.rest.astype(np.float32),
                                        "_RESTNORMAL": garment.panel.rest_normals.astype(np.float32)})
    return glb_bytes([mesh], extras={"garment": garment.summary()})


def body_fit(model: BodyModel, V: np.ndarray, sex: str, kind: str, size: str | None) -> tuple[dict, tuple | None]:
    """(size report, girth scale for Shell.place) of a garment of `size` ("auto" or None = recommended)."""
    body = measure(model, V, ("bust", "waist", "hips"))
    recommended = sizing.recommend(sex, kind, body)
    if recommended is None:
        return {"size": "free size", "recommended": None, "fit": {}}, None
    size = recommended if size in (None, "auto") else size
    if size not in sizing.SIZES:
        raise ValueError(f"unknown size {size!r}; expected one of {sizing.SIZES}")
    heights = {m: V[model.landmarks[m], 1] for m in ("bust", "waist", "hips")}
    report = {"size": size, "recommended": recommended, "fit": sizing.fit_report(sex, kind, size, body)}
    return report, sizing.girth_scale(sex, size, body, heights)


def covering_cloth(model: BodyModel, V: np.ndarray, sex: str, top: Garment,
                   size: str | None) -> tuple[np.ndarray, np.ndarray]:
    """(positions, normals) of a top's body cloth (sleeves excluded) draped alone, decimetres: what a
    bottom worn under it must fit inside."""
    _, girth = body_fit(model, V, sex, top.kind, size)
    G = top.shell.place(model, V, girth=girth)
    keep = np.zeros(top.shell.n, bool)
    keep[top.shell.groups[0][0]] = True
    return surface_samples(G, triangle_normals(G, top.shell.triangles), top.shell.triangles, keep)


def garment_positions(model: BodyModel, garment: Garment, params: ShapeParams, size: str | None = None,
                      under: list[tuple[Garment, str | None]] = (),
                      over: list[tuple[Garment, str | None]] = ()) -> tuple[np.ndarray, dict]:
    """The shell draped on this body in the given size, over the garments in `under` and under the ones
    in `over` (each with its own size): (G, 3) float32 in metres, base-mesh coordinates like model.glb,
    and the size report.

    Where a top covers a bottom, the bottom is gathered in to fit inside the top as the top hangs
    on its own (Shell.place's `inside`): both the bottom itself (drawn with `over`) and the copy the
    top must clear (drawn with `under`) use the same top-alone drape, so the two agree and the top
    keeps its shape. One top over a bottom is supported (the first in `over`)."""
    V = model.vertices(params)
    sex = "male" if params.sex >= 0.5 else "female"
    inside = covering_cloth(model, V, sex, *over[0]) if over else None
    layers = []
    own = covering_cloth(model, V, sex, garment, size) if under else None
    for g, g_size in under:
        _, g_girth = body_fit(model, V, sex, g.kind, g_size)
        P = g.shell.place(model, V, girth=g_girth, inside=own)
        N = triangle_normals(P, g.shell.triangles)
        # Layers need sideways clearance: skip open edges (their normals point anywhere) and surfaces
        # facing up or down (a crotch, a waistband's top), which would drag the cloth vertically.
        keep = ~g.shell.boundary & (np.abs(N[:, 1]) < 0.7)
        layers.append((P[keep], N[keep]))
    report, girth = body_fit(model, V, sex, garment.kind, size)
    G = garment.shell.place(model, V, girth=girth, under=layers, inside=inside)
    return (G * DM_TO_M).astype(np.float32), report


# ---------------------------------------------------------------- images
def _outline_files(photo: GarmentPhoto) -> dict[str, bytes]:
    """The upright photo and its garment mask, full size, for the viewer's outline editor."""
    return {"source.jpg": _jpg(photo.image, 92), "mask.png": _png(photo.mask)}


def _jpg(img: np.ndarray, quality: int = 90) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def _png(img: np.ndarray) -> bytes:
    return cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()


def _fit(img: np.ndarray, side: int) -> np.ndarray:
    s = side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def _uv_layout(front: np.ndarray, shell: Shell, panel: Panel) -> np.ndarray:
    """The front texture with the shell's UV triangles and the panel landmarks drawn on (for the viewer)."""
    out = (front.astype(np.float32) * 0.85).astype(np.uint8)
    pix = np.round(panel.uv * PANEL).astype(np.int32)
    edges = np.unique(np.sort(np.concatenate([shell.triangles[:, [0, 1]], shell.triangles[:, [1, 2]],
                                              shell.triangles[:, [2, 0]]]), axis=1), axis=0)
    for a, b in edges:
        cv2.line(out, tuple(pix[a]), tuple(pix[b]), (230, 230, 230), 1, cv2.LINE_AA)
    for x, y in panel.landmarks.values():
        cv2.circle(out, (int(x), int(y)), 9, (40, 40, 220), -1, cv2.LINE_AA)
    return _fit(out, 768)
