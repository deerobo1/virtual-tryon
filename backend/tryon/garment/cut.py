"""The garment's cut from its photo, by analysis by synthesis.

Sleeve length, garment length and flare are read off the photo's landmarks as
dimensionless ratios. To turn a ratio into a Cut parameter we render front views
of our own shells for a few values of that parameter, measure the same ratio on
them with the same landmark detector, and invert that curve by interpolation.

Ratios compare lengths with lengths (e.g. sleeve length over armpit-to-neck
height): a garment laid flat is wider than the same garment worn and seen from
the front (half its girth instead of girth / pi), but its vertical lengths agree,
so these ratios mean the same thing on a flat-lay photo, a mannequin photo and
our renders. Skirts have only one vertical length, so their length is measured
against the waistband width and comes out short for flat-lay photos.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from ..body_model import BodyModel
from .landmarks import armholes, detect_landmarks, sleeve_fullness, sleeve_widths
from .shell import DEFAULT_CUTS, Cut, body_heights, build_shell
from .texture import make_panel


def _dist(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _mid_y(p: dict, a: str, b: str) -> float:
    return (p[a][1] + p[b][1]) / 2


RATIOS = {
    # sleeve: armpit -> cuff, over the armpit -> neck height
    "sleeve": lambda p: ((_dist(p["armpit_l"], p["sleeve_l"]) + _dist(p["armpit_r"], p["sleeve_r"])) / 2)
    / max(_mid_y(p, "armpit_l", "armpit_r") - _mid_y(p, "neck_l", "neck_r"), 1),
    # top length: armpit -> hem over neck -> armpit
    "top_hem": lambda p: (_mid_y(p, "hem_l", "hem_r") - _mid_y(p, "armpit_l", "armpit_r"))
    / max(_mid_y(p, "armpit_l", "armpit_r") - _mid_y(p, "neck_l", "neck_r"), 1),
    # dress length: waist -> hem over neck -> waist
    "skirt_length": lambda p: (_mid_y(p, "hem_l", "hem_r") - _mid_y(p, "waist_l", "waist_r"))
    / max(_mid_y(p, "waist_l", "waist_r") - _mid_y(p, "neck_l", "neck_r"), 1)
    if "waist_l" in p else (_mid_y(p, "hem_l", "hem_r") - _mid_y(p, "top_l", "top_r"))
    / max(_dist(p["top_l"], p["top_r"]), 1),
    # tunic length: armpit -> hem over neck -> armpit (a straight kurta has no narrow waist to measure from)
    "tunic_length": lambda p: (_mid_y(p, "hem_l", "hem_r") - _mid_y(p, "armpit_l", "armpit_r"))
    / max(_mid_y(p, "armpit_l", "armpit_r") - _mid_y(p, "neck_l", "neck_r"), 1),
    # trouser leg: crotch -> hem over waistband -> crotch
    "leg": lambda p: ((p["hem_lo"][1] + p["hem_ro"][1]) / 2 - p["crotch"][1])
    / max(p["crotch"][1] - _mid_y(p, "top_l", "top_r"), 1),
    # flare: hem width over waist (or waistband) width
    "flare": lambda p: _dist(p["hem_l"], p["hem_r"]) / max(_dist(p["waist_l"], p["waist_r"]) if "waist_l" in p
                                                           else _dist(p["top_l"], p["top_r"]), 1),
}
GRIDS = {"sleeve": (0.12, 0.25, 0.45, 0.7, 0.95), "top_hem": (0.3, 0.55, 0.75, 0.92),
         "skirt_length": (0.25, 0.45, 0.65, 0.85), "flare": (0.0, 4.0, 8.0, 14.0),
         "tunic_length": (0.15, 0.35, 0.55, 0.75),
         "leg": (0.15, 0.3, 0.5, 0.75, 0.97)}
KIND_GRIDS = {("peplum", "skirt_length"): (0.08, 0.15, 0.25, 0.35)}   # a peplum is short
PARAMS = {"tshirt": ("sleeve", "top_hem"), "tanktop": ("top_hem",),
          "shirt": ("sleeve", "top_hem"), "dress": ("sleeve", "skirt_length", "flare"), "skirt": ("skirt_length", "flare"),
          "shorts": ("leg",), "pants": ("leg",), "palazzo": ("leg",), "straight_pants": ("leg",),
          "peplum": ("sleeve", "skirt_length", "flare"), "kurta": ("sleeve", "tunic_length", "flare")}
# Estimates outside these ranges mean a landmark was misread, and the default is kept. Laid flat,
# trouser legs often touch, so the gap between them (our crotch) starts low and the legs read short.
PLAUSIBLE = {("pants", "leg"): (0.7, 1.0), ("palazzo", "leg"): (0.7, 1.0), ("straight_pants", "leg"): (0.7, 1.0),
             ("peplum", "skirt_length"): (0.05, 0.4),
             # a singlet's deep armholes make it read short against our shell's armholes: keep the default
             ("tanktop", "top_hem"): (0.45, 0.92), ("shorts", "leg"): (0.12, 0.55),
             ("kurta", "sleeve"): (0.5, 1.0), ("kurta", "skirt_length"): (0.3, 0.8),   # a kurta reaches mid-thigh at least
             ("shirt", "sleeve"): (0.2, 1.0)}   # shorter: the outline shows no sleeves (see sleeves_unseen)
FIELD = {"tunic_length": "skirt_length"}     # the Cut field a ratio sets, when it is named differently


def measure_ratio(param: str, landmarks: dict, mask: np.ndarray) -> float:
    return RATIOS[param](landmarks)


# Sleeve shape (puff, bell). Both add fabric: the sleeves' area over the squared underarm distance
# (landmarks.sleeve_fullness) rises steadily with either, on short and long sleeves, while a plain
# sleeve of the same length sets the baseline. Where the extra width sits tells them apart: a bell
# is wider at 80 % of its length than halfway (a puff is gathered back in at the cuff). Short
# sleeves are too small to tell reliably, so fullness there counts as a puff.
SLEEVE_STYLES = ("puff", "bell")
SLEEVE_SHAPED = ("tshirt", "shirt", "peplum", "dress", "kurta")
SHAPE_GRID = (0.0, 0.35, 0.7, 1.0)
FULLER = 1.2           # sleeves at least this much fuller than plain ones have a shape ...
FULLER_SHORT = 1.48    # ... short ones more so (a loose short sleeve is not a puff)
BELL_CUFF = 0.15       # a bell's cuff / middle width ratio exceeds a plain sleeve's by this much
BELL_MIN_SLEEVE = 0.4  # shorter sleeves: puff


@lru_cache(maxsize=32)
def sleeve_calibration(model: BodyModel, base: Cut, style: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(amounts, fullness of our shell's front view at each, cuff/middle width ratio of the plain sleeve)."""
    fullness, cuff = [], 1.0
    for v in SHAPE_GRID:
        panel = make_panel(model, build_shell(model, replace(base, **{"puff": 0.0, "bell": 0.0, style: v})))
        fullness.append(sleeve_fullness(panel.mask, panel.landmarks) or 0.0)
        if v == 0:
            w = sleeve_widths(panel.mask, panel.landmarks)
            cuff = float(w[2] / w[1]) if w is not None and w[1] > 0 else 1.0
    return np.array(SHAPE_GRID), np.array(fullness), cuff


def sleeve_shape(model: BodyModel, cut: Cut, mask: np.ndarray, landmarks: dict) -> tuple[str, float]:
    """("plain" | "puff" | "bell", amount 0..1) of the photo's sleeves."""
    if cut.sleeve <= 0:
        return "plain", 0.0
    full = sleeve_fullness(mask, landmarks)
    if full is None:
        return "plain", 0.0
    ref = replace(cut, sleeve=round(cut.sleeve * 20) / 20, puff=0.0, bell=0.0)
    amounts, plain_full, plain_cuff = sleeve_calibration(model, ref, "puff")
    if full < (FULLER if cut.sleeve >= BELL_MIN_SLEEVE else FULLER_SHORT) * plain_full[0]:
        return "plain", 0.0
    w = sleeve_widths(mask, landmarks)
    bell = (w is not None and w[1] > 0 and cut.sleeve >= BELL_MIN_SLEEVE
            and w[2] / w[1] > max(plain_cuff, 1.0) + BELL_CUFF)
    style = "bell" if bell else "puff"
    amounts, fullness, _ = sleeve_calibration(model, ref, style)
    if not np.all(np.diff(fullness) > 0):
        return "plain", 0.0
    return style, float(np.round(np.clip(np.interp(full, fullness, amounts), 0, 1), 2))


@lru_cache(maxsize=32)
def calibration(model: BodyModel, base: Cut, param: str) -> tuple[np.ndarray, np.ndarray]:
    """(parameter values, ratio measured on renders of the shell) for one parameter of one cut."""
    values, ratios = [], []
    for v in KIND_GRIDS.get((base.kind, param), GRIDS[param]):
        cut = replace(base, **{FIELD.get(param, param): v})
        try:
            panel = make_panel(model, build_shell(model, cut))
            ratios.append(measure_ratio(param, panel.landmarks, panel.mask))
            values.append(v)
        except (ValueError, KeyError):
            continue
    order = np.argsort(ratios)
    return np.array(values)[order], np.array(ratios)[order]


def has_sleeves(mask: np.ndarray, upper_frac: float = 1 / 3) -> bool:
    """Sleeves stick out sideways: the widest row of the top `upper_frac` of the outline is much wider
    than the narrowest row of 25-50 % (a sleeveless bodice is about as wide at the armholes as at the
    waist). On a long dress sleeves sit in its top fifth; looking further down would catch a full skirt."""
    rows = np.flatnonzero(mask.any(axis=1))
    top, bottom = rows[0], rows[-1]
    width = (mask > 0).sum(axis=1)
    upper = width[top: top + max(1, int((bottom - top) * upper_frac))].max()
    middle = width[top + (bottom - top) // 4: top + (bottom - top) // 2].min()
    return upper > 1.45 * middle


def is_strapless(mask: np.ndarray) -> bool:
    """A strapless top edge: just below the outline's top (past a slightly tilted edge, 2 % of its
    height) the rows are one run nearly as wide as the bodice further down (straps make two runs,
    shoulders and a neckline a dip)."""
    rows = np.flatnonzero(mask.any(axis=1))
    top, h = rows[0], rows[-1] - rows[0]
    below = (mask[top + int(0.12 * h)] > 0).sum()
    for y in range(top + max(1, int(0.02 * h)), top + max(4, int(0.07 * h))):
        xs = np.flatnonzero(mask[y])
        if len(xs) == 0 or len(np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)) != 1 or len(xs) < 0.75 * below:
            return False
    return True


SLEEVE_ZONE = {"dress": 0.22, "peplum": 0.35}   # how far down a garment's sleeves are looked for
UNSEEN_SLEEVE = 0.15   # a sleeve shorter than this (over the armpit -> neck height) is not in the outline


def sleeves_unseen(landmarks: dict) -> bool:
    """The outline shows no sleeve on at least one side: its cuff point is (nearly) its underarm. Sleeves
    laid along the body or folded over its front (a common way to photograph a shirt flat) leave the outline
    without sleeves; read from it they came out as short puffs, with the folded sleeves printed on the body.
    (A sleeve read implausibly short for the kind, PLAUSIBLE, counts as unseen too: cut_from_photo.)"""
    names = ("armpit_l", "armpit_r", "sleeve_l", "sleeve_r", "neck_l", "neck_r")
    if not all(n in landmarks for n in names):
        return False
    height = max(_mid_y(landmarks, "armpit_l", "armpit_r") - _mid_y(landmarks, "neck_l", "neck_r"), 1)
    shortest = min(_dist(landmarks["armpit_l"], landmarks["sleeve_l"]), _dist(landmarks["armpit_r"], landmarks["sleeve_r"]))
    return shortest < UNSEEN_SLEEVE * height


def cut_from_photo(model: BodyModel, kind: str, mask: np.ndarray, neckline: str | None = None) -> tuple[Cut, dict]:
    """(the Cut, the photo's landmarks for that cut)."""
    base = DEFAULT_CUTS[kind]
    if neckline:
        base = replace(base, neckline=neckline)
    if kind in ("dress", "peplum"):
        sleeves = has_sleeves(mask, SLEEVE_ZONE[kind])
        base = replace(base, sleeve=0.25 if sleeves else 0.0)
    if kind in ("dress", "peplum") and base.sleeve <= 0 and not neckline and is_strapless(mask):
        base = replace(base, neckline="strapless")
    landmarks = detect_landmarks(mask, kind, sleeves=base.sleeve > 0, strapless=base.neckline == "strapless")
    # Sleeves the outline does not show keep the kind's own (a shirt's long ones), plain; without their cuff
    # points the texture warp maps the cloth's sleeves to the photo's sides, where such sleeves lie.
    unseen = base.sleeve > 0 and sleeves_unseen(landmarks)
    # a t-shirt or shirt chosen for a sleeveless photo: its straps are no sleeves (read as sleeves, a singlet
    # made a boxy t-shirt with elbow-length sleeves and a dented side)
    unseen |= kind in ("tshirt", "shirt") and armholes(mask) is True
    cut = base
    for param in PARAMS[kind]:
        if param == "sleeve" and (base.sleeve <= 0 or unseen):
            continue
        try:
            r = measure_ratio(param, landmarks, mask)
        except (KeyError, ValueError):
            continue
        field = FIELD.get(param, param)
        values, ratios = calibration(model, base, param)
        # Invert only a curve that clearly rises with the parameter; otherwise keep the default.
        if len(values) >= 3 and np.all(np.diff(values) > 0) and ratios[-1] - ratios[0] > 0.2:
            estimate = float(np.round(np.interp(r, ratios, values), 3))
            lo, hi = PLAUSIBLE.get((kind, field), (-np.inf, np.inf))
            if lo <= estimate <= hi:      # outside: a misread landmark (e.g. trouser legs that touch)
                cut = replace(cut, **{field: estimate})
            elif param == "sleeve" and estimate < lo:
                unseen = True             # too short for the kind: no sleeves in the outline
    if unseen:
        landmarks = {n: p for n, p in landmarks.items() if n not in ("sleeve_l", "sleeve_r")}
    if kind in SLEEVE_SHAPED and cut.sleeve > 0 and not unseen:
        style, amount = sleeve_shape(model, cut, mask, landmarks)
        if style != "plain" and amount > 0:
            cut = replace(cut, **{style: amount})
    if kind == "peplum":                          # (after the sleeves: they are read on the plain shell)
        cut = drop_waist(model, cut, landmarks)
    return cut, landmarks


def drop_waist(model: BodyModel, cut: Cut, landmarks: dict) -> Cut:
    """A peplum whose flare starts below the waist (a drop waist). The length read so far runs from the
    waist to the hem; the photo says what fraction of it comes before the flare (its seam landmarks), and
    that part becomes the seam drop, the rest the flounce. Measured on the photo and converted with the
    body's own lengths: on a render of the shell the bodice follows the hips, so the flare's start cannot
    be found there the same way, and a calibration against renders would not work."""
    if not all(k in landmarks for k in ("seam_l", "waist_l", "hem_l")):
        return cut
    waist = _mid_y(landmarks, "waist_l", "waist_r")
    frac = (_mid_y(landmarks, "seam_l", "seam_r") - waist) / max(_mid_y(landmarks, "hem_l", "hem_r") - waist, 1)
    if frac < 0.15:                               # flares from the waist
        return cut
    skirt_top, crotch_y, ankle_y = body_heights(model)
    total = cut.skirt_length * (skirt_top - ankle_y)
    seam = float(np.clip(frac * total / (skirt_top - crotch_y), 0, 0.75))
    drop = seam * (skirt_top - crotch_y)
    flounce = max(total - drop, 0.06 * (skirt_top - ankle_y))
    return replace(cut, seam=round(seam, 3), skirt_length=round(float(flounce / (skirt_top - ankle_y)), 3))


def sleeve_style(cut: Cut) -> str:
    """A label for the sleeves: sleeveless, plain, puff or bell."""
    if cut.sleeve <= 0:
        return "sleeveless"
    if max(cut.puff, cut.bell) < 0.15:
        return "plain"
    return "puff" if cut.puff >= cut.bell else "bell"
