"""Clothing sizes: which standard size fits a body, and how a garment of a given size sits on it.

Size charts list the body measurements each size is made for. These are the usual
international letter sizes (XS-XXL), the upper body measurement of each size in cm,
as typical retail charts give them (women: US 0-2 ... 16-18 / EU 32 ... 46;
men: chest 34" ... 48"). Charts differ between brands by a few cm; one standard chart
is used here so the size is reproducible.

Recommendation: the smallest size whose chart values are at least the body's for
every measurement that matters for that garment (bust/chest for tops, waist and hips
for bottoms, all three for dresses). Underwear is free size.

Wearing a size: the cloth is cut for the chart's body plus the garment's ease. On a
real body, each horizontal slice of cloth is scaled by chart girth / body girth at
that height (bust, waist and hip levels, interpolated between them): a bigger size
hangs looser, a smaller one would be tighter than the body (it is shown skin-tight and
reported as too small).
"""

from __future__ import annotations

import numpy as np

SIZES = ("XS", "S", "M", "L", "XL", "XXL")
CHARTS = {   # body measurement (cm) up to which each size fits
    "female": {"bust": (82, 86, 92, 98, 104, 112), "waist": (64, 68, 74, 80, 86, 94),
               "hips": (90, 94, 100, 106, 112, 120)},
    "male": {"bust": (86, 92, 100, 108, 116, 124), "waist": (72, 78, 86, 94, 102, 110),
             "hips": (88, 94, 100, 106, 112, 118)},
}
MEASURES = {   # what a garment's size is chosen by
    "tshirt": ("bust",), "tanktop": ("bust",), "shirt": ("bust",), "kurta": ("bust",),
    "dress": ("bust", "waist", "hips"),
    "skirt": ("waist", "hips"), "shorts": ("waist", "hips"), "pants": ("waist", "hips"),
    "palazzo": ("waist", "hips"), "straight_pants": ("waist", "hips"), "peplum": ("bust", "waist"),
}
FREE_SIZE = ("bra", "briefs")
TOLERANCE_CM = 1.0      # a chart value this much under the body still counts as fitting


def recommend(sex: str, kind: str, body: dict[str, float]) -> str | None:
    """The smallest size that fits `body` (cm) for this garment kind; None for free-size garments."""
    if kind in FREE_SIZE or kind not in MEASURES:
        return None
    chart = CHARTS[sex]
    for i, size in enumerate(SIZES):
        if all(chart[m][i] + TOLERANCE_CM >= body[m] for m in MEASURES[kind]):
            return size
    return SIZES[-1]


def fit_report(sex: str, kind: str, size: str, body: dict[str, float]) -> dict:
    """Per measurement: body, chart value of `size` and the verdict (fits / loose / too small)."""
    i = SIZES.index(size)
    out = {}
    for m in MEASURES.get(kind, ()):
        chart = CHARTS[sex][m][i]
        diff = chart - body[m]
        verdict = "too small" if diff < -TOLERANCE_CM else "loose" if diff > 10 else "fits"
        out[m] = {"body": round(body[m], 1), "size": chart, "verdict": verdict}
    return out


def girth_scale(sex: str, size: str, body: dict[str, float], heights: dict[str, float]):
    """(heights, scales) for Shell.place: chart girth / body girth at the hip, waist and bust levels."""
    i = SIZES.index(size)
    names = sorted(("hips", "waist", "bust"), key=lambda m: heights[m])
    ys = np.array([heights[m] for m in names])
    scales = np.array([CHARTS[sex][m][i] / body[m] for m in names])
    return ys, np.clip(scales, 0.8, 1.35)
