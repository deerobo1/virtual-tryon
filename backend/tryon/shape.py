"""Body-shape classification from bust, waist and hip girths.

Women: the rules of FFIT, the Female Figure Identification Technique (Simmons,
Istook & Devarajan, J. Textile and Apparel Technology and Management, 2004),
converted from inches to cm. FFIT also uses a high-hip girth to tell its
"spoon" from its "bottom hourglass"; we do not measure the high hip, so those
two fold into pear and hourglass. FFIT has no apple class (its oval and diamond
need belly measurements), so we add one, checked first: a waist within 2" of
both the bust and the hips, i.e. no visible waist.

Men: menswear sizing describes the torso by its "drop", chest minus waist
(a standard suit assumes about 6", an athletic cut 8"). We use those drops to
separate inverted triangle / trapezoid / rectangle, plus the same apple and
pear tests as for women.

The class picks a MakeHuman body-shape preset (body_model.BODY_SHAPES) that the
fit holds fixed while matching the measurements, so the class changes where the
body carries its volume, not the measured girths.
"""

from __future__ import annotations

from dataclasses import dataclass

INCH = 2.54

LABELS = {"apple": "Apple", "pear": "Pear", "hourglass": "Hourglass", "rectangle": "Rectangle",
          "inverted_triangle": "Inverted triangle", "trapezoid": "Trapezoid"}


@dataclass
class ShapeClass:
    shape: str
    rule: str      # the rule that fired, for the UI and the report

    def to_dict(self) -> dict:
        return {"shape": self.shape, "label": LABELS[self.shape], "rule": self.rule}


def classify_body_shape(sex: str, bust: float, waist: float, hips: float) -> ShapeClass:
    """Classify a body from its bust (chest), natural waist and hip girths in cm."""
    b_h, h_b = bust - hips, hips - bust
    b_w, h_w = bust - waist, hips - waist
    inch = lambda cm: f'{cm / INCH:.1f}"'   # noqa: E731

    if b_w < 2 * INCH and h_w < 2 * INCH:
        return ShapeClass("apple", f"waist within 2\" of bust and hips (bust-waist {inch(b_w)}, hips-waist {inch(h_w)})")

    if sex == "female":
        if b_h <= 1 * INCH and h_b < 3.6 * INCH and (b_w >= 9 * INCH or h_w >= 10 * INCH):
            return ShapeClass("hourglass", f"bust ~ hips and a defined waist (bust-waist {inch(b_w)}, hips-waist {inch(h_w)})")
        if 3.6 * INCH <= h_b < 10 * INCH and h_w >= 9 * INCH:
            return ShapeClass("hourglass", f"bottom hourglass: hips-bust {inch(h_b)}, hips-waist {inch(h_w)} >= 9\"")
        if 1 * INCH < b_h < 10 * INCH and b_w >= 9 * INCH:
            return ShapeClass("hourglass", f"top hourglass: bust-hips {inch(b_h)}, bust-waist {inch(b_w)} >= 9\"")
        if h_b > 2 * INCH and h_w >= 7 * INCH:
            return ShapeClass("pear", f"spoon: hips-bust {inch(h_b)} > 2\", hips-waist {inch(h_w)} >= 7\"")
        if h_b >= 3.6 * INCH:
            return ShapeClass("pear", f"triangle: hips-bust {inch(h_b)} >= 3.6\"")
        if b_h >= 3.6 * INCH:
            return ShapeClass("inverted_triangle", f"bust-hips {inch(b_h)} >= 3.6\"")
        return ShapeClass("rectangle", f"bust ~ hips, waist not defined (bust-waist {inch(b_w)} < 9\")")

    if h_b >= 3.6 * INCH:
        return ShapeClass("pear", f"hips-chest {inch(h_b)} >= 3.6\"")
    if b_w >= 8 * INCH:
        return ShapeClass("inverted_triangle", f"chest-waist drop {inch(b_w)} >= 8\" (athletic)")
    if b_w >= 4 * INCH:
        return ShapeClass("trapezoid", f"chest-waist drop {inch(b_w)} between 4\" and 8\"")
    return ShapeClass("rectangle", f"chest-waist drop {inch(b_w)} < 4\"")
