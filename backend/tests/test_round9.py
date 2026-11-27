"""Fixes from the web-photo field test: dress forms, strapless dresses, embroidered sleeves, touching trouser
legs, T-shaped flat shirts, drop-waist peplums."""

import cv2
import numpy as np

from tryon.body_model import ShapeParams
from tryon.garment.classify import shape_prior
from tryon.garment.cut import cut_from_photo, is_strapless
from tryon.garment.landmarks import detect_landmarks
from tryon.garment.segment import open_leg_gap, remove_hanger
from tryon.garment.shell import DEFAULT_CUTS, STRAPLESS_ABOVE_BUST_DM, build_shell

BG = (40, 40, 40)
rng = np.random.default_rng(0)


def lace(img: np.ndarray, region: np.ndarray) -> None:
    """Paint a busy black-and-white pattern (like lace) into `region`."""
    noise = (rng.random(img.shape[:2]) > 0.5).astype(np.uint8) * 200 + 30
    noise = cv2.resize(cv2.resize(noise, None, fx=0.25, fy=0.25), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    img[region > 0] = np.repeat(noise[..., None], 3, axis=2)[region > 0]


def gown_on_a_form():
    """(image, mask with the form, garment-only mask): a strapless lace gown on a smooth white dress form."""
    img = np.full((800, 520, 3), BG, np.uint8)
    form = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(form, (235, 40), (285, 120), 255, -1)                               # neck
    cv2.ellipse(form, (260, 175), (95, 70), 0, 180, 360, 255, -1)                      # shoulders / chest
    cv2.rectangle(form, (165, 170), (355, 190), 255, -1)
    gown = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(gown, [np.array([(170, 185), (350, 185), (340, 330), (470, 760), (50, 760), (180, 330)], np.int32)], 255)
    img[form > 0] = (235, 235, 235)
    lace(img, gown)
    return img, form | gown, gown


def test_dress_form_is_removed_and_the_gown_reads_as_strapless(model):
    img, mask, gown = gown_on_a_form()
    out, occluder = remove_hanger(img, mask, return_occluder=True)
    form_only = (mask > 0) & (gown == 0)
    assert (out[form_only] > 0).mean() < 0.1 and occluder[form_only].mean() > 0.8
    assert (out[gown > 0] > 0).mean() > 0.95
    assert is_strapless(out)
    cut, _ = cut_from_photo(model, "dress", out)
    assert cut.neckline == "strapless" and cut.sleeve == 0 and cut.puff == 0


def test_a_plain_garment_keeps_its_smooth_top():
    """Only a textured garment can be told apart from a smooth form of the same colour; a plain one is
    left alone (nothing distinguishes it from its form)."""
    img, mask, gown = gown_on_a_form()
    img[gown > 0] = (235, 235, 235)                                                    # plain, the form's colour
    out = remove_hanger(img, mask)
    assert (out[mask > 0] > 0).mean() > 0.97


def test_strapless_shell_ends_above_the_bust(model):
    shell = build_shell(model, DEFAULT_CUTS["dress"].__class__(**{**DEFAULT_CUTS["dress"].to_dict(),
                                                                   "neckline": "strapless", "sleeve": 0.0}))
    V = model.vertices(ShapeParams(0.5))
    G = shell.place(model, V)
    bust_y = V[model.landmarks["bust"], 1]
    assert G[:, 1].max() < bust_y + STRAPLESS_ABOVE_BUST_DM + 0.4                    # no shoulders or straps


def test_embroidered_sleeves_are_not_taken_for_a_hanger():
    """Dark sleeve bands reaching the top edge, far from the centre, stay part of the garment."""
    img = np.full((400, 900, 3), (230, 230, 230), np.uint8)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(mask, (40, 60), (860, 160), 255, -1)                                 # arms straight out
    cv2.rectangle(mask, (330, 60), (570, 380), 255, -1)                                # body
    img[mask > 0] = (250, 250, 250)
    for x0 in (60, 180, 640, 760):                                                     # black bands on the sleeves
        cv2.rectangle(img, (x0, 60), (x0 + 90, 160), (20, 20, 20), -1)
    img[mask == 0] = (150, 150, 150)
    out = remove_hanger(img, mask)
    assert (out[60:160, 60:150] > 0).all() and (out[60:160, 760:850] > 0).all()


def test_flat_shirt_neck_points_sit_beside_the_centre():
    mask = np.zeros((400, 900), np.uint8)
    cv2.rectangle(mask, (40, 60), (860, 160), 255, -1)
    cv2.rectangle(mask, (330, 60), (570, 380), 255, -1)
    cv2.ellipse(mask, (450, 60), (40, 12), 0, 0, 180, 0, -1)                            # a shallow neckline
    p = detect_landmarks(mask, "shirt")
    for side in "lr":
        assert abs(p[f"neck_{side}"][0] - 450) < 0.25 * 820


def test_touching_trouser_legs_are_split():
    img = np.full((700, 420, 3), (255, 255, 255), np.uint8)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(mask, (110, 20), (310, 680), 255, -1)
    cv2.rectangle(mask, (205, 640), (215, 680), 0, -1)                                 # the gap between the hems
    img[mask > 0] = (30, 30, 160)
    cv2.line(img, (210, 180), (210, 640), (255, 255, 255), 3)                          # backdrop seen between the legs
    out = open_leg_gap(img, mask)
    p = detect_landmarks(out, "pants")
    assert p["crotch"][1] < 260                                                        # was at the hem (~640)


def peplum_outline(seam_row: int) -> np.ndarray:
    """A short-sleeved top, narrow at the waist (row 330), flaring from `seam_row` to the hem (row 560)."""
    mask = np.zeros((600, 600), np.uint8)
    pts = [(230, 40), (370, 40), (430, 70), (520, 170), (470, 220), (420, 190), (410, 330), (410, seam_row),
           (480, 560), (120, 560), (190, seam_row), (190, 330), (180, 190), (130, 220), (80, 170), (170, 70)]
    cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
    return mask


def test_peplum_shape_and_drop_waist(model):
    assert shape_prior(peplum_outline(360)).get("peplum", 1) > 1                       # short flare below a narrow waist
    high, _ = cut_from_photo(model, "peplum", peplum_outline(335))
    low, _ = cut_from_photo(model, "peplum", peplum_outline(470))
    assert low.seam > high.seam + 0.15                                                 # the flare starts lower
