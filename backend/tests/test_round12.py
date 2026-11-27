"""Outlines and sleeveless tops (27 Nov): a shirt's collar is not a dress form's neck, its collar's shadow is
not a hanger, and armholes below straps make a tank top, not a t-shirt."""

import sys
from pathlib import Path

import cv2
import numpy as np

from tryon.garment.classify import shape_prior
from tryon.garment.cut import cut_from_photo, sleeve_style
from tryon.garment.landmarks import armholes
from tryon.garment.segment import _remove_form, _remove_hanger

sys.path.insert(0, str(Path(__file__).parent))
from test_round10 import DROPPED_TEE, mask_of  # noqa: E402

CHAMBRAY = (205, 160, 110)                                                     # BGR


def woven(shape, colour, seed=0, grain=3, sd=22.0) -> np.ndarray:
    """An image of `colour` with a coarse random weave (edge energy like a woven shirt's)."""
    rng = np.random.default_rng(seed)
    noise = cv2.resize(rng.normal(0, sd, (shape[0] // grain, shape[1] // grain)), (shape[1], shape[0]),
                       interpolation=cv2.INTER_NEAREST)[..., None]
    return np.clip(np.array(colour, float) + noise, 0, 255).astype(np.uint8)


def shirt_with_a_collar():
    """(image, mask, collar): a woven shirt laid flat whose collar stands up as a narrow centred column above
    its shoulders, with a small smooth dark label on the collar."""
    img = np.full((700, 600, 3), (60, 120, 170), np.uint8)                    # wood-ish backdrop
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array([(140, 140), (460, 140), (520, 220), (520, 660), (80, 660), (80, 220)], np.int32)], 255)
    collar = np.zeros_like(mask)
    cv2.rectangle(collar, (270, 70), (330, 145), 255, -1)
    mask |= collar
    img[mask > 0] = woven(img.shape[:2], CHAMBRAY, seed=4)[mask > 0]
    cv2.rectangle(img, (290, 95), (310, 112), (25, 25, 30), -1)                # the label: smooth and dark
    return img, mask, collar


def test_a_shirts_collar_is_not_a_dress_forms_neck():
    """A dress form's neck is a narrow centred column above the garment, smooth throughout. A shirt's
    collar is one too, but woven: one smooth label on it made the chambray shirt lose its collar and the
    tops of its shoulders. Only a mostly smooth column is a form now."""
    img, mask, collar = shirt_with_a_collar()
    out, form = _remove_form(img, mask)
    assert not form.any() and (out[collar > 0] > 0).all()


def test_a_dark_patch_at_the_collar_is_not_a_hanger():
    """Blobs far from the garment's colours at the top centre are hangers when large (a kurta's: 2.5 % of the
    garment's area); a collar's shadow, a drawstring or a label (0.4-0.65 %) are the garment's own."""
    img, mask, collar = shirt_with_a_collar()
    cv2.rectangle(img, (272, 72), (300, 100), (15, 15, 18), -1)                # the shadow in the collar's fold
    out, drop = _remove_hanger(img, mask, 5, 28.0)
    assert not drop.any() and (out == mask).all()
    cv2.rectangle(img, (240, 72), (360, 160), (15, 15, 18), -1)                # a black plastic hanger's bar
    out, drop = _remove_hanger(img, mask, 5, 28.0)
    assert drop.sum() > 0.01 * (mask > 0).sum()


# A singlet laid flat: straps, a scoop neckline, armholes curving in below the straps down to the chest, a
# straight body (armholes as deep as on the field-test singlets: 0.05-0.10 of the width).
SINGLET = np.array([(200, 60), (250, 60), (265, 150), (335, 150), (350, 60), (400, 60), (390, 120), (405, 180),
                    (440, 230), (450, 700), (150, 700), (160, 230), (195, 180), (210, 120)], np.int32)
TSHIRT = np.array([(240, 60), (360, 60), (520, 120), (580, 260), (480, 300), (450, 250), (450, 700), (150, 700),
                   (150, 250), (120, 300), (20, 260), (80, 120)], np.int32)
STRAPLESS = np.array([(170, 150), (430, 150), (440, 300), (520, 700), (80, 700), (160, 300)], np.int32)


def outline(points: np.ndarray) -> np.ndarray:
    mask = np.zeros((760, 600), np.uint8)
    cv2.fillPoly(mask, [points], 255)
    return mask


def test_armholes_below_straps_tell_a_singlet_from_a_tshirt():
    """Under a sleeve, the hollow at a side of the outline starts at the sleeve's end, at the garment's full
    width; an armhole starts at a strap, inside it. Widths alone did not separate a singlet from an
    oversized, dropped-shoulder tee."""
    assert armholes(outline(SINGLET)) is True
    assert armholes(outline(TSHIRT)) is False
    assert armholes(mask_of(DROPPED_TEE)) is False
    assert armholes(outline(STRAPLESS)) is None                               # no hollows to tell by


def test_a_singlet_is_a_tank_top_not_a_tshirt():
    """A men's singlet was called a t-shirt (0.38 against 0.34 for a tank top) and its straps became
    elbow-length sleeves: a boxy, dented t-shirt. Its armholes now weigh in for a tank top."""
    prior = shape_prior(outline(SINGLET))
    clip = {"tshirt": 0.38, "tanktop": 0.34, "shirt": 0.10}
    posterior = {k: p * prior.get(k, 1.0) for k, p in clip.items()}
    assert max(posterior, key=posterior.get) == "tanktop"
    assert shape_prior(outline(TSHIRT)).get("tanktop", 1.0) < 1.0             # sleeves out: not a tank top


def test_tshirt_chosen_for_a_singlet_keeps_tshirt_sleeves(model):
    """Chosen by hand for a singlet's photo, a t-shirt keeps a t-shirt's own sleeves, plain: read from the
    outline, the straps made elbow-length sleeves."""
    cut, landmarks = cut_from_photo(model, "tshirt", outline(SINGLET))
    assert cut.sleeve < 0.3 and sleeve_style(cut) == "plain"
    assert "sleeve_l" not in landmarks and "sleeve_r" not in landmarks


def test_a_flat_shirts_neckline_is_at_the_base_of_its_collar():
    """A shirt laid flat with its collar standing up between the shoulders, tilted and off the centre: no
    neckline dip. The topmost points beside the centre put one neck point on top of the collar and the
    other on a shoulder, which skewed the front; the neck points are now where the collar meets the
    shoulders, at the same height."""
    from tryon.garment.landmarks import detect_landmarks
    mask = np.zeros((760, 800), np.uint8)
    cv2.fillPoly(mask, [np.array([(300, 100), (300, 30), (470, 70), (470, 98), (560, 110), (760, 170), (760, 270),
                                  (600, 250), (600, 700), (200, 700), (200, 250), (40, 270), (40, 170), (240, 112)],
                                 np.int32)], 255)
    p = detect_landmarks(mask, "shirt")
    (_, yl), (_, yr) = p["neck_l"], p["neck_r"]
    assert abs(yl - yr) < 0.03 * 670 and min(yl, yr) > 90                     # level, below the collar's top
