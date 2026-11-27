"""Photo analysis for real product shots: hangers, hidden underarms, long tops, texture gaps."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from tryon.body_model import ShapeParams
from tryon.garment import inpaint
from tryon.garment.classify import length_prior, length_ratio
from tryon.garment.landmarks import detect_landmarks
from tryon.garment.process import fill_panel
from tryon.garment.segment import fabric_mask, remove_hanger
from tryon.garment.shell import DEFAULT_CUTS, build_shell, triangle_normals

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
BG, CLOTH = (25, 25, 25), (205, 225, 235)     # BGR: a dark backdrop, a light fabric


def kurta_on_a_hanger(sleeves_hang: bool = True):
    """(image, mask): a knee-length kurta whose long sleeves hang over its sides, on a dark hanger."""
    img = np.full((900, 700, 3), BG, np.uint8)
    body = np.array([(270, 120), (430, 120), (470, 150), (480, 820), (220, 820), (230, 150)], np.int32)
    cv2.fillPoly(img, [body], CLOTH)
    for s in (-1, 1):   # sleeves: from the shoulder down along the side, touching the body
        x0 = 350 + s * 120
        sleeve = np.array([(x0, 140), (x0 + s * 50, 150), (x0 + s * 80, 520), (x0 + s * 20, 530),
                           (x0 - s * 5, 300 if sleeves_hang else 180)], np.int32)
        cv2.fillPoly(img, [sleeve], CLOTH)
        cv2.line(img, (x0 + s * 8, 330), (x0 + s * 12, 515), BG, 6)     # the gap under the sleeve
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[np.any(img != BG, axis=2)] = 255
    hook = mask.copy() * 0
    cv2.rectangle(img, (325, 60), (375, 140), (10, 10, 10), -1)          # the stand's neck ...
    cv2.rectangle(hook, (325, 60), (375, 140), 255, -1)
    cv2.line(img, (350, 20), (350, 60), (10, 10, 10), 4)                 # ... and the hook
    cv2.line(hook, (350, 20), (350, 60), 255, 4)
    return img, mask | hook, mask


def test_hanger_is_removed_from_the_mask():
    img, with_hanger, garment = kurta_on_a_hanger()
    out = remove_hanger(img, with_hanger)
    hanger = (with_hanger > 0) & (garment == 0)
    assert (out[hanger] > 0).mean() < 0.1                     # the hanger is gone ...
    assert (out[garment > 0] > 0).mean() > 0.97               # ... the garment stays


def test_background_showing_through_is_not_fabric():
    img, _, garment = kurta_on_a_hanger()
    filled = garment.copy()
    filled[img[..., 0] == BG[0]] = 0
    closed = cv2.morphologyEx(garment, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))   # the gap is inside
    fabric = fabric_mask(img, closed)
    gap = (closed > 0) & np.all(img == BG, axis=2)
    assert gap.sum() > 100 and (fabric[gap] > 0).mean() < 0.2
    assert (fabric[filled > 0] > 0).mean() > 0.97


def test_hidden_underarm_is_placed_below_the_neck():
    img, _, mask = kurta_on_a_hanger()
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    p = detect_landmarks(mask, "kurta")
    neck_y = (p["neck_l"][1] + p["neck_r"][1]) / 2
    width = p["armpit_r"][0] - p["armpit_l"][0]
    for side in "lr":
        assert p[f"armpit_{side}"][1] - neck_y < 0.6 * width   # not at the elbow, where the gap ends
        assert p[f"sleeve_{side}"][1] > 450                    # the cuff is still the hanging sleeve's end


def test_long_tops_are_not_shirts():
    assert length_prior("shirt", 2.3) < 0.05 and length_prior("kurta", 2.3) > 0.95
    assert length_prior("tshirt", 1.3) > 0.95 and length_prior("kurta", 1.3) < 0.1
    assert length_prior("skirt", 2.3) == 1.0
    img, _, mask = kurta_on_a_hanger()
    assert length_ratio(mask) > 2.0


def test_kurta_falls_straight_without_a_peplum(model):
    """The kurta's skirt hangs on with its body (no step at the waist, unlike a flared peplum)."""
    shell = build_shell(model, DEFAULT_CUTS["kurta"])
    assert [mode for _, mode in shell.groups] == ["torso"]
    idx = shell.groups[0][0]
    for params in (ShapeParams(0.0, {"weight": 0.4}), ShapeParams(1.0), ShapeParams(1.0, {"weight": 1, "belly": 0.8})):
        V = model.vertices(params)
        G = shell.place(model, V)
        waist = V[model.landmarks["waist"], 1]

        def radius(lo, hi):
            s = idx[(G[idx, 1] > lo) & (G[idx, 1] < hi)]
            xz = G[s][:, [0, 2]]
            return np.linalg.norm(xz - xz.mean(axis=0), axis=1).max()

        assert radius(waist - 1.0, waist - 0.5) < 1.08 * radius(waist, waist + 0.5)
        knee = model.joint(V, "lowerleg01.L____head")[1]
        assert G[:, 1].min() < knee + 0.5                       # knee length by default


def stripes(size: int = 256) -> np.ndarray:
    x = np.arange(size)
    row = np.where((x // 16) % 2 == 0, 220, 60).astype(np.uint8)
    return np.repeat(np.repeat(row[None, :, None], size, axis=0), 3, axis=2)


@pytest.mark.parametrize("use_lama", [False, True])
def test_texture_gaps_are_filled(use_lama):
    if use_lama and inpaint.session(inpaint.LAMA) is None:
        pytest.skip("run scripts/download_models.py")
    truth = stripes()
    valid = np.full(truth.shape[:2], 255, np.uint8)
    valid[96:160, 96:160] = 0
    silhouette = np.full_like(valid, 255)
    inpaint.ENABLED = use_lama
    try:
        out, method = fill_panel(np.where(valid[..., None] > 0, truth, 0).astype(np.uint8), valid, silhouette)
    finally:
        inpaint.ENABLED = False
    assert method == ("lama" if use_lama else "telea")
    far = cv2.erode(valid, np.ones((9, 9), np.uint8)) > 0     # beyond the hole's soft edge
    assert np.abs(out[far].astype(int) - truth[far]).max() <= 1   # the photo's own pixels are kept
    hole = out[96:160, 96:160, 0].astype(float)
    if use_lama:   # the generative fill continues the stripes, a smooth fill would average them to grey
        r = np.corrcoef(hole.mean(axis=0), truth[96:160, 96:160, 0].mean(axis=0))[0, 1]
        assert r > 0.6 and hole.std() > 40


def test_uploaded_kurta_photo_end_to_end(model):
    """The t-shirt sample cut as a kurta gets the straight long shell and a filled texture."""
    from tryon.garment.process import analyse_photo, make_garment

    g = make_garment(model, analyse_photo((SAMPLES / "tshirt_gym.jpg").read_bytes()), "kurta")
    assert g.kind == "kurta" and g.fill in ("telea", "pull-push") and g.cut.skirt_length > 0.1
    front = cv2.imdecode(np.frombuffer(g.textures["front.jpg"], np.uint8), cv2.IMREAD_COLOR)
    assert front.shape[:2] == (1024, 1024)
    N = triangle_normals(g.shell.canonical(model), g.shell.triangles)
    assert np.isfinite(N).all()
