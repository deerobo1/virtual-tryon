"""A shirt photographed with its sleeves down its sides or folded over its front (the men's field test,
27 Nov): only its torso is mapped, its sleeves get the photo's fabric, and that fabric is the shirt's main
cloth (not its denim placket and yoke)."""

from types import SimpleNamespace

import cv2
import numpy as np

from tryon.garment import process
from tryon.garment.landmarks import detect_landmarks
from tryon.garment.process import analyse_photo, make_garment
from tryon.garment.texture import _main_fabric, fabric_patch

CHAMBRAY, DENIM = (205, 160, 110), (125, 85, 55)                               # BGR


def weave(img: np.ndarray, region: np.ndarray, colour, seed: int, grain: int = 3) -> None:
    """Paint `colour` with a coarse random weave into `region`."""
    rng = np.random.default_rng(seed)
    noise = cv2.resize(rng.normal(0, 14, (img.shape[0] // grain, img.shape[1] // grain)), (img.shape[1], img.shape[0]),
                       interpolation=cv2.INTER_NEAREST)[..., None]
    img[region > 0] = np.clip(np.array(colour, float) + noise, 0, 255)[region > 0].astype(np.uint8)


def shirt_with_sleeves_down() -> bytes:
    """A shirt laid flat with its sleeves along its sides: no sleeve sticks out of the outline. A dark
    placket runs down its centre."""
    img = np.full((800, 800, 3), (235, 235, 235), np.uint8)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array([(340, 80), (460, 80), (560, 120), (575, 160), (575, 640), (505, 660), (505, 700),
                                  (295, 700), (295, 660), (225, 640), (225, 160), (240, 120)], np.int32)], 255)
    cv2.ellipse(mask, (400, 80), (55, 25), 0, 0, 180, 0, -1)
    weave(img, mask, CHAMBRAY, seed=1)
    placket = np.zeros_like(mask)
    cv2.rectangle(placket, (390, 100), (410, 700), 255, -1)
    img[(placket > 0) & (mask > 0)] = DENIM
    return cv2.imencode(".png", img)[1].tobytes()


def placket_and_sleeves(g) -> tuple[np.ndarray, float]:
    """(the placket's offset from the cloth's centre front at 8 heights, armpits -> hem, in UV pixels;
    how much the sleeves' colour varies)."""
    front = cv2.imdecode(np.frombuffer(g.textures["front.jpg"], np.uint8), cv2.IMREAD_COLOR).astype(int)
    lm = g.panel.landmarks
    dark = front.sum(axis=2) < 330
    centre = (lm["neck_l"][0] + lm["neck_r"][0]) / 2
    left, right = int(lm["armpit_l"][0]), int(lm["armpit_r"][0])
    offsets = [np.flatnonzero(dark[y, left:right]).mean() + left - centre
               for y in np.linspace(lm["armpit_l"][1], lm["hem_l"][1] - 20, 8).astype(int)]
    sleeves = (process._sleeve_pixels(g.shell, g.panel) > 0) & (g.panel.mask > 0)
    return np.array(offsets), float(front[sleeves].std(axis=0).mean())


def test_sleeves_the_outline_does_not_show_map_only_the_torso(model, monkeypatch):
    """Mapped whole onto the cloth's front, the photo's sleeves (lying along its sides) were stretched
    over the cloth's sleeves and, on the field-test shirt, skewed its yoke and placket. Now only the
    torso is mapped: the placket runs down the centre front, and the sleeves are the photo's fabric
    tile (as even as the cloth itself), not stretched photo."""
    photo = analyse_photo(shirt_with_sleeves_down())
    offsets, sleeve_spread = placket_and_sleeves(make_garment(model, photo, "shirt"))
    assert np.median(np.abs(offsets)) < 4 and np.abs(offsets).max() < 20
    monkeypatch.setattr(process, "_sleeves_unseen", lambda cut, landmarks: False)    # the whole outline, as before
    _, stretched_spread = placket_and_sleeves(make_garment(model, photo, "shirt"))
    assert sleeve_spread < 0.75 * stretched_spread


def test_torso_band_is_between_the_hem_corners():
    """The torso of a shirt with sleeves down its sides: the outline between the hem corners, with its
    underarms half the band's width below the neck (a sewn top's depth)."""
    mask = np.zeros((600, 600), np.uint8)
    cv2.rectangle(mask, (100, 50), (500, 550), 255, -1)
    landmarks = {"neck_l": (250, 50), "neck_r": (350, 50), "armpit_l": (100, 300), "armpit_r": (500, 120),
                 "underarm_l": (100, 300), "hem_l": (160, 550), "hem_r": (440, 550)}
    torso, colour, points = process._torso_only(SimpleNamespace(mask=mask, fabric=mask), landmarks)
    cols = np.flatnonzero(torso.any(axis=0))
    assert cols[0] == 160 and cols[-1] == 440 and (colour == torso).all()
    assert points["armpit_l"] == (160.0, 50 + 0.5 * 280) and points["armpit_r"] == (440.0, 50 + 0.5 * 280)
    assert not any(name.startswith("underarm") for name in points)


def test_wide_shallow_top_edge_has_no_neck_point_off_the_neckline():
    """A flat shirt whose whole top edge is one shallow dip: the dip's deepest point (left of centre) was
    kept as the neck's centre while the neck corners moved beside the centre, so the texture warp pulled
    a shoulder onto the cloth's centre front."""
    mask = np.zeros((500, 900), np.uint8)
    cv2.fillPoly(mask, [np.array([(60, 100), (200, 118), (330, 140), (420, 132), (560, 118), (840, 100), (840, 200),
                                  (600, 200), (600, 470), (300, 470), (300, 200), (60, 200)], np.int32)], 255)
    p = detect_landmarks(mask, "shirt")
    assert "neck" not in p or p["neck_l"][0] <= p["neck"][0] <= p["neck_r"][0]


def chambray_shirt_photo() -> tuple[np.ndarray, np.ndarray]:
    """(image, mask): a chambray shirt front with a denim placket, yoke and pocket flaps (about 30 %)."""
    img = np.full((800, 800, 3), (235, 235, 235), np.uint8)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(mask, (150, 80), (650, 720), 255, -1)
    weave(img, mask, CHAMBRAY, seed=2, grain=2)
    denim = np.zeros_like(mask)
    cv2.rectangle(denim, (375, 80), (425, 720), 255, -1)
    cv2.fillPoly(denim, [np.array([(150, 80), (650, 80), (650, 160), (400, 220), (150, 160)], np.int32)], 255)
    cv2.rectangle(denim, (200, 320), (320, 400), 255, -1)
    cv2.rectangle(denim, (480, 320), (600, 400), 255, -1)
    img[denim > 0] = DENIM
    return img, mask


def test_fabric_tile_is_the_main_cloth():
    """The back and the unseen sleeves repeat a tile of the shirt's fabric: it is taken from its main
    cloth, the larger colour group, clear of the denim trim."""
    img, mask = chambray_shirt_photo()
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    main_colour, main = _main_fabric(lab, mask)
    chambray_lab = cv2.cvtColor(np.uint8([[CHAMBRAY]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    assert np.linalg.norm(main_colour - chambray_lab) < 10
    assert 0.6 < main[mask > 0].mean() < 0.8
    patch, _ = fabric_patch(img, mask, size_frac=0.3, mirror=False)
    nearer_denim = (np.abs(patch.astype(int) - DENIM).sum(axis=2) < np.abs(patch.astype(int) - CHAMBRAY).sum(axis=2))
    assert nearer_denim.mean() < 0.05


def test_deepest_shadow_at_a_gaps_edge_is_not_fabric():
    """Floor showing through a gap is darkest at the gap's edges, too dark to tell by colour (it was printed
    on the shirt's side as a brown streak). A gap found by colour grows into the pixels next to it that
    are no garment colour; the garment itself stays."""
    from tryon.garment.segment import fabric_mask
    img = np.full((500, 400, 3), (90, 150, 200), np.uint8)                   # a wooden floor (BGR)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(mask, (60, 40), (340, 460), 255, -1)
    weave(img, mask, CHAMBRAY, seed=3)
    cv2.rectangle(img, (87, 197), (133, 263), (30, 45, 70), -1)               # deep shadow at the gap's edges ...
    cv2.rectangle(img, (90, 200), (130, 260), (72, 122, 165), -1)             # ... around floor in shadow
    fabric = fabric_mask(img, mask)
    assert (fabric[197:263, 87:133] == 0).all()
    assert (fabric[100:180, 160:300] > 0).all() and (fabric[300:440, 160:300] > 0).all()
