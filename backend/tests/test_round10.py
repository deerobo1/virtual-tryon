"""Fixes from the second field test: dropped-shoulder tees, straight singlets ballooning at the waist,
a gown's bodice sticking out over its skirt."""

import cv2
import numpy as np
import pytest

from tryon.body_model import ShapeParams
from tryon.garment import process
from tryon.garment.cut import cut_from_photo, sleeve_style
from tryon.garment.landmarks import detect_landmarks
from tryon.garment.process import analyse_photo, make_garment


def photo(outline, size=(800, 800), dips=()) -> bytes:
    img = np.full((*size, 3), (235, 235, 235), np.uint8)
    cv2.fillPoly(img, [np.array(outline, np.int32)], (60, 90, 170))
    for centre, axes in dips:                                                  # necklines
        cv2.ellipse(img, centre, axes, 0, 0, 180, (235, 235, 235), -1)
    return cv2.imencode(".png", img)[1].tobytes()


def mask_of(png: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    return ((img != 235).any(axis=2) * 255).astype(np.uint8)


# An oversized tee (proportions of the field-test photo): the shoulder line runs straight from the neck
# to the cuff, the sleeve's seam (and the visible underarm) sits far down the arm, 0.8 x the width below
# the neck.
DROPPED_TEE = photo([(340, 100), (460, 100), (750, 340), (705, 400), (600, 420), (600, 688), (200, 688),
                     (200, 420), (95, 400), (50, 340)], dips=[((400, 100), (60, 25))])


def test_dropped_shoulders_put_the_underarm_below_the_neck():
    p = detect_landmarks(mask_of(DROPPED_TEE), "tshirt")
    width = p["armpit_r"][0] - p["armpit_l"][0]
    for s in "lr":
        assert abs(p[f"armpit_{s}"][1] - (100 + 0.5 * width)) < 25           # the body's underarm
        assert abs(p[f"underarm_{s}"][1] - 420) < 15                          # where the sleeve meets it


def test_dropped_shoulder_tee_keeps_its_length_and_plain_sleeves(model):
    cut, _ = cut_from_photo(model, "tshirt", mask_of(DROPPED_TEE))
    assert cut.top_hem > 0.45                                                 # read 0.3 (cropped) before
    assert sleeve_style(cut) == "plain" and cut.sleeve > 0.25


# A straight singlet: the same width from the armholes to the hem.
SINGLET = photo([(300, 60), (340, 60), (360, 120), (440, 120), (460, 60), (500, 60), (520, 200), (540, 230),
                 (540, 700), (260, 700), (260, 230), (280, 200)])


def front_profile_error(model, png: bytes, kind: str) -> float:
    g = make_garment(model, analyse_photo(png), kind)
    want = process._width_ratios(g.photo.mask, g.landmarks, kind)
    got = process._width_ratios(g.panel.mask, g.panel.landmarks, kind)
    return float(np.abs(got[1:-1] / want[1:-1] - 1).max())


# A flared skirt laid flat.
FLARED_SKIRT = photo([(300, 80), (500, 80), (515, 130), (600, 400), (700, 720), (100, 720), (200, 400), (285, 130)])


def test_reshaped_cloth_is_measured_again(model, monkeypatch):
    """Widened cloth also hangs (Shell.drape), so one ratio misses the photo's widths. Measuring the
    reshaped cloth again and correcting it brings the front view closer to the photo's outline."""
    again = front_profile_error(model, FLARED_SKIRT, "skirt")
    monkeypatch.setattr(process, "PROFILE_STEPS", 1)
    monkeypatch.setattr(process, "PROFILE_DAMPING", 1.0)
    assert again < 0.03 and again < 0.7 * front_profile_error(model, FLARED_SKIRT, "skirt")


# the viewer's default male body (178 cm, 80 kg)
MALE_BODY = ShapeParams(1.0, {"trapezoid": 0.5, "height": 0.0511, "weight": 0.7773, "bust": 0.1031, "waist": 0.0586,
                              "belly": 0.0078, "hips": -0.0903, "shoulders": -0.2539, "leg_length": 0.0684})


def waist_excess(model, g, body) -> tuple[float, float]:
    """How much wider and deeper than the body the cloth is at the natural waist (decimetres)."""
    from tryon.garment.shell import ARM_BONES
    G, _ = process.garment_positions(model, g, body, "L")
    G = G / process.DM_TO_M
    V = model.vertices(body)
    skin = V[: model.n_body][model.bone_weight(ARM_BONES)[: model.n_body] < 0.5]
    y0 = V[model.landmarks["waist"], 1]
    cloth, near = G[np.abs(G[:, 1] - y0) < 0.2], skin[np.abs(skin[:, 1] - y0) < 0.2]
    return float(np.ptp(cloth[:, 0]) - np.ptp(near[:, 0])), float(np.ptp(cloth[:, 2]) - np.ptp(near[:, 2]))


def test_singlet_clings_instead_of_making_a_box(model, monkeypatch):
    """A singlet is knit: laid flat it is straight, worn it clings. Widened to the flat photo's straight
    outline and hanging from the chest, it was a box on a man (13 cm wider, 9 cm deeper than his waist)
    and ballooned at a woman's belly. It now follows the torso, with its ease."""
    from dataclasses import replace

    from tryon.garment import shell
    wider, deeper = waist_excess(model, make_garment(model, analyse_photo(SINGLET), "tanktop"), MALE_BODY)
    assert wider < 0.7 and deeper < 0.6
    monkeypatch.setattr(process, "PROFILE_RANGE_KIND", {})                    # the earlier singlet
    monkeypatch.setattr(shell, "CLINGS", ())
    monkeypatch.setitem(shell.DEFAULT_CUTS, "tanktop", replace(shell.DEFAULT_CUTS["tanktop"], looseness=0.4))
    wider, deeper = waist_excess(model, make_garment(model, analyse_photo(SINGLET), "tanktop"), MALE_BODY)
    assert wider > 1.0


# A strapless gown: fitted bodice, a bell from the waist.
GOWN = photo([(330, 60), (470, 60), (465, 200), (455, 260), (700, 760), (100, 760), (345, 260), (335, 200)])


def test_gown_bodice_stays_inside_its_skirt(model):
    g = make_garment(model, analyse_photo(GOWN), "dress")
    G = g.shell.place(model, model.vertices(ShapeParams(0.5)))
    groups = dict((mode, idx) for idx, mode in g.shell.groups)
    skirt, bodice = groups["skirt"], groups["torso"]
    top = G[skirt, 1].max()
    cx = G[skirt, 0].mean()
    over = bodice[G[bodice, 1] < top - 0.2]                                   # bodice hidden under the skirt
    under = skirt[(G[skirt, 1] > top - 0.6)]
    assert np.abs(G[over, 0] - cx).max() <= np.abs(G[under, 0] - cx).max() + 0.05


# the viewer's default body (165 cm, 62 kg), where the gourd showed
VIEWER_BODY = ShapeParams(0.0, {"pear": 0.5, "height": -0.0194, "weight": 0.5642, "bust": 0.1856, "waist": 0.4653,
                                "belly": 0.0868, "hips": -0.4557, "shoulders": 0.2284, "leg_length": 0.3647})


def skirt_depth_dip(model, g) -> float:
    """How much the skirt's front-to-back depth shrinks below its deepest slice so far (decimetres)."""
    G, _ = process.garment_positions(model, g, VIEWER_BODY, "L")
    G = G / process.DM_TO_M                                                   # metres -> decimetres
    skirt = dict((mode, idx) for idx, mode in g.shell.groups)["skirt"]
    y, z = G[skirt, 1], G[skirt, 2]
    bands = [(y <= y0) & (y > y0 - 0.5) for y0 in np.arange(y.max(), y.min() + 0.5, -0.5)]     # 5 cm slices
    depths = np.array([np.ptp(z[b]) for b in bands if b.sum() >= 6])
    return float(max(np.maximum.accumulate(depths) - depths))


def test_gown_skirt_is_a_bell_from_the_side(model, monkeypatch):
    """The skirt's photo scale is applied before it hangs: scaled after, the widened hips stuck out
    over the cloth below them (a gourd in side view)."""
    g = make_garment(model, analyse_photo(GOWN), "dress")
    assert skirt_depth_dip(model, g) < 0.15
    from tryon.garment import shell
    drape = shell.Shell._drape
    monkeypatch.setattr(shell.Shell, "_drape", lambda self, *a, scale_first=False, **kw: drape(self, *a, **kw))
    monkeypatch.setattr(process, "SKIRT_FLARE_STEP", 0.2)                     # the dome and depth of the time
    monkeypatch.setattr(shell, "SKIRT_DEPTH", 1.0)
    g = make_garment(model, analyse_photo(GOWN), "dress")
    assert skirt_depth_dip(model, g) > 0.2                                    # the old order: a 3 cm pinch


def test_long_top_has_a_level_hem(model):
    """A t-shirt reaching nearly to the crotch ends level all round, not cut up the sides where the
    thigh bones take over (a bodysuit's leg opening: the hem's height varied by 9 cm)."""
    from dataclasses import replace

    from tryon.garment.shell import DEFAULT_CUTS, build_shell
    V = model.vertices(ShapeParams(0.0, {"weight": 0.4}))
    shell = build_shell(model, replace(DEFAULT_CUTS["tshirt"], top_hem=0.9))
    G = shell.place(model, V)
    hem = shell.boundary & (G[:, 1] < V[model.landmarks["navel"], 1])
    assert np.ptp(G[hem, 1]) < 0.3                                            # within 3 cm


# A ball gown whose skirt domes out below the waist and then falls nearly straight (like the field-test gown).
DOMED_GOWN = photo([(330, 60), (470, 60), (465, 200), (455, 260), (530, 330), (560, 450), (580, 760), (220, 760),
                    (240, 450), (270, 330), (345, 260), (335, 200)])


def skirt_back_growth(model, g) -> float:
    """The least the skirt's back moves outwards over any 20 cm of drop below its top 15 cm (decimetres)."""
    G, _ = process.garment_positions(model, g, VIEWER_BODY, "L")
    G = G / process.DM_TO_M
    skirt = dict((mode, idx) for idx, mode in g.shell.groups)["skirt"]
    y, z = G[skirt, 1], G[skirt, 2]                                            # +z is the front

    def back(y0):
        b = (y <= y0) & (y > y0 - 0.5)
        return -z[b].min() if b.sum() >= 6 else np.nan
    return float(np.nanmin([back(y0 - 2.0) - back(y0) for y0 in np.arange(y.max() - 1.5, y.min() + 2.5, -0.5)]))


def test_gown_back_keeps_flaring_below_the_seat(model):
    """No bustle: widened at the hips, a skirt hung straight down from the seat (a column at the back
    under a bump), while the front kept flaring. It now keeps flaring as it falls. (The drape of the
    time can no longer be restored through settings, so there is no before-and-after here.)"""
    g = make_garment(model, analyse_photo(DOMED_GOWN), "dress")
    assert skirt_back_growth(model, g) > 0.15                                 # > 1.5 cm per 20 cm


def front_back_flare(model, g) -> tuple[float, float]:
    """How far the skirt's front and back move out over its top 25 cm (decimetres)."""
    G, _ = process.garment_positions(model, g, VIEWER_BODY, "L")
    G = G / process.DM_TO_M
    skirt = dict((mode, idx) for idx, mode in g.shell.groups)["skirt"]
    y, z = G[skirt, 1], G[skirt, 2]

    def extents(y0):
        b = (y <= y0) & (y > y0 - 0.5)
        return np.array([z[b].max(), -z[b].min()])
    return tuple(extents(y.max() - 2.5) - extents(y.max()))


def test_gown_skirt_hangs_centred_under_the_waist(model, monkeypatch):
    """Widened along the body's own line (the waist in front of the seat), the back flared much more
    than the front over the skirt's top 25 cm: a bulge at the back of the hips. Hung under the waist as
    far as it flares, front and back flare alike (neither by more than 1.4x the other)."""
    from tryon.garment import shell
    g = make_garment(model, analyse_photo(DOMED_GOWN), "dress")
    front, back = front_back_flare(model, g)
    assert 1 / 1.4 < back / front < 1.2
    monkeypatch.setattr(shell, "ROUND_FULL", 1e9)                             # not centred
    front, back = front_back_flare(model, g)
    assert back / front > 1.4


def test_gown_gains_less_depth_than_width(model, monkeypatch):
    """The photo shows a skirt's width only. Widened as much front and back as at the sides, the gown
    looked inflated around the hips and seat from the side; now it gains about half as much depth."""
    from tryon.garment import shell

    def growth(g):
        G, _ = process.garment_positions(model, g, VIEWER_BODY, "L")
        G = G / process.DM_TO_M
        skirt = dict((mode, idx) for idx, mode in g.shell.groups)["skirt"]
        y, x, z = G[skirt, 1], G[skirt, 0], G[skirt, 2]

        def extents(y0):
            b = (y <= y0) & (y > y0 - 0.5)
            return np.array([np.ptp(x[b]), np.ptp(z[b])])
        return extents(y.max() - 2.5) - extents(y.max())       # (width, depth) gained over its top 25 cm
    g = make_garment(model, analyse_photo(DOMED_GOWN), "dress")
    width, depth = growth(g)
    assert depth < 0.65 * width
    monkeypatch.setattr(shell, "SKIRT_DEPTH", 1.0)
    width, depth = growth(g)
    assert depth > 0.7 * width


# Trousers laid flat: a waistband, two legs.
TROUSERS = photo([(250, 60), (550, 60), (580, 740), (440, 740), (400, 330), (360, 740), (220, 740)])


def crotch_gap(model, g, under) -> float:
    """How far the cloth stands in front of the body at the crotch (decimetres): the most, over the
    crotch and 2 cm above it, within 3 cm of the midline."""
    G, _ = process.garment_positions(model, g, VIEWER_BODY, "L", under)
    G = G / process.DM_TO_M
    V = model.vertices(VIEWER_BODY)
    c, skin = V[model.landmarks["crotch"]], V[: model.n_body]
    gaps = []
    for dy in (0.0, 0.2):
        cloth = (np.abs(G[:, 1] - c[1] - dy) < 0.1) & (np.abs(G[:, 0] - c[0]) < 0.3)
        body = (np.abs(skin[:, 1] - c[1] - dy) < 0.1) & (np.abs(skin[:, 0] - c[0]) < 0.3)
        gaps.append(G[cloth, 2].max() - skin[body, 2].max())
    return float(max(gaps))


def test_trousers_follow_the_body_into_the_crotch(model, monkeypatch):
    """Spanned from thigh to thigh, hung from the belly and pushed out to the hull of the briefs under
    them, trousers stood 5-7 cm in front of a woman's crotch: a pouch like male anatomy. In front, just
    above the crotch, they now follow the body, and clear the outline of what is under them."""
    from tryon.garment import shell
    briefs = process.plain_garment(model, "briefs", (60, 60, 70))
    g = make_garment(model, analyse_photo(TROUSERS), "pants")
    assert crotch_gap(model, g, []) < 0.3
    assert crotch_gap(model, g, [(briefs, None)]) < 0.35                       # over briefs, as in the viewer
    monkeypatch.setattr(shell, "CROTCH_FADE_DM", 1e-6)                         # the earlier drape and layering
    monkeypatch.setattr(shell, "OUTLINE_GAP", 0.0)
    assert crotch_gap(model, g, [(briefs, None)]) > 0.45


# A shirt laid flat with both sleeves folded over its front: its outline is the body only.
FOLDED_SHIRT = photo([(330, 70), (470, 70), (560, 110), (590, 160), (585, 700), (215, 700), (210, 160), (240, 110)],
                     dips=[((400, 70), (60, 28))])


def test_shirt_with_folded_sleeves_keeps_long_plain_sleeves(model, monkeypatch):
    """Sleeves folded over the front leave the outline without sleeves. Read from it, a chambray shirt
    got short puff sleeves and its folded sleeves were textured onto the body. Sleeves the outline does
    not show now keep the kind's own (a shirt's long ones), plain, and are not mapped from the photo."""
    from tryon.garment import cut as cut_module
    cut, landmarks = cut_from_photo(model, "shirt", mask_of(FOLDED_SHIRT))
    assert cut.sleeve > 0.8 and sleeve_style(cut) == "plain"
    assert "sleeve_l" not in landmarks and "sleeve_r" not in landmarks
    monkeypatch.setattr(cut_module, "UNSEEN_SLEEVE", 0.0)                     # read from the outline, as before
    monkeypatch.setitem(cut_module.PLAUSIBLE, ("shirt", "sleeve"), (-np.inf, np.inf))
    cut, _ = cut_from_photo(model, "shirt", mask_of(FOLDED_SHIRT))
    assert cut.sleeve < 0.3


def standout_below_the_waist(model, g) -> float:
    """How far the cloth stands out beyond the body at each side, on average 5-15 cm below the waist (cm)."""
    from tryon.garment.shell import ARM_BONES
    G, _ = process.garment_positions(model, g, VIEWER_BODY, "L")
    G = G / process.DM_TO_M
    V = model.vertices(VIEWER_BODY)
    skin = V[: model.n_body][model.bone_weight(ARM_BONES)[: model.n_body] < 0.5]
    waist_y = V[model.landmarks["waist"], 1]
    out = []
    for drop in (0.5, 1.0, 1.5):
        y0 = waist_y - drop
        cloth, near = G[np.abs(G[:, 1] - y0) < 0.25], skin[np.abs(skin[:, 1] - y0) < 0.25]
        out.append((np.ptp(cloth[:, 0]) - np.ptp(near[:, 0])) / 2 * 10)
    return float(np.mean(out))


def test_gown_hangs_close_below_the_waist(model, monkeypatch):
    """A gown photographed on a dress form often has a petticoat dome under the waist. Copied (the
    skirt's scale growing 0.2 per profile sample), it looked inflated on a body around the hips and
    seat. Its skirt now flares like fabric hanging on its own, an A-line to the photo's full hem."""
    for png in (DOMED_GOWN, GOWN):
        assert standout_below_the_waist(model, make_garment(model, analyse_photo(png), "dress")) < 13
    monkeypatch.setattr(process, "SKIRT_FLARE_STEP", 0.2)
    assert standout_below_the_waist(model, make_garment(model, analyse_photo(DOMED_GOWN), "dress")) > 14


def test_backdrop_in_shadow_is_not_fabric():
    """A gap between a folded sleeve and the body shows the floor in shadow, darker than the floor around
    the garment. On a coloured backdrop (wood) the shadow keeps its hue and is not fabric; on a white one
    a grey patch is kept (a shadow there is grey, like pale details of a print)."""
    from tryon.garment.segment import fabric_mask
    for backdrop, gap, kept in (((90, 150, 200), (72, 122, 165), False),     # wood (BGR) and its shadow
                                ((250, 250, 250), (190, 190, 190), True)):   # white and a grey patch
        img = np.full((500, 400, 3), backdrop, np.uint8)
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.rectangle(mask, (60, 40), (340, 460), 255, -1)
        img[mask > 0] = (170, 110, 60)                                        # blue chambray (BGR)
        cv2.rectangle(img, (90, 200), (130, 260), gap, -1)                    # the gap, inside the outline
        fabric = fabric_mask(img, mask)
        assert (fabric[205:255, 95:125] > 0).mean() == (1.0 if kept else 0.0)
        assert (fabric[100:180, 160:300] > 0).all()                           # the garment itself stays
