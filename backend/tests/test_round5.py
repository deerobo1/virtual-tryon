"""Outline editing, sideways photos, hanger hooks, puff and bell sleeves, a top keeping its shape over a bottom."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial import cKDTree

from tryon.api import app
from tryon.body_model import ShapeParams
from tryon.garment.classify import orientation_probe, rotate, upright_turns, vote_rotation
from tryon.garment.cut import cut_from_photo, sleeve_style
from tryon.garment.models import session
from tryon.garment.process import analyse_photo, garment_positions, make_garment
from tryon.garment.segment import remove_hanger, segment
from tryon.garment.shell import DEFAULT_CUTS, build_shell, surface_samples, triangle_normals
from tryon.measure import convex_hull_2d

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
needs_clip = pytest.mark.skipif(session("clip-vit-b32-vision-q.onnx") is None or orientation_probe() is None,
                                reason="run scripts/download_models.py")
AVERAGE_WOMAN = ShapeParams(0.0, {"weight": 0.4})


# ---------------------------------------------------------------- a top over a bottom keeps its shape
def test_kurta_keeps_its_shape_over_trousers(model):
    """The trousers fit inside the kurta as it hangs alone (nothing shows through, no boxy kurta),
    and below the kurta's hem they hang exactly as they would on their own."""
    photo = analyse_photo((SAMPLES / "tshirt_gym.jpg").read_bytes())
    kurta = make_garment(model, photo, "kurta")
    pants = make_garment(model, analyse_photo((SAMPLES / "pants_green.jpg").read_bytes()))
    palazzo = make_garment(model, analyse_photo((SAMPLES / "pants_green.jpg").read_bytes()), "palazzo")
    for bottom in (pants, palazzo):
        for body in (AVERAGE_WOMAN, ShapeParams(1.0, {"weight": 1.0, "belly": 0.8})):
            alone, _ = garment_positions(model, kurta, body)
            over, _ = garment_positions(model, kurta, body, under=[(bottom, None)])
            assert np.linalg.norm(over - alone, axis=1).max() < 0.02        # < 2 cm (was boxy: 9-15 cm)
            under, _ = garment_positions(model, bottom, body, over=[(kurta, None)])
            free, _ = garment_positions(model, bottom, body)
            hem = alone[kurta.shell.groups[0][0], 1].min()
            pts, nrm = surface_samples(over, triangle_normals(over, kurta.shell.triangles), kurta.shell.triangles,
                                       np.ones(kurta.shell.n, bool))
            d, k = cKDTree(pts).query(under)
            covered = (under[:, 1] > hem + 0.01) & (d < 0.02)
            assert (np.einsum("ij,ij->i", under - pts[k], nrm[k])[covered] < 0).all()   # nothing shows through
            below = free[:, 1] < hem - 0.15
            # below the hem it keeps its own drape, taken in by what the kurta's hem gathers (never wider)
            centre = free[below][:, [0, 2]].mean(axis=0)
            spread = lambda P: np.linalg.norm(P[below][:, [0, 2]] - centre, axis=1)  # noqa: E731
            assert (spread(under) <= spread(free) + 0.005).all()           # (smoothing moves a few mm)
            if bottom is pants:                                       # trousers barely need gathering (palazzos do)
                assert np.abs(under[below] - free[below]).max() < 0.015


def leg_radii(shell, P: np.ndarray, leg: np.ndarray, step: float = 0.03) -> np.ndarray:
    """Hull-area radius of a trouser leg's horizontal slices, top to bottom (metres), from points spread
    over its triangles (a slice of the vertices alone can catch only part of a ring)."""
    keep = np.zeros(shell.n, bool)
    keep[leg] = True
    pts, _ = surface_samples(P, triangle_normals(P, shell.triangles), shell.triangles, keep)
    out = []
    for y in np.arange(pts[:, 1].max() - step, pts[:, 1].min(), -step):
        hull = convex_hull_2d(pts[np.abs(pts[:, 1] - y) < step / 3][:, [0, 2]])
        x, z = hull[:, 0], hull[:, 1]
        out.append(np.sqrt(0.5 * abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))) / np.pi))
    return np.array(out)


@pytest.mark.parametrize("body", [AVERAGE_WOMAN, ShapeParams(1.0), ShapeParams(1.0, {"weight": 1.0, "belly": 0.8})])
def test_trouser_legs_do_not_trace_the_calves(model, body):
    """A trouser leg falls as a tube narrowing from the thigh (Cut.taper): from the knee down it never
    widens again (it used to follow the calf's bulge and the ankle's dip: swollen calves)."""
    pants = make_garment(model, analyse_photo((SAMPLES / "pants_green.jpg").read_bytes()))
    P, _ = garment_positions(model, pants, body)
    for leg, mode in pants.shell.groups:
        if mode != "leg":
            continue
        r = leg_radii(pants.shell, P, leg)
        lower = r[len(r) // 3:]                                      # knee to hem
        assert (lower - np.minimum.accumulate(lower)).max() < 0.005  # going down it never widens by > 5 mm
        assert lower.max() - lower.min() < 0.035                     # a gently tapering tube


# ---------------------------------------------------------------- sideways photos
def test_vote_combines_the_four_views():
    rng = np.random.default_rng(0)
    W, b = rng.normal(size=(8, 4)), np.zeros(4)
    # embeddings that the probe reads as "turned by j" for the view turned by j: W^T e = 5 * onehot(j)
    E_true = [np.linalg.lstsq(W.T, 5 * np.eye(4)[j], rcond=None)[0] for j in range(4)]
    for k in range(4):       # an upload turned by k: its view turned by j is really turned by k + j
        seen = np.array([E_true[(k + j) % 4] for j in range(4)])
        turns, conf = vote_rotation(seen, W, b, confidence=True)
        assert turns == (4 - k) % 4 and conf > 0.9


@needs_clip
@pytest.mark.parametrize("name", ["dress_floral.jpg", "skirt_denim.jpg"])
def test_sideways_photos_are_turned_upright(name):
    img = cv2.imread(str(SAMPLES / name))
    for k in (1, 3):
        turned = rotate(img, k)
        got = upright_turns(turned, segment(turned).mask)
        assert got is not None and got[0] == (4 - k) % 4
    photo = analyse_photo(cv2.imencode(".jpg", rotate(img, 1))[1].tobytes())
    assert photo.orientation in ("turned", "uncertain")
    if photo.orientation == "turned":
        assert photo.turned == 270 and photo.image.shape[:2] == img.shape[:2]


# ---------------------------------------------------------------- hangers
def test_hook_of_the_garments_own_colour_is_trimmed():
    img = np.full((600, 500, 3), 230, np.uint8)
    cloth = (60, 90, 160)
    cv2.fillPoly(img, [np.array([(170, 120), (330, 120), (420, 200), (380, 250), (340, 220), (340, 560),
                                 (160, 560), (160, 220), (120, 250), (80, 200)], np.int32)], cloth)
    cv2.line(img, (250, 30), (250, 120), cloth, 6)                       # a hook painted like the cloth
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[np.any(img != 230, axis=2)] = 255
    out, occluder = remove_hanger(img, mask, return_occluder=True)
    assert out[30:110, 240:260].max() == 0 and occluder[30:110, 245:255].any()
    assert (out[130:550, 170:330] > 0).mean() > 0.99


# ---------------------------------------------------------------- sleeves
def top(style: str) -> np.ndarray:
    img = np.full((800, 800, 3), (235, 235, 235), np.uint8)
    col = (90, 60, 200)
    cv2.fillPoly(img, [np.array([(330, 120), (470, 120), (540, 160), (545, 640), (255, 640), (260, 160)], np.int32)], col)
    cv2.ellipse(img, (400, 120), (55, 35), 0, 0, 180, (235, 235, 235), -1)
    for s in (-1, 1):
        if style == "puff":
            cv2.ellipse(img, (400 + s * 190, 230), (95, 90), s * 25, 0, 360, col, -1)
            cv2.ellipse(img, (400 + s * 255, 300), (35, 22), s * 35, 0, 360, col, -1)
        elif style == "bell":
            poly = [(400 + s * 138, 165), (400 + s * 142, 260), (400 + s * 190, 420), (400 + s * 170, 560),
                    (400 + s * 390, 470), (400 + s * 300, 330), (400 + s * 215, 160)]
            cv2.fillPoly(img, [np.array(poly, np.int32)], col)
        else:
            poly = [(400 + s * 135, 165), (400 + s * 145, 290), (400 + s * 260, 270), (400 + s * 220, 150)]
            cv2.fillPoly(img, [np.array(poly, np.int32)], col)
    return img


@pytest.mark.parametrize("style, kind", [("plain", "tshirt"), ("puff", "tshirt"), ("bell", "shirt")])
def test_sleeve_style_is_read_from_the_outline(model, style, kind):
    cut, _ = cut_from_photo(model, kind, segment(top(style), use_model=False).mask)
    assert sleeve_style(cut) == style
    if style != "plain":
        assert getattr(cut, style) > 0.3


def test_puff_and_bell_sleeves_widen_the_cloth(model):
    from dataclasses import replace
    V = model.vertices(AVERAGE_WOMAN)

    def sleeve_radius(cut):
        shell = build_shell(model, cut)
        G = shell.place(model, V)
        S = model.joint(V, "upperarm01.L____head")
        W = model.joint(V, "wrist.L____head")
        axis = (W - S) / np.linalg.norm(W - S)
        idx = np.flatnonzero((shell.sleeve_w > 0.9) & (np.sign(G[:, 0]) == np.sign(S[0])))
        d = G[idx] - S
        r = np.linalg.norm(d - np.outer(d @ axis, axis), axis=1)
        t = shell.sleeve_t[idx]
        return r[(t > 0.4) & (t < 0.6)].mean(), r[t > 0.85].mean()

    base = replace(DEFAULT_CUTS["shirt"], sleeve=0.7)
    mid0, cuff0 = sleeve_radius(base)
    mid_p, cuff_p = sleeve_radius(replace(base, puff=1.0))
    mid_b, cuff_b = sleeve_radius(replace(base, bell=1.0))
    assert mid_p > 1.6 * mid0 and cuff_p < 1.3 * cuff0         # a puff: wide halfway, gathered at the cuff
    assert cuff_b > 2.0 * cuff0 and cuff_b > 1.5 * mid_b       # a bell: widest at the cuff


# ---------------------------------------------------------------- the outline endpoint
def test_outline_can_be_edited_and_turned():
    with TestClient(app) as client:
        photo = (SAMPLES / "tshirt_gym.jpg").read_bytes()
        info = client.post("/api/garment", files={"file": ("t.jpg", photo, "image/jpeg")}, data={"kind": "tshirt"}).json()
        assert {"source.jpg", "mask.png"} <= set(info["files"]) and info["outline"] == "auto"
        mask = cv2.imdecode(np.frombuffer(client.get(info["files"]["mask.png"]).content, np.uint8), cv2.IMREAD_GRAYSCALE)
        source = cv2.imdecode(np.frombuffer(client.get(info["files"]["source.jpg"]).content, np.uint8), cv2.IMREAD_COLOR)
        assert mask.shape == source.shape[:2]

        cut_off = mask.copy()
        rows = np.flatnonzero(mask.any(axis=1))
        cut_off[rows[-1] - (rows[-1] - rows[0]) // 4:] = 0                     # erase the bottom quarter
        png = cv2.imencode(".png", cut_off)[1].tobytes()
        edited = client.post(f"/api/garment/{info['id']}/outline", files={"mask": ("m.png", png, "image/png")}).json()
        assert edited["outline"] == "edited" and edited["version"] == info["version"] + 1
        assert edited["kind"] == "tshirt" and edited["cut"]["top_hem"] < info["cut"]["top_hem"]   # a shorter top

        turned = client.post(f"/api/garment/{info['id']}/outline", data={"turns": "1"}).json()
        assert turned["turned"] == (info["turned"] + 90) % 360 and turned["photo_size"] == info["photo_size"][::-1]

        bad = client.post(f"/api/garment/{info['id']}/outline", files={"mask": ("m.png", b"nope", "image/png")})
        assert bad.status_code == 422
        wrong_size = cv2.imencode(".png", np.full((10, 10), 255, np.uint8))[1].tobytes()
        assert client.post(f"/api/garment/{info['id']}/outline",
                           files={"mask": ("m.png", wrong_size, "image/png")}).status_code == 422
