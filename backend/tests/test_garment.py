from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_export_api import parse_glb

from tryon.api import app
from tryon.body_model import ShapeParams, vertex_normals
from tryon.garment.cut import GRIDS, calibration, cut_from_photo
from tryon.garment.landmarks import detect_landmarks
from tryon.garment.models import session
from tryon.garment.segment import clean_mask, load_image, remove_stand, segment
from tryon.garment.process import analyse_photo, make_garment, plain_garment
from tryon.garment.shell import BODY, DEFAULT_CUTS, KINDS, UNDERWEAR, build_shell, clip_mesh, hull_radius, poke_through
from tryon.garment.texture import ThinPlateSpline, fit_affine, normal_map, pull_push

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
needs_u2net = pytest.mark.skipif(session("u2net.onnx") is None, reason="run scripts/download_models.py")
BODIES = {
    "average woman": ShapeParams(0.0),
    "heavy woman": ShapeParams(0.0, {"weight": 1.0, "belly": 0.5, "hips": 0.6, "cup": 0.8}),
    "thin short woman": ShapeParams(0.0, {"weight": -0.8, "height": -0.6}),
    "tall muscular man": ShapeParams(1.0, {"height": 0.8, "muscle": 0.6}),
    "heavy man": ShapeParams(1.0, {"weight": 1.0, "belly": 0.8}),
}


# ---------------------------------------------------------------- geometry
def test_clip_mesh_cuts_along_the_iso_line():
    # unit square, 10 x 10 grid of quads split into triangles; keep x < 0.37
    n = 11
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    V = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(n * n)])
    q = np.array([[i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j] for i in range(n - 1) for j in range(n - 1)])
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    vdefs, out, on_cut = clip_mesh(tris, V[:, 0] - 0.37)
    a, b, t = vdefs[:, 0].astype(int), vdefs[:, 1].astype(int), vdefs[:, 2]
    P = (1 - t)[:, None] * V[a] + t[:, None] * V[b]
    assert P[:, 0].max() <= 0.37 + 1e-9
    assert np.allclose(P[on_cut, 0], 0.37)
    e = P[out]
    area = 0.5 * np.abs(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0])[:, 2]).sum()
    assert np.isclose(area, 0.37)                                  # exact: the cut is a straight line


def test_hull_radius_of_a_square():
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)       # CCW
    d = np.array([[1, 0], [0, 1], [np.sqrt(0.5), np.sqrt(0.5)]])
    assert np.allclose(hull_radius(square, np.zeros(2), d), [1, 1, np.sqrt(2)])


@pytest.mark.parametrize("kind", KINDS + UNDERWEAR)
def test_shells_are_valid(model, kind):
    shell = build_shell(model, DEFAULT_CUTS[kind])
    assert np.allclose(np.asarray(shell.A.sum(axis=1)).ravel(), 1.0)        # affine combinations
    assert shell.triangles.min() >= 0 and shell.triangles.max() < shell.n
    assert shell.boundary.any() and not shell.boundary.all()
    if kind != "skirt":                                    # a skirt is all skirt piece
        assert shell.covered.sum() > 150 and (shell.part == BODY).any()


def test_trousers_drape_each_leg_on_its_own(model):
    shell = build_shell(model, DEFAULT_CUTS["pants"])
    modes = [mode for _, mode in shell.groups]
    assert modes == ["hips", "leg", "leg"]
    G = shell.place(model, model.vertices(ShapeParams(0.0)))
    a, b = (G[idx] for idx, mode in shell.groups if mode == "leg")
    knee = (G[:, 1].min() + 2.0, G[:, 1].min() + 3.5)                     # 20-35 cm above the hem
    a, b = (leg[(leg[:, 1] > knee[0]) & (leg[:, 1] < knee[1])] for leg in (a, b))
    left, right = (a, b) if a[:, 0].mean() < b[:, 0].mean() else (b, a)
    assert left[:, 0].max() < right[:, 0].min()                            # a gap: no web between the legs
    assert G[:, 1].min() < 0.3 * (G[:, 1].max() - G[:, 1].min()) + G[:, 1].min()               # reaches the ankles


@pytest.mark.parametrize("kind", KINDS + UNDERWEAR)
def test_no_skin_pokes_through_on_any_body(model, kind):
    """Phase 3's "done when": no skin poking through, on several body sizes."""
    shell = build_shell(model, DEFAULT_CUTS[kind])
    for name, params in BODIES.items():
        V = model.vertices(params)
        G = shell.place(model, V)
        skin_n = vertex_normals(V, model.groups["body"].faces)[: model.n_body]
        poking = poke_through(shell, G, V[: model.n_body], skin_n)[0]
        assert len(poking) == 0, f"{kind} on {name}: {len(poking)} skin vertices in front of the cloth"
        if shell.covered.any():                     # skirts are not cut from the skin; palazzos are wide
            own = shell.own[shell.covered]
            gap = np.linalg.norm(G[own] - V[: model.n_body][shell.covered], axis=1)
            assert np.median(gap) < {"palazzo": 1.2}.get(kind, 0.6), f"{kind} on {name}: cloth floats {np.median(gap) * 10:.1f} cm off the skin"


def test_shell_follows_the_body(model):
    shell = build_shell(model, DEFAULT_CUTS["tshirt"])
    small = shell.place(model, model.vertices(BODIES["thin short woman"]))
    big = shell.place(model, model.vertices(BODIES["heavy man"]))
    assert np.ptp(big[:, 0]) > np.ptp(small[:, 0]) * 1.15 and np.ptp(big[:, 1]) > np.ptp(small[:, 1])


# ---------------------------------------------------------------- texture maths
def test_thin_plate_spline_interpolates_and_reproduces_affine_maps():
    rng = np.random.default_rng(0)
    c = rng.uniform(0, 1, (12, 2))
    target = rng.uniform(0, 1, (12, 2))
    assert np.allclose(ThinPlateSpline(c, target, smoothing=0)(c), target, atol=1e-8)
    M = np.array([[1.2, 0.3, 0.1], [-0.2, 0.9, 0.4]])
    affine = c @ M[:, :2].T + M[:, 2]
    p = rng.uniform(0, 1, (50, 2))
    assert np.allclose(ThinPlateSpline(c, affine, smoothing=0)(p), p @ M[:, :2].T + M[:, 2], atol=1e-8)
    assert np.allclose(fit_affine(c, affine), M)


def test_pull_push_fills_holes_with_nearby_colours():
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, :32] = (200, 0, 0)
    img[:, 32:] = (0, 0, 200)
    valid = np.full((64, 64), 255, np.uint8)
    valid[20:44, 20:44] = 0
    out = pull_push(img, valid)
    assert np.array_equal(out[valid > 0], img[valid > 0])                  # valid pixels untouched
    assert out[32, 22, 0] > out[32, 22, 2] and out[32, 41, 2] > out[32, 41, 0]   # each side extends its colour


def test_normal_map_of_a_ramp_tilts_against_the_slope():
    ramp = np.tile(np.linspace(0, 255, 64, dtype=np.float32), (64, 1))
    ramp = (ramp + 40 * np.sin(np.arange(64) / 2)).clip(0, 255).astype(np.uint8)
    n = normal_map(cv2.cvtColor(ramp, cv2.COLOR_GRAY2BGR))[..., ::-1].astype(float) / 127.5 - 1
    assert np.allclose(np.linalg.norm(n, axis=2), 1, atol=0.03)
    assert (n[..., 2] > 0).all()


# ---------------------------------------------------------------- CV on synthetic photos
def tshirt_mask() -> np.ndarray:
    outline = np.array([(240, 100), (300, 130), (360, 100), (430, 120), (540, 200), (500, 260), (420, 220),
                        (420, 520), (180, 520), (180, 220), (100, 260), (60, 200), (170, 120)], np.int32)
    mask = np.zeros((600, 600), np.uint8)
    cv2.fillPoly(mask, [outline], 255)
    return mask


def test_tshirt_landmarks_on_a_synthetic_outline():
    p = detect_landmarks(tshirt_mask(), "tshirt")
    expect = {"neck_l": (240, 100), "neck_r": (360, 100), "armpit_l": (180, 220), "armpit_r": (420, 220),
              "hem_l": (180, 520), "hem_r": (420, 520)}
    for name, (x, y) in expect.items():
        assert np.hypot(p[name][0] - x, p[name][1] - y) < 12, (name, p[name])
    assert p["sleeve_l"][0] < 110 and p["sleeve_r"][0] > 490


def test_skirt_landmarks_on_a_trapezoid():
    mask = np.zeros((500, 500), np.uint8)
    cv2.fillPoly(mask, [np.array([(180, 60), (320, 60), (400, 440), (100, 440)], np.int32)], 255)
    p = detect_landmarks(mask, "skirt")
    for name, (x, y) in {"top_l": (180, 60), "top_r": (320, 60), "hem_l": (100, 440), "hem_r": (400, 440)}.items():
        assert np.hypot(p[name][0] - x, p[name][1] - y) < 6, (name, p[name])


def test_border_segmentation_and_stand_removal():
    mask = tshirt_mask()
    img = np.full((600, 600, 3), (200, 205, 210), np.uint8)
    img[mask > 0] = (40, 60, 180)                                         # a red shirt on grey
    seg = segment(img, use_model=False)
    iou = ((seg.mask > 0) & (mask > 0)).sum() / ((seg.mask > 0) | (mask > 0)).sum()
    assert seg.method == "border" and iou > 0.97

    with_stand = mask.copy()
    with_stand[520:600, 240:360] = 255                                    # a dress form below the hem
    img[520:600, 240:360] = (20, 20, 20)
    cleaned = remove_stand(img, clean_mask(with_stand.astype(np.float32) / 255))
    assert not cleaned[560:, :].any() and cleaned[300, 300] == 255


def test_cut_calibration_is_monotonic(model):
    for kind, param in (("tshirt", "sleeve"), ("tshirt", "top_hem"), ("skirt", "skirt_length"), ("dress", "flare")):
        values, ratios = calibration(model, DEFAULT_CUTS[kind], param)
        assert len(values) >= len(GRIDS[param]) - 1
        assert np.all(np.diff(values) > 0), f"{kind}/{param}: the measured ratio does not grow with the parameter"


def test_cut_from_a_synthetic_tshirt(model):
    cut, landmarks = cut_from_photo(model, "tshirt", tshirt_mask())
    assert cut.kind == "tshirt" and 0.12 <= cut.sleeve <= 0.95 and 0.3 <= cut.top_hem <= 0.92
    assert {"neck_l", "armpit_r", "hem_l", "sleeve_r"} <= set(landmarks)


@needs_u2net
def test_u2net_agrees_with_classical_segmentation_on_plain_backgrounds():
    for name in ("dress_striped.jpg", "dress_floral.jpg", "blouse_yellow.jpg"):
        img = load_image((SAMPLES / name).read_bytes())
        ai, classic = segment(img).mask > 0, segment(img, use_model=False).mask > 0
        assert (ai & classic).sum() / (ai | classic).sum() > 0.9, name


# ---------------------------------------------------------------- API
def test_garment_endpoints():
    with TestClient(app) as client:
        samples = client.get("/api/samples").json()["samples"]
        assert len(samples) == 7 and client.get(samples[0]["url"]).status_code == 200
        assert client.get("/api/samples/..%2Fbody_model.npz").status_code == 404

        photo = (SAMPLES / "dress_striped.jpg").read_bytes()
        r = client.post("/api/garment", files={"file": ("dress.jpg", photo, "image/jpeg")}, data={"kind": "dress"})
        assert r.status_code == 200, r.text
        info = r.json()
        assert info["kind"] == "dress" and info["kind_source"] == "user" and info["cut"]["sleeve"] > 0
        for url in info["files"].values():
            assert client.get(url).status_code == 200

        gltf, _ = parse_glb(client.get(info["model"]).content)
        prim = gltf["meshes"][0]["primitives"][0]
        assert {"_FRONT", "_REST", "_RESTNORMAL", "TEXCOORD_0"} <= set(prim["attributes"])
        assert len(prim["targets"]) == 72

        body = client.post(f"/api/garment/{info['id']}/fit", json={"sex": 0.0, "params": {"weight": 0.4}})
        P = np.frombuffer(body.content, "<f4").reshape(-1, 3)
        assert len(P) == info["vertices"] and np.isfinite(P).all()

        recut = client.post(f"/api/garment/{info['id']}/cut", json={"skirt_length": 0.3, "neckline": "v"}).json()
        assert recut["version"] == 2 and recut["cut"]["skirt_length"] == 0.3 and recut["cut"]["neckline"] == "v"
        assert recut["cut"]["sleeve"] == info["cut"]["sleeve"]                 # untouched values are kept

        assert client.get("/api/garment/nope/model.glb").status_code == 404
        bad = client.post("/api/garment", files={"file": ("x.txt", b"not an image", "text/plain")})
        assert bad.status_code == 422


# ---------------------------------------------------------------- silhouettes, more garments, underwear
def peplum_photo() -> bytes:
    """A short-sleeved top, fitted at the waist, flaring below it."""
    outline = np.array([(240, 90), (300, 115), (360, 90), (430, 110), (540, 190), (505, 250), (425, 215),
                        (398, 340), (395, 370), (485, 470), (115, 470), (205, 370), (202, 340), (175, 215),
                        (95, 250), (60, 190), (170, 110)], np.int32)
    img = np.full((600, 600, 3), (200, 200, 200), np.uint8)
    cv2.fillPoly(img, [outline], (200, 140, 80))
    return cv2.imencode(".png", img)[1].tobytes()


def test_peplum_underarm_is_the_corner_not_the_waist_notch():
    mask = np.zeros((600, 600), np.uint8)
    img = cv2.imdecode(np.frombuffer(peplum_photo(), np.uint8), cv2.IMREAD_COLOR)
    mask[(img != 200).any(axis=2)] = 255
    p = detect_landmarks(mask, "tshirt")
    assert abs(p["armpit_l"][1] - 215) < 20 and abs(p["armpit_r"][1] - 215) < 20


def test_silhouette_profile_flares_a_peplum(model):
    g = make_garment(model, analyse_photo(peplum_photo()), "tshirt", overrides={"top_hem": 0.6})
    profile = np.array(g.profile)
    assert profile[len(profile) // 2] < 0.97 and profile[-1] > 1.2            # fitted waist, flared hem
    V = model.vertices(ShapeParams(0.0))
    flared = g.shell.place(model, V)
    g.shell.radial = np.ones(g.shell.n)
    plain = g.shell.place(model, V)
    hem = flared[:, 1] < np.percentile(flared[:, 1], 10)
    assert np.ptp(flared[hem, 0]) > 1.1 * np.ptp(plain[hem, 0])


def test_trouser_landmarks_on_a_synthetic_outline():
    mask = np.zeros((700, 500), np.uint8)
    cv2.fillPoly(mask, [np.array([(120, 50), (380, 50), (400, 650), (280, 650), (250, 300), (220, 650),
                                  (100, 650)], np.int32)], 255)
    p = detect_landmarks(mask, "pants")
    for name, (x, y) in {"top_l": (120, 50), "top_r": (380, 50), "crotch": (250, 300), "hem_lo": (100, 650),
                         "hem_li": (220, 650), "hem_ri": (280, 650), "hem_ro": (400, 650)}.items():
        assert np.hypot(p[name][0] - x, p[name][1] - y) < 12, (name, p[name])


def test_underwear_is_plain_and_built_in(model):
    for kind in UNDERWEAR:
        g = plain_garment(model, kind, (70, 72, 80))
        info = g.summary()
        assert info["kind_source"] == "builtin" and info["photo_size"] is None and info["fabric"] == "knit"
        assert {"front.jpg", "back.jpg", "back_n.png"} <= set(g.textures)
    with TestClient(app) as client:
        female = client.get("/api/underwear", params={"sex": "female"}).json()["items"]
        male = client.get("/api/underwear", params={"sex": "male"}).json()["items"]
        assert [i["kind"] for i in female] == ["bra", "briefs"] and [i["kind"] for i in male] == ["briefs"]
        body = client.post(f"/api/garment/{female[0]['id']}/fit", json={"sex": 0.0, "params": {}})
        assert len(np.frombuffer(body.content, "<f4")) == 3 * female[0]["vertices"]
        assert client.post(f"/api/garment/{female[0]['id']}/cut", json={"leg": 0.5}).status_code == 400


def test_trousers_from_the_sample_photo():
    with TestClient(app) as client:
        photo = (SAMPLES / "pants_green.jpg").read_bytes()
        info = client.post("/api/garment", files={"file": ("p.jpg", photo, "image/jpeg")}, data={"kind": "pants"}).json()
        assert info["kind"] == "pants" and info["cut"]["leg"] >= 0.7
        assert {"crotch", "hem_lo", "hem_ri"} <= set(info["landmarks"])
        shorts = client.post(f"/api/garment/{info['id']}/cut", json={"kind": "shorts"}).json()
        assert shorts["kind"] == "shorts" and shorts["cut"]["leg"] < 0.6
