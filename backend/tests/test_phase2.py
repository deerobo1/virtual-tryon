import gzip

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_export_api import TYPE_SIZE, parse_glb

from tryon.api import app
from tryon.body_model import BODY_SHAPES, PARAM_NAMES, ShapeParams
from tryon.export import DM_TO_M, morph_model_glb, seam_split
from tryon.fit import fit_measurements
from tryon.predict import Gaussian, complete_targets, get_predictor
from tryon.shape import INCH, classify_body_shape


# ---------------------------------------------------------------- predictor
def test_conditional_gaussian_matches_textbook_formula():
    # 2D case: E[y | x] = mu_y + rho * sd_y / sd_x * (x - mu_x), Var = sd_y^2 (1 - rho^2)
    sd_x, sd_y, rho = 2.0, 3.0, 0.6
    g = Gaussian(np.array([10.0, 20.0]), np.array([[sd_x**2, rho * sd_x * sd_y], [rho * sd_x * sd_y, sd_y**2]]))
    u, mu, cov = g.condition({0: 13.0})
    assert u == [1]
    assert np.isclose(mu[0], 20 + rho * sd_y / sd_x * 3.0)
    assert np.isclose(cov[0, 0], sd_y**2 * (1 - rho**2))


def test_predictor_is_plausible_and_respects_known_values():
    p = get_predictor()
    out = p.predict("female", {"height": 163, "weight": 68})
    assert set(out) == {"bust", "navel_waist", "hips", "shoulder_width", "inseam"}
    assert 88 < out["bust"].value < 100 and 95 < out["hips"].value < 110      # ANSUR means: 94.7, 102.1
    heavier = p.predict("female", {"height": 163, "weight": 90})
    assert heavier["hips"].value > out["hips"].value + 8
    with_bust = p.predict("female", {"height": 163, "weight": 68, "bust": 100})
    assert "bust" not in with_bust
    assert with_bust["navel_waist"].sd < out["navel_waist"].sd                 # extra knowledge sharpens
    with pytest.raises(ValueError):
        p.predict("female", {"height": 163, "armspan": 160})


def test_predictor_evaluation_beats_the_average():
    ev = get_predictor().evaluation
    for sex in ("female", "male"):
        mae = ev[sex]["mae_cm"]
        for t in ("bust", "navel_waist", "hips"):
            assert mae["height + weight"][t] < 0.7 * mae["population average"][t]
        assert 0.6 < ev[sex]["within_1sd"] < 0.76          # +-1 sigma band is calibrated (~68%)


def test_complete_targets_keeps_user_values():
    targets, predicted = complete_targets("male", {"height": 180, "waist": 84}, 82)
    assert targets["height"] == 180 and targets["waist"] == 84
    assert "navel_waist" not in targets and "navel_waist" not in predicted   # the user's waist wins
    assert {"bust", "hips", "shoulder_width", "inseam"} <= set(targets)


# ---------------------------------------------------------------- body shape
@pytest.mark.parametrize("sex,bust,waist,hips,expected", [
    ("female", 90, 66, 92, "hourglass"),
    ("female", 86, 72, 104, "hourglass"),          # FFIT "bottom hourglass": hips >> waist
    ("female", 86, 84, 104, "pear"),               # FFIT "spoon": hips >> bust, little waist
    ("female", 102, 82, 92, "inverted_triangle"),
    ("female", 88, 78, 90, "rectangle"),
    ("female", 100, 97, 101, "apple"),
    ("male", 110, 84, 100, "inverted_triangle"),
    ("male", 100, 86, 98, "trapezoid"),
    ("male", 96, 90, 97, "rectangle"),
    ("male", 104, 103, 105, "apple"),
])
def test_body_shape_rules(sex, bust, waist, hips, expected):
    assert classify_body_shape(sex, bust, waist, hips).shape == expected


def test_ffit_thresholds_are_inches():
    # hips - bust exactly 3.6" with a small waist difference -> triangle (pear) in FFIT
    assert classify_body_shape("female", 90, 85, 90 + 3.6 * INCH).shape == "pear"
    assert classify_body_shape("female", 90, 85, 90 + 3.5 * INCH).shape == "rectangle"


def test_fit_with_fixed_preset(model):
    targets = dict(height=165, bust=88, waist=72, hips=104)
    result = fit_measurements(model, 0.0, targets, fixed={"pear": 0.6})
    assert result.within_tolerance, result.errors
    assert result.params.get("pear") == 0.6 and "pear" not in result.at_limit
    plain = fit_measurements(model, 0.0, targets)
    assert not np.allclose(model.vertices(result.params), model.vertices(plain.params))


# ---------------------------------------------------------------- morphable model
def random_params(rng: np.random.Generator) -> dict[str, float]:
    names = rng.choice(PARAM_NAMES, size=6, replace=False)
    return {str(n): float(rng.uniform(0, 1) if n in BODY_SHAPES else rng.uniform(-1, 1)) for n in names}


def weights_from_basis(basis: dict, n_targets: int, sex: float, params: dict[str, float]) -> np.ndarray:
    """The formula the viewer evaluates (frontend/src/morph.js)."""
    def dense(sparse: dict) -> np.ndarray:
        w = np.zeros(n_targets)
        for k, v in sparse.items():
            w[int(k)] = v
        return w

    w = np.zeros(n_targets)
    for name, s in (("female", 1.0 - sex), ("male", sex)):
        b = basis[name]
        part = dense(b["base"])
        for p, v in params.items():
            part += dense(b["up"][p]) * max(v, 0.0) + dense(b["down"][p]) * max(-v, 0.0)
        w += s * part
    return w


def read_accessor(gltf: dict, blob: bytes, index: int) -> np.ndarray:
    acc = gltf["accessors"][index]
    n = TYPE_SIZE[acc["type"]]
    dtype = {5126: np.float32, 5125: np.uint32}[acc["componentType"]]
    out = np.zeros((acc["count"], n), dtype)
    if "bufferView" in acc:
        v = gltf["bufferViews"][acc["bufferView"]]
        out[:] = np.frombuffer(blob, dtype, acc["count"] * n, v["byteOffset"]).reshape(-1, n)
    if "sparse" in acc:
        s = acc["sparse"]
        iv, vv = (gltf["bufferViews"][s[k]["bufferView"]] for k in ("indices", "values"))
        assert "target" not in iv and "target" not in vv
        idx = np.frombuffer(blob, np.uint32, s["count"], iv["byteOffset"])
        assert np.all(np.diff(idx.astype(np.int64)) > 0) and idx.max() < acc["count"]
        out[idx] = np.frombuffer(blob, np.float32, s["count"] * n, vv["byteOffset"]).reshape(-1, n)
    return out


@pytest.fixture(scope="module")
def morph_glb(model):
    return parse_glb(morph_model_glb(model))


def test_influence_basis_reproduces_influences(model, morph_glb):
    basis = morph_glb[0]["scenes"][0]["extras"]["morph"]["influence"]
    rng = np.random.default_rng(1)
    for sex in (0.0, 0.3, 1.0):
        for _ in range(5):
            params = random_params(rng)
            expected = model.influences(ShapeParams(sex, params))
            assert np.allclose(weights_from_basis(basis, len(model.target_names), sex, params), expected, atol=1e-5)


def test_morph_targets_rebuild_the_cpu_body(model, morph_glb):
    gltf, blob = morph_glb
    body = gltf["meshes"][0]
    assert body["extras"]["targetNames"] == model.target_names
    prim = body["primitives"][0]
    base = read_accessor(gltf, blob, prim["attributes"]["POSITION"])
    offsets = np.stack([read_accessor(gltf, blob, t["POSITION"]) for t in prim["targets"]])
    sparse = sum("sparse" in gltf["accessors"][t["POSITION"]] for t in prim["targets"])
    assert sparse > len(prim["targets"]) // 2

    vid = seam_split(model, "body").vid
    rng = np.random.default_rng(2)
    for sex in (0.0, 1.0):
        params = ShapeParams(sex, random_params(rng))
        w = model.influences(params)
        gpu = base + np.tensordot(w, offsets, axes=1)          # what the vertex shader computes
        assert np.abs(gpu - model.vertices(params)[vid] * DM_TO_M).max() < 1e-5


def test_floor_and_top_candidates_find_the_extremes(model, morph_glb):
    morph = morph_glb[0]["scenes"][0]["extras"]["morph"]
    vid = seam_split(model, "body").vid
    rng = np.random.default_rng(3)
    for sex in (0.0, 1.0):
        for _ in range(4):
            V = model.vertices(ShapeParams(sex, random_params(rng)))[: model.n_body]
            assert np.isclose(V[vid[morph["floor_vertices"]], 1].min(), V[:, 1].min())
            assert np.isclose(V[vid[morph["top_vertices"]], 1].max(), V[:, 1].max())


# ---------------------------------------------------------------- API
def test_phase2_endpoints():
    with TestClient(app) as client:
        r = client.post("/api/predict", json={"sex": "female", "height": 165, "weight": 62})
        assert r.status_code == 200
        body = r.json()
        assert set(body["predicted"]) == {"bust", "navel_waist", "hips", "shoulder_width", "inseam"}
        assert body["evaluation"]["mae_cm"]["height + weight"]["hips"] < 3
        assert client.post("/api/predict", json={"sex": "female", "height": 165}).status_code == 422

        fit = client.post("/api/fit", json={"sex": "female", "height": 165, "weight": 62}).json()
        assert fit["within_tolerance"] and "navel_waist" in fit["targets"]
        assert fit["body_shape"]["applied"] and fit["body_shape"]["shape"] in fit["params"]
        assert set(fit["tapes"]) == {"bust", "waist", "navel_waist", "hips"}
        height_only = client.post("/api/fit", json={"sex": "female", "height": 165}).json()
        assert not height_only["body_shape"]["applied"]

        shape = {"sex": 1.0, "params": {"weight": 0.5, "muscle": 0.4, "trapezoid": 0.5}}
        measured = client.post("/api/measure", json=shape).json()
        assert 170 < measured["achieved"]["height"] < 185 and measured["body_shape"]["shape"]
        assert client.post("/api/measure", json={"params": {"weight": 2}}).status_code == 422
        assert client.post("/api/measure", json={"params": {"wings": 1}}).status_code == 422

        glb = client.get("/api/model.glb")
        assert glb.status_code == 200 and glb.headers["content-type"] == "model/gltf-binary"
        gltf, _ = parse_glb(glb.content)                     # TestClient already undid the gzip
        assert len(gltf["meshes"][0]["primitives"][0]["targets"]) == 72

        exported = client.post("/api/export.glb", json=shape)
        gltf, _ = parse_glb(exported.content)
        assert gltf["scenes"][0]["extras"]["params"]["trapezoid"] == 0.5
        assert client.post("/api/export.obj", json=shape).text.startswith("# Virtual try-on avatar")


def test_morph_model_is_served_gzipped():
    from tryon.api import morph_model_gz
    assert len(morph_model_gz()) < 0.6 * len(gzip.decompress(morph_model_gz()))
