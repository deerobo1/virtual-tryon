"""Outfits: a top worn over a bottom, kurtas, and standard sizes."""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial import cKDTree

from tryon import sizing
from tryon.api import app
from tryon.body_model import ShapeParams
from tryon.garment.process import analyse_photo, garment_positions, make_garment
from tryon.garment.shell import triangle_normals

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
AVERAGE_WOMAN = ShapeParams(0.0, {"weight": 0.4})
HEAVY_MAN = ShapeParams(1.0, {"weight": 1.0, "belly": 0.8})


@pytest.fixture(scope="module")
def photos():
    return {name: analyse_photo((SAMPLES / f"{name}.jpg").read_bytes()) for name in ("tshirt_gym", "pants_green")}


# ---------------------------------------------------------------- size charts
def test_recommendation_is_the_smallest_size_that_fits():
    assert sizing.recommend("female", "tshirt", {"bust": 85, "waist": 70, "hips": 95}) == "S"
    assert sizing.recommend("female", "tshirt", {"bust": 96, "waist": 70, "hips": 95}) == "L"
    assert sizing.recommend("female", "tshirt", {"bust": 98.8, "waist": 70, "hips": 95}) == "L"   # within 1 cm
    # bottoms go by waist and hips: the larger one decides
    assert sizing.recommend("female", "pants", {"bust": 80, "waist": 66, "hips": 105}) == "L"
    assert sizing.recommend("male", "kurta", {"bust": 107, "waist": 90, "hips": 100}) == "L"
    assert sizing.recommend("male", "tshirt", {"bust": 140, "waist": 130, "hips": 130}) == "XXL"
    for kind in ("bra", "briefs"):
        assert sizing.recommend("female", kind, {"bust": 90, "waist": 70, "hips": 95}) is None


def test_fit_report_verdicts():
    body = {"bust": 97, "waist": 80, "hips": 100}
    assert sizing.fit_report("female", "tshirt", "L", body)["bust"]["verdict"] == "fits"
    assert sizing.fit_report("female", "tshirt", "S", body)["bust"]["verdict"] == "too small"
    assert sizing.fit_report("female", "tshirt", "XXL", body)["bust"]["verdict"] == "loose"
    assert set(sizing.fit_report("female", "dress", "M", body)) == {"bust", "waist", "hips"}


def test_a_bigger_size_hangs_looser(model, photos):
    tee = make_garment(model, photos["tshirt_gym"])
    widths = []
    for size in ("XS", "M", "XXL"):
        G, report = garment_positions(model, tee, AVERAGE_WOMAN, size)
        assert report["size"] == size and report["recommended"] in sizing.SIZES
        hem = G[G[:, 1] < G[:, 1].min() + 0.05]                        # torso cloth: the sleeves end higher
        widths.append(np.linalg.norm(hem[:, [0, 2]] - hem[:, [0, 2]].mean(axis=0), axis=1).mean())
    assert widths[0] < widths[1] < widths[2]
    _, auto = garment_positions(model, tee, AVERAGE_WOMAN)
    assert auto["size"] == auto["recommended"] and auto["fit"]["bust"]["verdict"] == "fits"
    with pytest.raises(ValueError):
        garment_positions(model, tee, AVERAGE_WOMAN, "XXXL")


# ---------------------------------------------------------------- kurtas
def test_kurta_is_long(model, photos):
    photo = photos["tshirt_gym"]
    kurta = make_garment(model, photo, "kurta")
    G, _ = garment_positions(model, kurta, HEAVY_MAN)
    tee, _ = garment_positions(model, make_garment(model, photo), HEAVY_MAN)
    assert G[:, 1].min() < tee[:, 1].min() - 0.08                     # a kurta reaches well below the hips


# ---------------------------------------------------------------- top over bottom
def poking(top, G_top, G_under) -> int:
    """Under-garment points in front of the top's surface, within 3 cm of it."""
    n = triangle_normals(G_top, top.shell.triangles)
    d, k = cKDTree(G_top).query(G_under)
    return int(((((G_under - G_top[k]) * n[k]).sum(1) > 0) & (d < 0.03) & ~top.shell.boundary[k]).sum())


@pytest.mark.parametrize("top_kind, under_kind", [("tshirt", "pants"), ("kurta", "pants"), ("kurta", "palazzo")])
def test_top_covers_the_bottom(model, photos, top_kind, under_kind):
    top = make_garment(model, photos["tshirt_gym"], top_kind)
    under = make_garment(model, photos["pants_green"], under_kind)
    for body in (AVERAGE_WOMAN, HEAVY_MAN):
        G_under, _ = garment_positions(model, under, body, over=[(top, None)])   # it lies flat under the top
        alone, _ = garment_positions(model, top, body)
        G_top, _ = garment_positions(model, top, body, under=[(under, None)])
        assert poking(top, G_top, G_under) <= 0.02 * len(G_under)
        assert np.linalg.norm(G_top - alone, axis=1).max() < 0.2       # no spikes (< 20 cm)


def test_fit_endpoint_reports_the_size_and_layers():
    with TestClient(app) as client:
        def upload(name, kind):
            files = {"file": (f"{name}.jpg", (SAMPLES / f"{name}.jpg").read_bytes(), "image/jpeg")}
            return client.post("/api/garment", files=files, data={"kind": kind}).json()["id"]

        top, bottom = upload("tshirt_gym", "kurta"), upload("pants_green", "pants")
        body = {"sex": 0.0, "params": {"weight": 0.4}}
        r = client.post(f"/api/garment/{top}/fit", json=body)
        assert r.status_code == 200 and r.headers["X-Size"] == r.headers["X-Size-Recommended"]
        assert json.loads(r.headers["X-Size-Fit"])["bust"]["verdict"] == "fits"
        r = client.post(f"/api/garment/{top}/fit", json={**body, "size": "XL", "under": [{"id": bottom}]})
        assert r.status_code == 200 and r.headers["X-Size"] == "XL"
        assert len(r.content) == 12 * int(r.headers["X-Vertex-Count"])
        assert client.post(f"/api/garment/{top}/fit", json={**body, "size": "huge"}).status_code == 422
