import numpy as np
import pytest

from tryon.body_model import PARAM_NAMES, ShapeParams, vertex_normals
from tryon.fit import TOLERANCE_CM, fit_measurements
from tryon.measure import MEASUREMENTS, convex_hull_2d, measure


def test_model_loads(model):
    assert model.base.shape == (19158, 3)
    assert model.n_body == 13380
    assert set(model.landmarks) == {"crotch", "hips", "waist", "navel", "bust", "shoulder_l", "shoulder_r"}
    for name in PARAM_NAMES:   # every parameter maps onto real targets
        w = model.influences(ShapeParams(sex=0.5, values={name: 0.5}))
        assert np.count_nonzero(w) > 6, name


def test_average_bodies_have_realistic_measurements(model):
    female = measure(model, model.vertices(ShapeParams(sex=0.0)))
    male = measure(model, model.vertices(ShapeParams(sex=1.0)))
    assert 150 < female["height"] < 170 and 165 < male["height"] < 185
    assert female["waist"] < female["bust"] < female["hips"] + 5
    assert male["bust"] > male["waist"]
    assert male["shoulder_width"] > female["shoulder_width"]


def test_body_only_blend_matches_full_blend(model):
    p = ShapeParams(sex=0.3, values={"height": 0.4, "weight": -0.2, "waist": 0.7})
    assert np.allclose(model.vertices(p, body_only=True), model.vertices(p)[: model.n_body])


def test_normals_point_outwards(model):
    V = model.vertices(ShapeParams())
    n = vertex_normals(V, model.groups["body"].faces)
    top = np.argmax(V[: model.n_body, 1])
    assert n[top, 1] > 0.9           # top of the head faces up
    assert np.allclose(np.linalg.norm(n[: model.n_body], axis=1), 1.0)


def test_convex_hull_of_square_with_inner_points():
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5], [0.2, 0.7], [1, 0.5]], float)
    hull = convex_hull_2d(pts)
    assert {tuple(p) for p in hull} == {(0, 0), (1, 0), (1, 1), (0, 1)}


@pytest.mark.parametrize("sex,targets", [
    (0.0, dict(height=155, bust=82, waist=62, hips=88)),
    (0.0, dict(height=165, bust=90, waist=72, hips=100)),
    (0.0, dict(height=170, bust=108, waist=92, hips=115)),
    (0.0, dict(height=162, bust=96, waist=76, hips=104, shoulder_width=38, inseam=74)),
    (1.0, dict(height=178, bust=100, waist=85, hips=98)),
    (1.0, dict(height=172, bust=112, waist=102, hips=108)),
    (1.0, dict(height=188, bust=96, waist=80, hips=96, shoulder_width=43, inseam=88)),
])
def test_fit_reaches_requested_measurements(model, sex, targets):
    result = fit_measurements(model, sex, targets)
    assert result.within_tolerance, result.errors
    assert all(-1.0 <= v <= 1.0 for v in result.params.values.values())


def test_fit_with_height_only_stays_average(model):
    result = fit_measurements(model, 0.0, {"height": 168})
    assert abs(result.errors["height"]) < 0.1
    assert abs(result.params.get("weight")) < 0.05


def test_fit_rejects_bad_input(model):
    with pytest.raises(ValueError):
        fit_measurements(model, 0.0, {"bust": 90})
    with pytest.raises(ValueError):
        fit_measurements(model, 0.0, {"height": 160, "armspan": 150})


def test_measure_subset(model):
    V = model.vertices(ShapeParams())
    assert list(measure(model, V, ("waist", "height"))) == ["waist", "height"]
    assert set(measure(model, V)) == set(MEASUREMENTS)
    assert TOLERANCE_CM <= 1.0
