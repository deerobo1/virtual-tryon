"""Slimmer trousers, palazzos, and skirts that flow on from under a top."""

from pathlib import Path

import numpy as np
import pytest
from test_round5 import leg_radii

from tryon.body_model import ShapeParams
from tryon.garment.process import analyse_photo, garment_positions, make_garment
from tryon.garment.shell import surface_samples, triangle_normals
from tryon.measure import convex_hull_2d

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
AVERAGE_WOMAN = ShapeParams(0.0, {"weight": 0.4})


@pytest.fixture(scope="module")
def garments(model):
    tee = analyse_photo((SAMPLES / "tshirt_gym.jpg").read_bytes())
    trousers = analyse_photo((SAMPLES / "pants_green.jpg").read_bytes())
    skirt = analyse_photo((SAMPLES / "skirt_printed.jpg").read_bytes())
    return {"kurta": make_garment(model, tee, "kurta"), "pants": make_garment(model, trousers, "pants"),
            "palazzo": make_garment(model, trousers, "palazzo"),
            "skirt": make_garment(model, skirt, "skirt", overrides={"skirt_length": 0.9, "flare": 16.0})}


def ring_radius(P: np.ndarray, shell, y: float, half: float = 0.01) -> float:
    """Hull-area radius of all of a garment's cloth at height y (metres)."""
    pts, _ = surface_samples(P, triangle_normals(P, shell.triangles), shell.triangles, np.ones(shell.n, bool))
    hull = convex_hull_2d(pts[np.abs(pts[:, 1] - y) < half][:, [0, 2]])
    x, z = hull[:, 0], hull[:, 1]
    return float(np.sqrt(0.5 * abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))) / np.pi))


def test_long_skirt_flows_on_from_under_the_kurta(model, garments):
    """Below the kurta's hem a long flared skirt carries on from where the kurta lets it out (it used to
    balloon straight back to its full flare), and still flares down to its own hem."""
    kurta, skirt = garments["kurta"], garments["skirt"]
    K, _ = garment_positions(model, kurta, AVERAGE_WOMAN, under=[(skirt, None)])
    L, _ = garment_positions(model, skirt, AVERAGE_WOMAN, over=[(kurta, None)])
    free, _ = garment_positions(model, skirt, AVERAGE_WOMAN)
    hem = K[kurta.shell.groups[0][0], 1].min()
    kurta_hem = ring_radius(K, kurta.shell, hem + 0.01)
    just_below = ring_radius(L, skirt.shell, hem - 0.04)
    assert just_below < kurta_hem + 0.02                       # no balloon under the hem
    assert ring_radius(free, skirt.shell, hem - 0.04) > just_below + 0.03   # (it is gathered in there)
    bottom = L[:, 1].min()
    assert ring_radius(L, skirt.shell, bottom + 0.03) > just_below + 0.03   # and flares on below


def test_palazzo_legs_are_wide_and_flare(model, garments):
    P, _ = garment_positions(model, garments["palazzo"], AVERAGE_WOMAN)
    T, _ = garment_positions(model, garments["pants"], AVERAGE_WOMAN)
    for (leg, mode), (tleg, _) in zip(garments["palazzo"].shell.groups[1:], garments["pants"].shell.groups[1:]):
        assert mode == "leg"
        r = leg_radii(garments["palazzo"].shell, P, leg)
        t = leg_radii(garments["pants"].shell, T, tleg)
        knee = len(r) // 2
        assert r[-2] > r[knee] - 0.005                          # straight or flaring from the knee down
        assert r[-2] > t[-2] + 0.04                              # far wider than trousers there


def test_trousers_are_slim_below_the_knee(model, garments):
    """Trouser legs keep a few cm off the calf and ankle (they used to be ~3-4.5 cm off)."""
    T, _ = garment_positions(model, garments["pants"], AVERAGE_WOMAN)
    for leg, mode in garments["pants"].shell.groups:
        if mode != "leg":
            continue
        r = leg_radii(garments["pants"].shell, T, leg)
        lower = r[len(r) // 2:]
        assert lower.mean() < 0.075 and r[-2] < 0.068
