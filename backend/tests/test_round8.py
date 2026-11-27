"""Fits for tops, peplum tops, straight-cut trousers."""

from dataclasses import replace

import numpy as np
import pytest
from test_round5 import leg_radii
from test_round7 import ring_radius

from tryon.body_model import ShapeParams
from tryon.garment.shell import DEFAULT_CUTS, FITS, build_shell

AVERAGE_WOMAN = ShapeParams(0.0, {"weight": 0.4})


@pytest.mark.parametrize("kind", ["tshirt", "shirt", "kurta"])
def test_fits_get_roomier_without_moving_the_neckline(model, kind):
    V = model.vertices(AVERAGE_WOMAN)
    skin = V[: model.n_body]
    bust_y = V[model.landmarks["bust"], 1]
    gaps, placed = [], []
    for fit in ("fitted", "regular", "loose", "oversized"):
        shell = build_shell(model, replace(DEFAULT_CUTS[kind], fit=fit))     # same mesh for every fit
        G = shell.place(model, V)
        own = shell.own[shell.covered]
        below = G[own, 1] < bust_y
        gaps.append(np.median(np.linalg.norm(G[own] - skin[shell.covered], axis=1)[below]))
        placed.append(G)
    assert gaps[0] < gaps[1] < gaps[2] < gaps[3]                 # fitted < regular < loose < oversized
    torso = shell.groups[0][0]
    neck = np.flatnonzero(shell.boundary & (placed[1][:, 1] > placed[1][torso, 1].max() - 0.3))   # neckline edge
    for G in placed[2:]:                                         # loose and oversized necklines stay put
        assert np.abs(G[neck] - placed[1][neck]).max() < 0.1      # < 1 cm


def test_straight_cut_falls_straight_below_the_knee(model):
    V = model.vertices(AVERAGE_WOMAN)
    for kind, straight in (("straight_pants", True), ("pants", False)):
        shell = build_shell(model, DEFAULT_CUTS[kind])
        G = shell.place(model, V) * 0.1
        knee_y = model.joint(V, "lowerleg01.L____head")[1] * 0.1
        for leg, mode in shell.groups:
            if mode != "leg":
                continue
            below = leg[G[leg, 1] < knee_y - 0.05]
            r = leg_radii(shell, G, below)
            if straight:
                assert r.max() - r.min() < 0.012                 # within 1.2 cm from the knee to the hem
            else:
                assert r[0] - r[-1] > 0.012                      # the tapered cut keeps narrowing


def test_peplum_flares_below_the_waist(model):
    V = model.vertices(AVERAGE_WOMAN)
    peplum = build_shell(model, DEFAULT_CUTS["peplum"])
    G = peplum.place(model, V) * 0.1
    waist_y = V[model.landmarks["waist"], 1] * 0.1
    hem = G[:, 1].min()
    dress = build_shell(model, DEFAULT_CUTS["dress"]).place(model, V) * 0.1
    assert hem > dress[:, 1].min() + 0.3                         # a short top, not a dress
    assert ring_radius(G, peplum, hem + 0.01) > ring_radius(G, peplum, waist_y) + 0.03   # flared below the waist
    assert set(FITS) == {"fitted", "regular", "loose", "oversized"}
