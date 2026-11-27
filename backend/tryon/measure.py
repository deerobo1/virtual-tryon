"""Virtual tape measure: anthropometric measurements taken directly on a mesh.

Girths (bust / waist / hips) are measured like a tailor does it: cut the body
with a horizontal plane, keep the closed cross-section that belongs to the torso
(not the arms), and take the perimeter of its convex hull - a tape stretched
around the body bridges concave dips instead of following them.

The level of each girth is defined by a landmark vertex. Because landmarks are
vertices, they move with the surface whenever the body is deformed.

Two waists are measured: `waist` at the natural (narrowest) waist, as a tailor
does it, and `navel_waist` at the navel, which is how the ANSUR II survey that
trains the measurement predictor (predict.py) defines waist circumference.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .body_model import BodyModel, ShapeParams

DM_TO_CM = 10.0
MEASUREMENTS = ("height", "bust", "waist", "navel_waist", "hips", "shoulder_width", "inseam")
GIRTHS = ("bust", "waist", "navel_waist", "hips")


# ---------------------------------------------------------------- plane slicing
class MeshSlicer:
    """Cuts one triangle mesh with horizontal planes Y = y.

    The per-triangle height range is computed once, so slicing the same mesh at
    several levels (bust, waist, hips, or a whole profile scan) stays cheap.
    """

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray):
        self.vertices = vertices
        self.triangles = triangles
        tri_y = vertices[triangles, 1]
        self.y_min, self.y_max = tri_y.min(axis=1), tri_y.max(axis=1)

    def loops(self, y: float) -> list[np.ndarray]:
        """One (k, 3) point array per connected cross-section (torso, each arm...).

        Every triangle that straddles the plane contributes a segment between two
        edge-intersection points; segments that share a mesh edge are connected,
        so the connected components of that graph are the separate loops.
        """
        V = self.vertices
        tris = self.triangles[(self.y_min < y) & (self.y_max > y)]
        if len(tris) == 0:
            return []
        d = V[tris, 1] - y

        edges = np.stack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=1)   # (T, 3, 2)
        edge_d = np.stack([d[:, [0, 1]], d[:, [1, 2]], d[:, [2, 0]]], axis=1)
        cut = (edge_d[..., 0] < 0) != (edge_d[..., 1] < 0)                             # 2 cut edges per triangle
        cut_edges = np.sort(edges[cut].reshape(-1, 2, 2), axis=-1)                       # (T, 2 edges, 2 verts)

        n = len(V)
        keys = cut_edges[..., 0].astype(np.int64) * n + cut_edges[..., 1]
        unique_keys, seg = np.unique(keys.ravel(), return_inverse=True)
        seg = seg.reshape(-1, 2)                                                         # segment = 2 edge ids

        a, b = unique_keys // n, unique_keys % n
        da, db = V[a, 1] - y, V[b, 1] - y
        t = da / (da - db)                                                               # linear interpolation
        points = V[a] + t[:, None] * (V[b] - V[a])

        graph = coo_matrix((np.ones(len(seg)), (seg[:, 0], seg[:, 1])), shape=(len(points),) * 2)
        n_loops, label = connected_components(graph, directed=False)
        return [points[label == i] for i in range(n_loops)]

    def torso_section(self, y: float) -> np.ndarray | None:
        """The cross-section at height y that contains the body's midline (X = 0)."""
        loops = [p for p in self.loops(y) if p[:, 0].min() < 0 < p[:, 0].max()]
        return max(loops, key=len) if loops else None

    def torso_girth(self, y: float) -> float:
        """Tape-measure girth (model units) of the torso at height y; NaN if there is no torso there."""
        section = self.torso_section(y)
        if section is None or len(section) < 3:
            return float("nan")
        return convex_perimeter(section[:, [0, 2]])[0]


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain: sort by x, then build the lower and upper hull chains.

    A point is popped while the last turn is not counter-clockwise (cross <= 0).
    Returns the hull vertices in counter-clockwise order.
    """
    pts = points[np.lexsort((points[:, 1], points[:, 0]))].tolist()

    def chain(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = chain(pts), chain(reversed(pts))
    return np.array(lower[:-1] + upper[:-1])


def convex_perimeter(points_2d: np.ndarray) -> tuple[float, np.ndarray]:
    """Perimeter of the 2D convex hull (the 'tape') and the hull polygon itself."""
    hull = convex_hull_2d(points_2d)
    return float(np.linalg.norm(np.roll(hull, -1, axis=0) - hull, axis=1).sum()), hull


# ---------------------------------------------------------------- measurements
def measure(model: BodyModel, vertices: np.ndarray, which: tuple[str, ...] = MEASUREMENTS) -> dict[str, float]:
    """Measurements of a deformed body in centimetres (all of them, or just `which`)."""
    lm = model.landmarks
    body_y = vertices[model.body_vertex_ids, 1]
    floor = body_y.min()
    slicer = MeshSlicer(vertices, model.body_triangles)
    take = {
        "height": lambda: float(body_y.max() - floor),
        "bust": lambda: slicer.torso_girth(vertices[lm["bust"], 1]),
        "waist": lambda: slicer.torso_girth(vertices[lm["waist"], 1]),
        "navel_waist": lambda: slicer.torso_girth(vertices[lm["navel"], 1]),
        "hips": lambda: slicer.torso_girth(vertices[lm["hips"], 1]),
        "shoulder_width": lambda: float(np.linalg.norm(vertices[lm["shoulder_l"]] - vertices[lm["shoulder_r"]])),
        "inseam": lambda: float(vertices[lm["crotch"], 1] - floor),
    }
    return {name: take[name]() * DM_TO_CM for name in which}


def tape_loops(model: BodyModel, vertices: np.ndarray) -> dict[str, np.ndarray]:
    """Closed 3D hull polylines for the girths (used to draw tape lines in the viewer)."""
    slicer = MeshSlicer(vertices, model.body_triangles)
    loops = {}
    for name in GIRTHS:
        y = vertices[model.landmarks["navel" if name == "navel_waist" else name], 1]
        section = slicer.torso_section(y)
        if section is not None:
            _, hull = convex_perimeter(section[:, [0, 2]])
            loops[name] = np.column_stack([hull[:, 0], np.full(len(hull), y), hull[:, 1]])
    return loops


# ---------------------------------------------------------------- landmark calibration
def find_landmarks(model: BodyModel) -> dict[str, int]:
    """Locate landmark vertices automatically from the geometry of the average bodies.

    Run once when the model file is built (see scripts/build_body_model.py):
      * crotch    - lowest vertex on the body's midline between the legs
      * hips      - level of maximum torso girth between crotch and waist
      * waist     - level of minimum torso girth (the natural waist)
      * bust      - level of maximum torso girth below the armpits
      * navel     - deepest dent of the front midline profile just below the waist
      * shoulders - acromion: the upper-outer corner where the shoulder slope meets the arm
    For the girths we pick the midline vertex whose level gives a girth closest to
    the true extremum on both the female and the male average body.
    """
    ids = model.body_vertex_ids
    tris = model.body_triangles
    bodies = [model.vertices(ShapeParams(sex=s)) for s in (0.0, 1.0)]
    mean_body = model.vertices(ShapeParams(sex=0.5))

    midline = ids[np.abs(model.base[ids, 0]) < 1e-4]
    landmarks: dict[str, int] = {}

    def crotch_of(V: np.ndarray) -> int:
        y = V[ids, 1]
        floor, height = y.min(), y.max() - y.min()
        cand = midline[(V[midline, 1] > floor + 0.3 * height) & (V[midline, 1] < floor + 0.6 * height)]
        return int(cand[np.argmin(V[cand, 1])])

    landmarks["crotch"] = crotch_of(mean_body)

    profiles = []
    for V in bodies:
        slicer = MeshSlicer(V, tris)
        crotch_y = V[crotch_of(V), 1]
        height = np.ptp(V[ids, 1])
        ys = np.arange(crotch_y + 0.02 * height, crotch_y + 0.5 * height, 0.05)
        girth = np.array([slicer.torso_girth(y) for y in ys])
        # Armpit: the first level (above mid-torso) where the arms merge into the torso loop.
        jump = np.where((girth[1:] > 1.1 * girth[:-1]) & (ys[1:] > crotch_y + 0.25 * height))[0]
        armpit_y = ys[jump[0] + 1]
        f = (ys - crotch_y) / (armpit_y - crotch_y)
        bands = {"hips": (f < 0.35, np.nanargmax), "waist": ((f > 0.3) & (f < 0.8), np.nanargmin),
                 "bust": ((f > 0.7) & (ys < armpit_y - 0.1), np.nanargmax)}
        extrema = {name: girth[band][pick(girth[band])] for name, (band, pick) in bands.items()}
        profiles.append((V, slicer, crotch_y, armpit_y, extrema))

    for name in ("hips", "waist", "bust"):
        best, best_score = None, np.inf
        for v in midline:
            score = 0.0
            for V, slicer, crotch_y, armpit_y, extrema in profiles:
                if not crotch_y < V[v, 1] < armpit_y - 0.1:
                    score = np.inf
                    break
                score += abs(slicer.torso_girth(V[v, 1]) - extrema[name])
            if score < best_score:
                best, best_score = int(v), score
        landmarks[name] = best

    V = mean_body
    z_center = MeshSlicer(V, tris).torso_section(V[landmarks["bust"], 1])[:, 2].mean()

    # Navel (omphalion): along the front midline, how far the surface lies behind the chord
    # joining the profile 2 cm above and 2 cm below. Searched in the upper half between the
    # hip and waist levels, summed over the female and male bodies.
    front = midline[V[midline, 2] > z_center]
    depth = np.zeros(len(front))
    for B in bodies:
        order = np.argsort(B[front, 1])
        y, z = B[front[order], 1], B[front[order], 2]
        dent = 0.5 * (np.interp(y - 0.2, y, z) + np.interp(y + 0.2, y, z)) - z
        f = (y - B[landmarks["hips"], 1]) / (B[landmarks["waist"], 1] - B[landmarks["hips"], 1])
        depth[order] += np.where((f > 0.5) & (f < 1.0), dent, -np.inf)
    landmarks["navel"] = int(front[np.argmax(depth)])

    # Shoulder tip on the mean body: in the A-pose the shoulder slope rises towards the
    # neck and the arm falls away, so the acromion maximises x + 1.5 y above the armpit.
    armpit_y = np.mean([p[3] for p in profiles])
    top = V[ids, 1].max()
    cand = ids[(V[ids, 0] > 0) & (V[ids, 1] > armpit_y) & (V[ids, 1] < armpit_y + 0.35 * (top - armpit_y))
               & (np.abs(V[ids, 2] - z_center) < 0.8)]
    shoulder = int(cand[np.argmax(V[cand, 0] + 1.5 * V[cand, 1])])
    landmarks["shoulder_l"] = shoulder           # +X is the character's left (model faces +Z)
    landmarks["shoulder_r"] = model.mirror_vertex(shoulder)
    return landmarks
