"""Software preview renderer (no GPU needed) for quick checks and report figures.

Orthographic projection + back-face culling + painter's algorithm (draw the
farthest triangles first) + flat Lambert shading. The real-time renderer is the
Three.js viewer; this one just writes PNGs from the command line.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

from .body_model import BodyModel, ShapeParams  # noqa: E402
from .export import DM_TO_M, placed_vertices  # noqa: E402
from .measure import tape_loops  # noqa: E402

# view name -> (screen-x axis, screen-y axis, towards-camera axis), all in world space
VIEWS = {
    "front": (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])),
    "side": (np.array([0, 0, -1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])),
    "back": (np.array([-1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, -1.0])),
}
SKIN = np.array([0.80, 0.62, 0.52])
EYES = np.array([0.15, 0.11, 0.09])
TAPE_COLORS = {"bust": "#d6336c", "waist": "#1c7ed6", "hips": "#2f9e44"}


def draw_triangles(ax, meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray]], view: str, offset: float = 0.0,
                   cull: bool = True):
    """Draw triangle meshes together, depth-sorted as one: each is (vertices, triangles, albedo),
    albedo one RGB for the mesh or one per triangle. With cull=False (open shells such as
    garments) back faces are drawn too, shaded from their flipped normal."""
    right, up, toward = VIEWS[view]
    pts, cols, depths = [], [], []
    light = 0.6 * toward + 0.5 * up - 0.4 * right             # key light from the camera's upper left
    light /= np.linalg.norm(light)
    for V, tris, albedo in meshes:
        p0, p1, p2 = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
        n = np.cross(p1 - p0, p2 - p0)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        facing = n @ toward
        visible = facing > 0 if cull else np.ones(len(tris), bool)   # back-face culling
        n = n * np.sign(facing + 1e-12)[:, None]
        shade = 0.3 + 0.7 * np.clip(n[visible] @ light, 0, 1)        # ambient + Lambert diffuse
        t = tris[visible]
        pts.append(np.stack([V[t] @ right + offset, V[t] @ up], axis=-1))
        depths.append((V[t] @ toward).mean(axis=1))
        albedo = np.broadcast_to(albedo, (len(tris), 3))[visible]
        cols.append(shade[:, None] * albedo)
    screen, depth, colors = np.concatenate(pts), np.concatenate(depths), np.concatenate(cols)
    order = np.argsort(depth)                                 # painter's algorithm: far to near
    # Edges in the face colour close the hairline gaps that anti-aliasing leaves between polygons.
    ax.add_collection(PolyCollection(screen[order], facecolors=colors[order], edgecolors=colors[order],
                                     linewidths=0.3))


def body_meshes(model: BodyModel, V: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    eye_tris = np.concatenate([model.groups[g].triangles for g in ("helper-l-eye", "helper-r-eye")])
    return [(V, model.body_triangles, SKIN), (V, eye_tris, EYES)]


def draw_body(ax, model: BodyModel, params: ShapeParams, view: str, offset: float = 0.0, tapes: bool = True):
    draw_triangles(ax, body_meshes(model, placed_vertices(model, params)), view, offset)
    right, up, _ = VIEWS[view]

    if tapes:
        raw = model.vertices(params)   # tape loops are in model units; shift and scale like placed_vertices
        floor = raw[model.body_vertex_ids, 1].min()
        for name, loop in tape_loops(model, raw).items():
            loop = (loop - np.array([0, floor, 0])) * DM_TO_M
            closed = np.vstack([loop, loop[:1]])
            ax.plot(closed @ right + offset, closed @ up, color=TAPE_COLORS[name], lw=1.2)


def render_lineup(model: BodyModel, bodies: list[tuple[str, ShapeParams]], path: str,
                  views=("front", "side"), tapes: bool = True, spacing: float = 1.1) -> None:
    """One row per view, bodies side by side, saved as a PNG."""
    fig, axes = plt.subplots(len(views), 1, figsize=(1.7 * len(bodies) + 0.4, 3.6 * len(views)), squeeze=False)
    for ax, view in zip(axes[:, 0], views):
        for i, (label, params) in enumerate(bodies):
            draw_body(ax, model, params, view, offset=i * spacing, tapes=tapes)
            if view == views[0]:
                ax.text(i * spacing, -0.08, label, ha="center", va="top", fontsize=9)
        ax.set_xlim(-spacing * 0.55, spacing * (len(bodies) - 0.45))
        ax.set_ylim(-0.2, 2.05)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{view} view", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
