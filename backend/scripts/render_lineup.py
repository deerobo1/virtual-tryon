"""Render the Phase 1 report figure: a range of fitted bodies with their tape lines, wearing the built-in
underwear in black (bandeau bra and briefs for women, briefs for men).

Usage (from the backend/ folder):
    python scripts/render_lineup.py            # writes ../docs/img/phase1_lineup.png
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tryon.body_model import BodyModel  # noqa: E402
from tryon.export import DM_TO_M, placed_vertices  # noqa: E402
from tryon.fit import fit_measurements  # noqa: E402
from tryon.garment import inpaint  # noqa: E402
from tryon.garment import shell  # noqa: E402

inpaint.ENABLED = False
# for the figure only: the bra stands 1.5 cm off the skin, so it shows the bust's shape but no detail
shell.DEFAULT_CUTS["bra"] = dataclasses.replace(shell.DEFAULT_CUTS["bra"], ease=1.5)
from tryon.garment.process import garment_positions, plain_garment  # noqa: E402
from tryon.measure import tape_loops  # noqa: E402
from tryon.preview import TAPE_COLORS, VIEWS, body_meshes, draw_triangles  # noqa: E402

CASES = [
    ("F 155 petite", 0, dict(height=155, bust=82, waist=62, hips=88)),
    ("F 165 average", 0, dict(height=165, bust=90, waist=72, hips=100)),
    ("F 170 plus", 0, dict(height=170, bust=108, waist=92, hips=115)),
    ("F 178 slim", 0, dict(height=178, bust=86, waist=64, hips=92)),
    ("M 172 heavy", 1, dict(height=172, bust=112, waist=102, hips=108)),
    ("M 178 average", 1, dict(height=178, bust=100, waist=85, hips=98)),
    ("M 188 slim", 1, dict(height=188, bust=96, waist=80, hips=96)),
]
CLOTH = np.array([0.07, 0.07, 0.08])          # black underwear

if __name__ == "__main__":
    model = BodyModel()
    bra, briefs = plain_garment(model, "bra", (18, 18, 20)), plain_garment(model, "briefs", (18, 18, 20))
    bodies = []
    for label, sex, targets in CASES:
        result = fit_measurements(model, sex, targets)
        worst = max(abs(e) for e in result.errors.values())
        print(f"{label:<16} max error {worst:.2f} cm  ({result.method}, {result.seconds:.2f} s)")
        bodies.append((label, sex, result.params))

    spacing, views = 1.1, ("front", "side")
    fig, axes = plt.subplots(len(views), 1, figsize=(1.7 * len(CASES) + 0.4, 3.6 * len(views)), squeeze=False)
    for ax, view in zip(axes[:, 0], views):
        right, up, _ = VIEWS[view]
        for i, (label, sex, params) in enumerate(bodies):
            raw = model.vertices(params)
            floor = raw[model.body_vertex_ids, 1].min()
            meshes = body_meshes(model, placed_vertices(model, params))
            for g in ((bra, briefs) if sex < 0.5 else (briefs,)):
                G, _ = garment_positions(model, g, params)
                meshes.append((G - np.array([0, floor * DM_TO_M, 0]), g.shell.triangles, CLOTH))
            draw_triangles(ax, meshes, view, i * spacing, cull=False)
            for name, loop in tape_loops(model, raw).items():
                if name not in TAPE_COLORS:
                    continue
                loop = (loop - np.array([0, floor, 0])) * DM_TO_M
                closed = np.vstack([loop, loop[:1]])
                ax.plot(closed @ right + i * spacing, closed @ up, color=TAPE_COLORS[name], lw=1.2)
            if view == views[0]:
                ax.text(i * spacing, -0.08, label, ha="center", va="top", fontsize=9)
        ax.set_xlim(-spacing * 0.55, spacing * (len(CASES) - 0.45))
        ax.set_ylim(-0.2, 2.05)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{view} view", fontsize=10, loc="left")
    fig.tight_layout()
    out = Path(__file__).resolve().parents[2] / "docs" / "img" / "phase1_lineup.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print("wrote", out)
