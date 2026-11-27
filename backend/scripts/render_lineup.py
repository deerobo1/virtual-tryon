"""Render the Phase 1 report figure: a range of fitted bodies with their tape lines.

Usage (from the backend/ folder):
    python scripts/render_lineup.py            # writes ../docs/img/phase1_lineup.png
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tryon.body_model import BodyModel  # noqa: E402
from tryon.fit import fit_measurements  # noqa: E402
from tryon.preview import render_lineup  # noqa: E402

CASES = [
    ("F 155 petite", 0, dict(height=155, bust=82, waist=62, hips=88)),
    ("F 165 average", 0, dict(height=165, bust=90, waist=72, hips=100)),
    ("F 170 plus", 0, dict(height=170, bust=108, waist=92, hips=115)),
    ("F 178 slim", 0, dict(height=178, bust=86, waist=64, hips=92)),
    ("M 172 heavy", 1, dict(height=172, bust=112, waist=102, hips=108)),
    ("M 178 average", 1, dict(height=178, bust=100, waist=85, hips=98)),
    ("M 188 slim", 1, dict(height=188, bust=96, waist=80, hips=96)),
]

if __name__ == "__main__":
    model = BodyModel()
    bodies = []
    for label, sex, targets in CASES:
        result = fit_measurements(model, sex, targets)
        worst = max(abs(e) for e in result.errors.values())
        print(f"{label:<16} max error {worst:.2f} cm  ({result.method}, {result.seconds:.2f} s)")
        bodies.append((label, result.params))
    out = Path(__file__).resolve().parents[2] / "docs" / "img" / "phase1_lineup.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    render_lineup(model, bodies, str(out))
    print("wrote", out)
