"""Generate an avatar from body measurements on the command line.

Examples (from the backend/ folder):
    python scripts/make_avatar.py --sex female --height 165 --bust 90 --waist 72 --hips 100
    python scripts/make_avatar.py --sex male --height 180 --bust 100 --waist 85 --out out/me --preview
    python scripts/make_avatar.py --sex female --height 165 --weight 62      # the rest is predicted
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tryon.body_model import BodyModel  # noqa: E402
from tryon.export import avatar_meshes, glb_bytes, obj_text  # noqa: E402
from tryon.fit import TOLERANCE_CM  # noqa: E402
from tryon.pipeline import fit_body  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sex", choices=["female", "male"], default="female")
    ap.add_argument("--height", type=float, required=True, help="cm")
    ap.add_argument("--weight", type=float, help="kg; measurements left out are then predicted (ANSUR II)")
    ap.add_argument("--bust", type=float, help="bust / chest girth, cm")
    ap.add_argument("--waist", type=float, help="natural waist girth, cm")
    ap.add_argument("--hips", type=float, help="hip girth at the fullest point, cm")
    ap.add_argument("--shoulder-width", type=float, help="shoulder tip to shoulder tip, cm")
    ap.add_argument("--inseam", type=float, help="crotch to floor, cm")
    ap.add_argument("--no-body-shape", action="store_true", help="do not apply the classified body-shape preset")
    ap.add_argument("--out", default="out/avatar", help="output path without extension")
    ap.add_argument("--preview", action="store_true", help="also render a PNG preview")
    args = ap.parse_args()

    given = {k: v for k, v in {
        "height": args.height, "bust": args.bust, "waist": args.waist, "hips": args.hips,
        "shoulder_width": args.shoulder_width, "inseam": args.inseam}.items() if v is not None}

    model = BodyModel()
    body = fit_body(model, args.sex, given, args.weight, body_shape=not args.no_body_shape)
    result = body.result

    print(f"{'measurement':<16}{'target':>9}{'avatar':>9}{'error':>8}")
    for name, achieved in result.achieved.items():
        target = result.targets.get(name)
        cols = f"{target:9.1f}{achieved:9.1f}{achieved - target:+8.2f}" if target else f"{'-':>9}{achieved:9.1f}"
        note = f"   predicted +-{body.predicted[name].sd:.1f}" if name in body.predicted else ""
        print(f"{name:<16}{cols}{note}")
    shape = body.body_shape
    applied = f", preset applied at {shape['amount']:.0%}" if shape["applied"] else ""
    print(f"\nbody shape: {shape['label']} ({shape['rule']}){applied}")
    print(f"solver: {result.method}, {result.evaluations} mesh evaluations, {result.seconds:.2f} s")
    print("shape parameters:", json.dumps(result.params.to_dict()))
    if not result.within_tolerance:
        print(f"WARNING: some measurements are off by more than {TOLERANCE_CM} cm "
              f"(parameters at their limit: {', '.join(result.at_limit) or 'none'})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".glb").write_bytes(glb_bytes(avatar_meshes(model, result.params), extras={"fit": body.to_dict()}))
    out.with_suffix(".obj").write_text(obj_text(model, result.params))
    written = [out.with_suffix(".glb"), out.with_suffix(".obj")]
    if args.preview:
        from tryon.preview import render_lineup

        render_lineup(model, [(f"{args.sex} {args.height:.0f} cm", result.params)], str(out.with_suffix(".png")),
                      views=("front", "side"))
        written.append(out.with_suffix(".png"))
    print("wrote", ", ".join(str(p) for p in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
