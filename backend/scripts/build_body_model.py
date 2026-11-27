"""Download the MakeHuman base mesh + morph targets and compile them into one .npz.

The MakeHuman assets (mesh and targets) are released under CC0, so we can ship
the compiled file with the project. Downloads are pinned to a fixed commit so
both team members always get identical data.

Usage (from the backend/ folder):
    python scripts/build_body_model.py
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

MH_COMMIT = "a8bc2d54ff0ac92e78ff71431b1023eda42bf482"
MH_RAW = f"https://raw.githubusercontent.com/makehumancommunity/makehuman/{MH_COMMIT}/makehuman/data"
# Default skeleton (CC0): joints are averages of base-mesh vertices, so they follow every
# body shape; the skinning weights tell which bone each vertex belongs to. Garments use both.
RIG_FILES = ["rigs/default.mhskel", "rigs/default_weights.mhw"]
MH_LICENSE = f"https://raw.githubusercontent.com/makehumancommunity/makehuman/{MH_COMMIT}/LICENSE.ASSETS.md"

BACKEND = Path(__file__).resolve().parents[1]
RAW_DIR = BACKEND / "data" / "raw" / "makehuman"
OUT_FILE = BACKEND / "data" / "body_model.npz"

# Mesh groups we keep. "body" is the skin; the helpers are shells that MakeHuman
# deforms together with the body (tights/skirt become garment shells later).
KEEP_GROUPS = ["body", "helper-l-eye", "helper-r-eye", "helper-tights", "helper-skirt", "helper-hair"]

SEXES = ["female", "male"]
RACES = ["african", "asian", "caucasian"]
BODY_SHAPES = {
    "female": ["apple", "triangle", "full-hourglass", "rectangle", "invert-triangle"],
    "male": ["apple", "triangle", "rectangle", "invert-triangle", "trapezoid"],
}
MEASURES = [
    "bust-circ", "underbust-circ", "waist-circ", "hips-circ", "frontchest-dist",
    "shoulder-dist", "napetowaist-dist", "waisttohip-dist", "neck-circ", "neck-height",
    "upperarm-circ", "upperarm-length", "lowerarm-length", "wrist-circ",
    "thigh-circ", "upperleg-height", "knee-circ", "calf-circ", "lowerleg-height", "ankle-circ",
]


def target_paths() -> list[str]:
    """MakeHuman target files (relative to data/targets, without extension)."""
    paths = []
    for sex in SEXES:
        for race in RACES:
            paths.append(f"macrodetails/{race}-{sex}-young")
        for w in ("min", "max"):
            paths.append(f"macrodetails/universal-{sex}-young-averagemuscle-{w}weight")
            paths.append(f"macrodetails/universal-{sex}-young-{w}muscle-averageweight")
            paths.append(f"macrodetails/height/{sex}-young-averagemuscle-averageweight-{w}height")
    for cup in ("min", "max"):
        paths.append(f"breast/female-young-averagemuscle-averageweight-{cup}cup-averagefirmness")
    for sex, shapes in BODY_SHAPES.items():
        prefix = "fem" if sex == "female" else "man"
        for shape in shapes:
            paths.append(f"bodyshapes/bodyshapes-elvs-{prefix}-{shape}")
    for d in ("decr", "incr"):
        paths.append(f"stomach/stomach-pregnant-{d}")
    for m in MEASURES:
        for d in ("decr", "incr"):
            paths.append(f"measure/measure-{m}-{d}")
    return paths


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url.split('/makehuman/data/')[-1]}")
    with urllib.request.urlopen(url, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def parse_obj(path: Path):
    """Minimal OBJ reader: vertices, uvs and per-group quad faces (vertex + uv indices)."""
    verts, uvs = [], []
    groups: dict[str, tuple[list, list]] = {}
    current = None
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            uvs.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("g "):
            current = line.split()[1]
            groups.setdefault(current, ([], []))
        elif line.startswith("f "):
            corners = [c.split("/") for c in line.split()[1:]]
            if len(corners) != 4:
                raise ValueError("expected a pure quad mesh")
            groups[current][0].append([int(c[0]) - 1 for c in corners])
            groups[current][1].append([int(c[1]) - 1 for c in corners])
    return np.array(verts, np.float32), np.array(uvs, np.float32), groups


def parse_target(path: Path):
    """A .target file lists sparse vertex offsets: `index dx dy dz` per line."""
    rows = [line.split() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    if not rows:  # some MakeHuman targets are intentionally empty
        return np.zeros(0, np.int32), np.zeros((0, 3), np.float32)
    idx = np.array([int(r[0]) for r in rows], np.int32)
    delta = np.array([[float(x) for x in r[1:4]] for r in rows], np.float32)
    return idx, delta


def rig_arrays(n_vertices: int) -> dict[str, np.ndarray]:
    """Skeleton joints (CSR: joint j owns rig/joint_indices[offsets[j]:offsets[j+1]]), bones and,
    for every vertex, the bone with the largest skinning weight (-1 if unweighted) and that weight."""
    skel = json.loads(download(f"{MH_RAW}/{RIG_FILES[0]}", RAW_DIR / RIG_FILES[0]).read_text())
    weights = json.loads(download(f"{MH_RAW}/{RIG_FILES[1]}", RAW_DIR / RIG_FILES[1]).read_text())["weights"]

    joint_names = sorted(skel["joints"])
    offsets = np.cumsum([0] + [len(skel["joints"][j]) for j in joint_names])
    bone_names = sorted(skel["bones"])
    best_bone = np.full(n_vertices, -1, np.int16)
    best_weight = np.zeros(n_vertices, np.float32)
    triplets = []                                   # (vertex, bone, weight): the full sparse weights
    for b, bone in enumerate(bone_names):
        for v, w in weights.get(bone, []):
            triplets.append((v, b, w))
            if w > best_weight[v]:
                best_bone[v], best_weight[v] = b, w
    tv, tb, tw = np.array(triplets).T
    joint_index = {j: k for k, j in enumerate(joint_names)}
    return {
        "rig/joint_names": np.array(joint_names),
        "rig/joint_offsets": offsets.astype(np.int64),
        "rig/joint_indices": np.concatenate([skel["joints"][j] for j in joint_names]).astype(np.int32),
        "rig/bone_names": np.array(bone_names),
        "rig/bone_head": np.array([joint_index[skel["bones"][b]["head"]] for b in bone_names], np.int32),
        "rig/bone_tail": np.array([joint_index[skel["bones"][b]["tail"]] for b in bone_names], np.int32),
        "rig/vertex_bone": best_bone,
        "rig/vertex_bone_weight": best_weight,
        "rig/weight_vertex": tv.astype(np.int32),
        "rig/weight_bone": tb.astype(np.int16),
        "rig/weight_value": tw.astype(np.float32),
    }


def main() -> int:
    print(f"MakeHuman assets @ {MH_COMMIT[:10]}")
    download(MH_LICENSE, RAW_DIR / "LICENSE.ASSETS.md")
    verts, uvs, groups = parse_obj(download(f"{MH_RAW}/3dobjs/base.obj", RAW_DIR / "3dobjs/base.obj"))

    arrays: dict[str, np.ndarray] = {"vertices": verts, "uvs": uvs}
    for g in KEEP_GROUPS:
        faces, face_uvs = groups[g]
        arrays[f"faces/{g}"] = np.array(faces, np.int32)
        arrays[f"face_uvs/{g}"] = np.array(face_uvs, np.int32)

    names, offsets, all_idx, all_delta = [], [0], [], []
    for rel in target_paths():
        idx, delta = parse_target(download(f"{MH_RAW}/targets/{rel}.target", RAW_DIR / "targets" / f"{rel}.target"))
        names.append(rel)
        all_idx.append(idx)
        all_delta.append(delta)
        offsets.append(offsets[-1] + len(idx))
    # Targets are stored CSR-style: target k owns rows offsets[k]:offsets[k+1].
    arrays["target_names"] = np.array(names)
    arrays["target_offsets"] = np.array(offsets, np.int64)
    arrays["target_indices"] = np.concatenate(all_idx)
    arrays["target_deltas"] = np.concatenate(all_delta)
    arrays.update(rig_arrays(len(verts)))

    meta = {
        "source": "MakeHuman 1.x system assets (CC0 1.0)",
        "commit": MH_COMMIT,
        "units": "decimetres, +Y up, model faces +Z",
        "groups": KEEP_GROUPS,
        "rig": "MakeHuman default skeleton (CC0 1.0)",
    }
    arrays["meta"] = np.array(json.dumps(meta))

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_FILE, **arrays)

    # Second pass: landmarks are found by measuring the compiled model itself.
    sys.path.insert(0, str(BACKEND))
    from tryon.body_model import BodyModel
    from tryon.measure import find_landmarks

    landmarks = find_landmarks(BodyModel(OUT_FILE))
    print("landmarks:", landmarks)
    arrays.update({f"landmarks/{name}": np.array(v, np.int32) for name, v in landmarks.items()})
    np.savez_compressed(OUT_FILE, **arrays)
    print(f"wrote {OUT_FILE.relative_to(BACKEND)}  ({OUT_FILE.stat().st_size / 1e6:.1f} MB, "
          f"{len(verts)} vertices, {len(names)} targets)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
