"""Linear blend-shape body model built on the MakeHuman base mesh.

Every body this project produces is

    V(p) = V_base + sum_k  w_k(p) * Delta_k

where V_base is the MakeHuman base mesh, Delta_k are artist-made morph targets
(sparse per-vertex offsets) and w_k(p) are influences computed from a small set
of named shape parameters p (sex, height, weight, bust, waist, ...). Because
the mesh topology never changes, UVs, landmarks and garment shells defined on
the base mesh stay valid for every generated body.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "body_model.npz"

RACES = ("african", "asian", "caucasian")


def _measure(*names: str) -> list[tuple[str, str]]:
    return [(f"measure/measure-{n}-decr", f"measure/measure-{n}-incr") for n in names]


# Signed local parameters in [-1, 1]: 0 is the average body, +1 / -1 apply the
# (incr, decr) target pair at full strength. These targets are the same for both sexes.
SIGNED_PARAMS: dict[str, list[tuple[str, str]]] = {
    "bust": _measure("bust-circ"),
    "underbust": _measure("underbust-circ"),
    "waist": _measure("waist-circ"),
    "belly": [("stomach/stomach-pregnant-decr", "stomach/stomach-pregnant-incr")],
    "hips": _measure("hips-circ"),
    "shoulders": _measure("shoulder-dist"),
    "torso_length": _measure("napetowaist-dist"),
    "waist_to_hip": _measure("waisttohip-dist"),
    "neck": _measure("neck-circ"),
    "upper_arm": _measure("upperarm-circ"),
    "arm_length": _measure("upperarm-length", "lowerarm-length"),
    "thigh": _measure("thigh-circ"),
    "leg_length": _measure("upperleg-height", "lowerleg-height"),
    "calf": _measure("calf-circ"),
}
# Whole-body parameters in [-1, 1] whose targets differ between the female and male bodies.
MACRO_PARAMS = ("height", "weight", "muscle", "cup")
# Fashion body-shape presets in [0, 1] (MakeHuman "elvs" body shapes) per sex.
BODY_SHAPES: dict[str, dict[str, str]] = {
    "apple": {"female": "fem-apple", "male": "man-apple"},
    "pear": {"female": "fem-triangle", "male": "man-triangle"},
    "hourglass": {"female": "fem-full-hourglass"},
    "rectangle": {"female": "fem-rectangle", "male": "man-rectangle"},
    "inverted_triangle": {"female": "fem-invert-triangle", "male": "man-invert-triangle"},
    "trapezoid": {"male": "man-trapezoid"},
}
PARAM_NAMES = MACRO_PARAMS + tuple(SIGNED_PARAMS) + tuple(BODY_SHAPES)

LANDMARK_NAMES = ("crotch", "hips", "waist", "navel", "bust", "shoulder_l", "shoulder_r")


@dataclass
class ShapeParams:
    """Named shape parameters. `sex` is 0 for female and 1 for male (blendable)."""

    sex: float = 0.0
    values: dict[str, float] = field(default_factory=dict)

    def get(self, name: str) -> float:
        return float(self.values.get(name, 0.0))

    def to_dict(self) -> dict:
        return {"sex": self.sex, **{k: round(v, 4) for k, v in self.values.items() if v != 0.0}}


@dataclass
class MeshGroup:
    faces: np.ndarray      # (F, 4) quad vertex indices into the full vertex array
    face_uvs: np.ndarray   # (F, 4) indices into BodyModel.uvs

    @property
    def triangles(self) -> np.ndarray:
        """Split each quad (a, b, c, d) into triangles (a, b, c) and (a, c, d)."""
        return np.concatenate([self.faces[:, [0, 1, 2]], self.faces[:, [0, 2, 3]]])


class BodyModel:
    def __init__(self, path: str | Path = DEFAULT_MODEL_PATH):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `python scripts/build_body_model.py` first")
        data = np.load(path)
        self.meta = json.loads(str(data["meta"]))
        self.base = data["vertices"].astype(np.float64)       # (N, 3) in decimetres
        self.uvs = data["uvs"].astype(np.float64)
        self.groups = {g: MeshGroup(data[f"faces/{g}"], data[f"face_uvs/{g}"]) for g in self.meta["groups"]}

        self.target_names = [str(n) for n in data["target_names"]]
        self._target_index = {n: k for k, n in enumerate(self.target_names)}
        # Densify the sparse targets once: deltas[k] is a full (N*3,) offset vector,
        # so blending all targets is a single matrix-vector product.
        offsets, idx, delta = data["target_offsets"], data["target_indices"], data["target_deltas"]
        self.deltas = np.zeros((len(self.target_names), self.base.size), np.float64)
        for k in range(len(self.target_names)):
            rows = slice(offsets[k], offsets[k + 1])
            self.deltas[k].reshape(-1, 3)[idx[rows]] = delta[rows]

        self.body_triangles = self.groups["body"].triangles
        self.body_vertex_ids = np.unique(self.groups["body"].faces)
        # MakeHuman stores the skin vertices first (0 .. n_body-1), helpers after them.
        self.n_body = int(self.body_vertex_ids.max()) + 1
        assert len(self.body_vertex_ids) == self.n_body
        self._body_deltas = np.ascontiguousarray(self.deltas[:, : 3 * self.n_body])
        self.landmarks = {n: int(data[f"landmarks/{n}"]) for n in LANDMARK_NAMES if f"landmarks/{n}" in data}

        # MakeHuman's default skeleton. A joint is the mean of a few base-mesh vertices, so it
        # follows every body shape; skinning weights say how much each bone moves each vertex.
        if "rig/joint_names" in data:
            names, offsets, idx = [str(n) for n in data["rig/joint_names"]], data["rig/joint_offsets"], data["rig/joint_indices"]
            self.joints = {n: idx[offsets[k]: offsets[k + 1]] for k, n in enumerate(names)}
            self.bone_names = [str(b) for b in data["rig/bone_names"]]
            self.bones = {b: (names[h], names[t]) for b, h, t in
                          zip(self.bone_names, data["rig/bone_head"], data["rig/bone_tail"])}
            self.vertex_bone = data["rig/vertex_bone"].astype(np.int64)
            self._weights = (data["rig/weight_vertex"], data["rig/weight_bone"], data["rig/weight_value"])

    # ------------------------------------------------------------------ influences
    def influences(self, params: ShapeParams) -> np.ndarray:
        """Map named shape parameters to one weight per morph target."""
        w = np.zeros(len(self.target_names))
        sex_w = {"female": 1.0 - params.sex, "male": params.sex}

        def add(name: str, amount: float) -> None:
            w[self._target_index[name]] += amount

        def signed(value: float) -> tuple[float, float]:
            return max(-value, 0.0), max(value, 0.0)   # (decr / min amount, incr / max amount)

        for sex, s in sex_w.items():
            if s == 0.0:
                continue
            for race in RACES:  # equal ethnic mix gives a neutral "average" adult
                add(f"macrodetails/{race}-{sex}-young", s / len(RACES))
            lo, hi = signed(params.get("height"))
            add(f"macrodetails/height/{sex}-young-averagemuscle-averageweight-minheight", s * lo)
            add(f"macrodetails/height/{sex}-young-averagemuscle-averageweight-maxheight", s * hi)
            lo, hi = signed(params.get("weight"))
            add(f"macrodetails/universal-{sex}-young-averagemuscle-minweight", s * lo)
            add(f"macrodetails/universal-{sex}-young-averagemuscle-maxweight", s * hi)
            lo, hi = signed(params.get("muscle"))
            add(f"macrodetails/universal-{sex}-young-minmuscle-averageweight", s * lo)
            add(f"macrodetails/universal-{sex}-young-maxmuscle-averageweight", s * hi)

        lo, hi = signed(params.get("cup"))
        add("breast/female-young-averagemuscle-averageweight-mincup-averagefirmness", sex_w["female"] * lo)
        add("breast/female-young-averagemuscle-averageweight-maxcup-averagefirmness", sex_w["female"] * hi)

        for pname, pairs in SIGNED_PARAMS.items():
            lo, hi = signed(params.get(pname))
            for decr, incr in pairs:
                add(decr, lo)
                add(incr, hi)

        for pname, per_sex in BODY_SHAPES.items():
            amount = min(max(params.get(pname), 0.0), 1.0)
            for sex, shape in per_sex.items():
                add(f"bodyshapes/bodyshapes-elvs-{shape}", sex_w[sex] * amount)
        return w

    def influence_basis(self) -> dict[str, dict]:
        """influences() as data, so the browser can evaluate it without a copy of the code.

        For a pure sex (0 or 1) every parameter adds its own term, linear in its
        positive part and in its negative part, so per sex

            w = base + sum_p  up[p] * max(p, 0) + down[p] * max(-p, 0)

        and a blended sex mixes the two results linearly: w = (1-s) w_female + s w_male.
        Only non-zero entries are kept: {target index: weight}.
        """
        def sparse(w: np.ndarray) -> dict[int, float]:
            return {int(k): round(float(w[k]), 6) for k in np.flatnonzero(np.abs(w) > 1e-9)}

        basis = {}
        for name, sex in (("female", 0.0), ("male", 1.0)):
            base = self.influences(ShapeParams(sex))
            basis[name] = {
                "base": sparse(base),
                "up": {p: sparse(self.influences(ShapeParams(sex, {p: 1.0})) - base) for p in PARAM_NAMES},
                "down": {p: sparse(self.influences(ShapeParams(sex, {p: -1.0})) - base) for p in PARAM_NAMES},
            }
        return basis

    # ------------------------------------------------------------------ geometry
    def vertices(self, params: ShapeParams | None = None, influences: np.ndarray | None = None,
                 body_only: bool = False) -> np.ndarray:
        """Deformed vertex positions (N, 3) in decimetres.

        With body_only=True only the skin vertices (which come first in the array)
        are blended - enough for measuring, and faster inside the fitting loop.
        """
        if influences is None:
            influences = self.influences(params or ShapeParams())
        deltas = self._body_deltas if body_only else self.deltas
        out = self.base[: deltas.shape[1] // 3].ravel().copy()
        for k in np.flatnonzero(influences):   # usually ~12 of the 72 targets are active
            out += influences[k] * deltas[k]
        return out.reshape(-1, 3)

    # ------------------------------------------------------------------ skeleton
    def joint(self, vertices: np.ndarray, name: str) -> np.ndarray:
        """Position of a skeleton joint (e.g. "lowerarm01.L____head", the left elbow) on a deformed body."""
        return vertices[self.joints[name]].mean(axis=0)

    def bone_weight(self, prefixes: tuple[str, ...]) -> np.ndarray:
        """Per-vertex sum of the skinning weights of all bones whose name starts with one of `prefixes`."""
        bones = np.array([b.startswith(prefixes) for b in self.bone_names])
        v, b, w = self._weights
        out = np.zeros(len(self.base))
        np.add.at(out, v[bones[b]], w[bones[b]])
        return out

    def mirror_vertex(self, v: int) -> int:
        """Index of the vertex mirrored across the X=0 plane (the base mesh is symmetric)."""
        target = self.base[v] * np.array([-1.0, 1.0, 1.0])
        ids = self.body_vertex_ids
        return int(ids[np.argmin(np.linalg.norm(self.base[ids] - target, axis=1))])


def vertex_normals(vertices: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals for a quad mesh.

    For a quad (a, b, c, d) the cross product of its diagonals (c - a) x (d - b)
    points along the face normal with length 2 * area, so summing it into each
    corner vertex weights larger faces more.
    """
    a, b, c, d = (vertices[quads[:, i]] for i in range(4))
    face_n = np.cross(c - a, d - b)
    n = np.zeros_like(vertices)
    for i in range(4):
        np.add.at(n, quads[:, i], face_n)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(length > 0, length, 1.0)
