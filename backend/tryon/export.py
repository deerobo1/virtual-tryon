"""Turn a deformed body into renderable meshes and write them as glTF binary (.glb) or OBJ.

glTF stores one UV per vertex, but the MakeHuman mesh has UV seams where one
3D vertex has several UVs. We therefore split vertices: every distinct
(vertex, uv) pair becomes its own glTF vertex. Normals are computed *before*
the split, on the welded mesh, so lighting stays smooth across the seams.

Two kinds of file are written:
  * a fitted avatar: the deformed vertices baked into plain meshes;
  * the morphable model (Phase 2): the base mesh plus all 72 targets as glTF
    morph targets, so the viewer blends V = V_base + sum_k w_k Delta_k in the
    vertex shader. Targets only move part of the mesh, so each one is stored as
    a sparse accessor (indices + values of the vertices that move).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field

import numpy as np

from .body_model import BODY_SHAPES, PARAM_NAMES, BodyModel, ShapeParams, vertex_normals

DM_TO_M = 0.1


@dataclass
class RenderMesh:
    name: str
    positions: np.ndarray   # (n, 3) float32, metres
    normals: np.ndarray     # (n, 3) float32
    uvs: np.ndarray         # (n, 2) float32, glTF convention (v grows downwards)
    indices: np.ndarray     # (m,) uint32, triangle list
    color: tuple[float, float, float, float]
    roughness: float = 0.6
    metallic: float = 0.0
    # Morph targets: per target, (n, 3) position and (optionally) normal offsets.
    target_names: list[str] = field(default_factory=list)
    morph_positions: list[np.ndarray] = field(default_factory=list)
    morph_normals: list[np.ndarray] = field(default_factory=list)
    # Application-specific vertex attributes (glTF requires a leading underscore), float32 (n,) or (n, k).
    extra_attributes: dict[str, np.ndarray] = field(default_factory=dict)


def srgb_to_linear(c: float) -> float:
    """glTF colour factors are linear; colours picked on screen are sRGB-encoded."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


# Material defaults for Phase 1 (sRGB colour, roughness); Phase 2 replaces these with custom shaders.
GROUP_STYLE = {
    "body": ("body", (0.80, 0.62, 0.52), 0.55),
    "eyes": ("eyes", (0.12, 0.09, 0.07), 0.15),
}
GROUPS_OF = {"body": ["body"], "eyes": ["helper-l-eye", "helper-r-eye"]}


def placed_vertices(model: BodyModel, params: ShapeParams) -> np.ndarray:
    """Deformed vertices in metres, translated so the soles touch the ground plane y = 0."""
    V = model.vertices(params)
    floor = V[model.body_vertex_ids, 1].min()
    return (V - np.array([0.0, floor, 0.0])) * DM_TO_M


@dataclass
class SeamSplit:
    quads: np.ndarray       # (F, 4) welded vertex indices
    vid: np.ndarray         # (n,) welded vertex of each output vertex
    uvs: np.ndarray         # (n, 2) glTF convention
    triangles: np.ndarray   # (2F, 3) output vertex indices


def seam_split(model: BodyModel, part: str) -> SeamSplit:
    """Split at UV seams: one output vertex per distinct (vertex index, uv index) corner."""
    groups = [model.groups[g] for g in GROUPS_OF[part]]
    quads = np.concatenate([g.faces for g in groups])
    quad_uvs = np.concatenate([g.face_uvs for g in groups])
    corner_keys = quads.astype(np.int64) * len(model.uvs) + quad_uvs
    keys, remap = np.unique(corner_keys.ravel(), return_inverse=True)
    vid, uvid = keys // len(model.uvs), keys % len(model.uvs)
    q = remap.reshape(-1, 4)
    uv = model.uvs[uvid].copy()
    uv[:, 1] = 1.0 - uv[:, 1]           # OBJ: v up from the bottom, glTF: v down from the top
    return SeamSplit(quads, vid, uv, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))


def _styled(part: str, split: SeamSplit, positions: np.ndarray, normals: np.ndarray,
            **morph) -> RenderMesh:
    name, srgb, roughness = GROUP_STYLE[part]
    color = (*(srgb_to_linear(c) for c in srgb), 1.0)
    return RenderMesh(name=name, positions=positions.astype(np.float32), normals=normals.astype(np.float32),
                      uvs=split.uvs.astype(np.float32), indices=split.triangles.ravel().astype(np.uint32),
                      color=color, roughness=roughness, **morph)


def render_mesh(model: BodyModel, vertices: np.ndarray, part: str) -> RenderMesh:
    split = seam_split(model, part)
    normals = vertex_normals(vertices, split.quads)
    return _styled(part, split, vertices[split.vid], normals[split.vid])


def avatar_meshes(model: BodyModel, params: ShapeParams, parts=("body", "eyes")) -> list[RenderMesh]:
    vertices = placed_vertices(model, params)
    return [render_mesh(model, vertices, p) for p in parts]


# ---------------------------------------------------------------- morphable model
def morph_mesh(model: BodyModel, part: str) -> RenderMesh:
    """The base mesh of one part with all of the model's targets as morph targets.

    Position offsets are exact, because the model is linear in the weights.
    Normals are not: each normal offset is the glTF-style secant
    n(V_base + Delta_k) - n(V_base), which gives a mean error below 2 degrees on
    typical bodies. The viewer re-anchors the normals exactly whenever the body
    stops changing (see frontend/src/morph.js).
    """
    split = seam_split(model, part)
    V0 = model.base
    n0 = vertex_normals(V0, split.quads)
    d_pos, d_nrm = [], []
    for k in range(len(model.target_names)):
        delta = model.deltas[k].reshape(-1, 3)
        d_pos.append((delta[split.vid] * DM_TO_M).astype(np.float32))
        d_nrm.append((vertex_normals(V0 + delta, split.quads) - n0)[split.vid].astype(np.float32))
    return _styled(part, split, V0[split.vid] * DM_TO_M, n0[split.vid],
                   target_names=list(model.target_names), morph_positions=d_pos, morph_normals=d_nrm)


def extreme_vertices(model: BodyModel, split: SeamSplit, band_dm: float = 0.5) -> tuple[list[int], list[int]]:
    """Output vertices near the soles and near the top of the head (within `band_dm` on the base mesh).

    The lowest and highest vertex of any body lie in these sets, so the viewer can
    find the floor and the height of a morphed body from a few hundred vertices.
    """
    y = model.base[split.vid, 1]
    body_y = model.base[model.body_vertex_ids, 1]
    in_body = split.vid < model.n_body
    low = np.flatnonzero(in_body & (y < body_y.min() + band_dm))
    high = np.flatnonzero(in_body & (y > body_y.max() - band_dm))
    return low.tolist(), high.tolist()


def morph_model_glb(model: BodyModel) -> bytes:
    """Body + eyes with morph targets; everything the viewer needs to evaluate weights rides in extras."""
    meshes = [morph_mesh(model, part) for part in ("body", "eyes")]
    floor_vertices, top_vertices = extreme_vertices(model, seam_split(model, "body"))
    params = [{"name": p, "min": 0.0 if p in BODY_SHAPES else -1.0, "max": 1.0,
               "sexes": list(BODY_SHAPES[p]) if p in BODY_SHAPES else ["female"] if p == "cup" else ["female", "male"]}
              for p in PARAM_NAMES]
    extras = {"morph": {
        "units": "metres; positions are the MakeHuman base mesh, the viewer puts the soles on y = 0",
        "params": params,
        "influence": model.influence_basis(),
        "floor_vertices": floor_vertices,
        "top_vertices": top_vertices,
    }}
    return glb_bytes(meshes, extras=extras)


# ---------------------------------------------------------------- glTF binary
_FLOAT, _UINT = 5126, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963


def glb_bytes(meshes: list[RenderMesh], extras: dict | None = None) -> bytes:
    """Serialise meshes to a single .glb (JSON chunk + binary chunk), glTF 2.0."""
    blob = bytearray()
    views, accessors = [], []

    def view(data: bytes, target: int | None) -> int:
        blob.extend(b"\0" * (-len(blob) % 4))           # every view starts 4-byte aligned
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target is not None:                            # views holding sparse data have no target
            v["target"] = target
        views.append(v)
        blob.extend(data)
        return len(views) - 1

    def add(array: np.ndarray, target: int, component: int, kind: str, bounds: bool = False) -> int:
        acc = {"bufferView": view(np.ascontiguousarray(array).tobytes(), target),
               "componentType": component, "count": len(array), "type": kind}
        if bounds:                                        # POSITION accessors must carry min/max
            acc["min"], acc["max"] = array.min(axis=0).tolist(), array.max(axis=0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    def add_offsets(array: np.ndarray, eps: float, bounds: bool = False) -> int:
        """A morph-target attribute. Only rows that move are stored (sparse) when that is smaller;
        an accessor with neither bufferView nor sparse reads as all zeros."""
        rows = np.flatnonzero(np.abs(array).max(axis=1) > eps)
        acc = {"componentType": _FLOAT, "count": len(array), "type": "VEC3"}
        if len(rows) * 16 >= array.nbytes:                # 4-byte index + 12-byte value per row
            acc["bufferView"] = view(np.ascontiguousarray(array).tobytes(), _ARRAY_BUFFER)
        elif len(rows):
            acc["sparse"] = {"count": len(rows),
                             "indices": {"bufferView": view(rows.astype(np.uint32).tobytes(), None), "componentType": _UINT},
                             "values": {"bufferView": view(np.ascontiguousarray(array[rows]).tobytes(), None)}}
        if bounds:
            dense = np.zeros_like(array)
            dense[rows] = array[rows]
            acc["min"], acc["max"] = dense.min(axis=0).tolist(), dense.max(axis=0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    gl_meshes, materials, nodes = [], [], []
    for i, m in enumerate(meshes):
        attributes = {
            "POSITION": add(m.positions, _ARRAY_BUFFER, _FLOAT, "VEC3", bounds=True),
            "NORMAL": add(m.normals, _ARRAY_BUFFER, _FLOAT, "VEC3"),
            "TEXCOORD_0": add(m.uvs, _ARRAY_BUFFER, _FLOAT, "VEC2"),
        }
        for name, values in m.extra_attributes.items():
            kind = "SCALAR" if values.ndim == 1 else f"VEC{values.shape[1]}"
            attributes[name] = add(values.astype(np.float32), _ARRAY_BUFFER, _FLOAT, kind)
        indices = add(m.indices, _ELEMENT_ARRAY_BUFFER, _UINT, "SCALAR")
        materials.append({"name": m.name, "pbrMetallicRoughness": {
            "baseColorFactor": list(m.color), "metallicFactor": m.metallic, "roughnessFactor": m.roughness}})
        primitive = {"attributes": attributes, "indices": indices, "material": i}
        mesh = {"name": m.name, "primitives": [primitive]}
        if m.target_names:
            primitive["targets"] = [{"POSITION": add_offsets(dp, 1e-7, bounds=True)} for dp in m.morph_positions]
            for target, dn in zip(primitive["targets"], m.morph_normals):
                target["NORMAL"] = add_offsets(dn, 1e-4)
            mesh["weights"] = [0.0] * len(m.target_names)
            mesh["extras"] = {"targetNames": m.target_names}   # three.js: mesh.morphTargetDictionary
        gl_meshes.append(mesh)
        nodes.append({"name": m.name, "mesh": i})

    scene = {"name": "avatar", "nodes": list(range(len(nodes)))}
    if extras:
        scene["extras"] = extras                          # three.js exposes this as scene.userData
    gltf = {
        "asset": {"version": "2.0", "generator": "ICG virtual try-on (tryon/export.py)"},
        "scene": 0, "scenes": [scene], "nodes": nodes, "meshes": gl_meshes, "materials": materials,
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
    }
    json_chunk = json.dumps(gltf, separators=(",", ":")).encode()
    json_chunk += b" " * (-len(json_chunk) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))

    total = 12 + 8 + len(json_chunk) + 8 + len(blob)
    return b"".join([
        struct.pack("<III", 0x46546C67, 2, total),            # "glTF", version 2, file length
        struct.pack("<II", len(json_chunk), 0x4E4F534A), json_chunk,   # "JSON"
        struct.pack("<II", len(blob), 0x004E4942), bytes(blob),        # "BIN\0"
    ])


# ---------------------------------------------------------------- OBJ
def obj_text(model: BodyModel, params: ShapeParams) -> str:
    """The body as a quad OBJ in metres (keeps MakeHuman's UV layout), for Blender/MeshLab."""
    V = placed_vertices(model, params)[: model.n_body]
    body = model.groups["body"]
    used_uv = np.unique(body.face_uvs)
    uv_index = np.zeros(len(model.uvs), np.int64)
    uv_index[used_uv] = np.arange(1, len(used_uv) + 1)

    lines = ["# Virtual try-on avatar", f"# params: {json.dumps(params.to_dict())}"]
    lines += [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in V]
    lines += [f"vt {u:.5f} {v:.5f}" for u, v in model.uvs[used_uv]]
    lines += ["f " + " ".join(f"{v + 1}/{uv_index[t]}" for v, t in zip(fv, ft))
              for fv, ft in zip(body.faces, body.face_uvs)]
    return "\n".join(lines) + "\n"
