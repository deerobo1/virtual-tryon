import json
import struct

import numpy as np
from fastapi.testclient import TestClient

from tryon.api import app
from tryon.body_model import ShapeParams
from tryon.export import avatar_meshes, glb_bytes, obj_text

COMPONENT_SIZE = {5126: 4, 5125: 4}
TYPE_SIZE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def parse_glb(data: bytes) -> tuple[dict, bytes]:
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert (magic, version, length) == (0x46546C67, 2, len(data))
    json_len, json_type = struct.unpack_from("<II", data, 12)
    assert json_type == 0x4E4F534A and json_len % 4 == 0
    gltf = json.loads(data[20:20 + json_len])
    bin_len, bin_type = struct.unpack_from("<II", data, 20 + json_len)
    assert bin_type == 0x004E4942 and bin_len % 4 == 0
    return gltf, data[28 + json_len:28 + json_len + bin_len]


def test_glb_structure(model):
    meshes = avatar_meshes(model, ShapeParams(sex=0.0))
    gltf, blob = parse_glb(glb_bytes(meshes, extras={"hello": "world"}))
    assert gltf["scenes"][0]["extras"] == {"hello": "world"}
    assert [m["name"] for m in gltf["meshes"]] == ["body", "eyes"]
    for acc in gltf["accessors"]:
        view = gltf["bufferViews"][acc["bufferView"]]
        assert view["byteOffset"] % 4 == 0
        assert view["byteLength"] == acc["count"] * COMPONENT_SIZE[acc["componentType"]] * TYPE_SIZE[acc["type"]]
        assert view["byteOffset"] + view["byteLength"] <= len(blob)
    body = meshes[0]
    assert body.indices.max() < len(body.positions)
    assert abs(body.positions[:, 1].min()) < 1e-6          # standing on the ground plane
    assert 1.5 < body.positions[:, 1].max() < 1.7          # ~1.59 m tall, in metres


def test_obj_export(model):
    text = obj_text(model, ShapeParams(sex=1.0))
    assert text.count("\nv ") == model.n_body
    assert text.count("\nf ") == len(model.groups["body"].faces)


def test_api_endpoints():
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        defaults = client.get("/api/defaults", params={"sex": "male"}).json()
        assert 165 < defaults["height"] < 185

        body = {"sex": "female", "height": 167, "bust": 92, "waist": 74, "hips": 101}
        report = client.post("/api/fit", json=body).json()
        assert report["within_tolerance"]

        r = client.post("/api/avatar", json=body)
        assert r.status_code == 200 and r.headers["content-type"] == "model/gltf-binary"
        gltf, _ = parse_glb(r.content)
        extras = gltf["scenes"][0]["extras"]
        assert set(extras["tapes"]) == {"bust", "waist", "navel_waist", "hips"}
        assert np.isclose(extras["fit"]["achieved"]["waist"], 74, atol=0.5)

        assert client.post("/api/fit", json={"sex": "female", "height": 300}).status_code == 422
        assert client.post("/api/avatar.obj", json=body).text.startswith("# Virtual try-on avatar")
