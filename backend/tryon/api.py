"""HTTP API used by the web viewer.

Run from the backend/ folder:
    uvicorn tryon.api:app --reload --port 8000
"""

from __future__ import annotations

import gzip
import json
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock, Thread
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, field_validator

from .body_model import BODY_SHAPES, PARAM_NAMES, BodyModel, ShapeParams
from .export import DM_TO_M, avatar_meshes, glb_bytes, morph_model_glb, obj_text
from .fit import sensitivities
from .garment.inpaint import warm_up as inpaint_warm_up
from .garment.models import session
from .garment.process import (Garment, GarmentPhoto, analyse_photo, edit_outline, garment_glb, garment_positions,
                              make_garment, plain_garment, turn_photo)
from .measure import measure, tape_loops
from .pipeline import SEX, BodyFit, fit_body
from .predict import complete_targets, get_predictor
from .shape import classify_body_shape


@lru_cache(maxsize=1)
def get_model() -> BodyModel:
    return BodyModel()


@lru_cache(maxsize=1)
def morph_model_gz() -> bytes:
    return gzip.compress(morph_model_glb(get_model()), compresslevel=6)


@asynccontextmanager
async def lifespan(_: FastAPI):
    model = get_model()
    for sex in SEX.values():   # precompute the solver's sensitivity matrices once
        sensitivities(model, sex)
    get_predictor()
    morph_model_gz()
    for name in ("u2net.onnx", "clip-vit-b32-vision-q.onnx"):   # load the networks once, if downloaded
        session(name)
    Thread(target=inpaint_warm_up, daemon=True).start()          # LaMa's first run is slow: do it in the background
    yield


app = FastAPI(title="ICG Virtual Try-On API", version="0.2.0", lifespan=lifespan)


class BodyRequest(BaseModel):
    """Body measurements in centimetres. Only height is required."""

    sex: Literal["female", "male"] = "female"
    height: float = Field(..., ge=135, le=210)
    weight: float | None = Field(None, ge=35, le=200, description="kg; if given, empty measurements are predicted")
    bust: float | None = Field(None, ge=60, le=160, description="bust / chest girth")
    waist: float | None = Field(None, ge=50, le=150, description="natural waist girth")
    navel_waist: float | None = Field(None, ge=50, le=160, description="waist girth at the navel (ANSUR II)")
    hips: float | None = Field(None, ge=70, le=160, description="hip girth at the fullest point")
    shoulder_width: float | None = Field(None, ge=28, le=55)
    inseam: float | None = Field(None, ge=55, le=100)
    body_shape: bool = Field(True, description="classify the body shape and apply the matching preset")
    shape_strength: float = Field(0.5, ge=0, le=1)

    def given(self) -> dict[str, float]:
        skip = {"sex", "weight", "body_shape", "shape_strength"}
        return {k: v for k, v in self.model_dump(exclude=skip).items() if v is not None}


class ShapeRequest(BaseModel):
    """A body given directly by its shape parameters (the viewer's sliders)."""

    sex: float = Field(0.0, ge=0, le=1, description="0 female .. 1 male")
    params: dict[str, float] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def known_and_in_range(cls, params: dict[str, float]) -> dict[str, float]:
        unknown = set(params) - set(PARAM_NAMES)
        if unknown:
            raise ValueError(f"unknown parameters: {sorted(unknown)}")
        bad = [k for k, v in params.items() if not (0.0 if k in BODY_SHAPES else -1.0) <= v <= 1.0]
        if bad:
            raise ValueError(f"parameters out of range: {bad}")
        return params

    def shape_params(self) -> ShapeParams:
        return ShapeParams(sex=self.sex, values=dict(self.params))


def _sex_name(sex: float) -> str:
    return "male" if sex >= 0.5 else "female"


def _tapes_in_metres(model: BodyModel, params: ShapeParams) -> dict[str, list[list[float]]]:
    V = model.vertices(params)
    floor = V[model.body_vertex_ids, 1].min()
    return {name: [[x * DM_TO_M, (y - floor) * DM_TO_M, z * DM_TO_M] for x, y, z in loop]
            for name, loop in tape_loops(model, V).items()}


def _shape_of(sex: str, got: dict[str, float]) -> dict:
    return classify_body_shape(sex, got["bust"], got["waist"], got["hips"]).to_dict()


def _fit(req: BodyRequest) -> BodyFit:
    try:
        return fit_body(get_model(), req.sex, req.given(), req.weight, req.body_shape, req.shape_strength)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _evaluation_summary(sex: str) -> dict:
    ev = get_predictor().evaluation
    return {"folds": ev["folds"], "subjects": ev[sex]["subjects"], "within_1sd": ev[sex]["within_1sd"],
            "mae_cm": {s: ev[sex]["mae_cm"][s] for s in ("population average", ev["main_scenario"])}}


@app.get("/api/health")
def health() -> dict:
    model = get_model()
    return {"status": "ok", "vertices": len(model.base), "targets": len(model.target_names),
            "assets": model.meta["source"], "predictor": get_predictor().meta["source"]}


@app.get("/api/defaults")
def defaults(sex: Literal["female", "male"] = "female") -> dict:
    """Measurements of the average body, used to pre-fill the form."""
    model = get_model()
    got = measure(model, model.vertices(ShapeParams(sex=SEX[sex])))
    return {k: round(v, 1) for k, v in got.items()}


@app.post("/api/predict")
def predict(req: BodyRequest) -> dict:
    """Predict the measurements left empty from height, weight and whatever else is known (ANSUR II)."""
    if req.weight is None:
        raise HTTPException(status_code=422, detail="weight is required for a prediction")
    try:
        _, predicted = complete_targets(req.sex, req.given(), req.weight)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"predicted": {k: p.to_dict() for k, p in predicted.items()}, "evaluation": _evaluation_summary(req.sex)}


@app.post("/api/fit")
def fit(req: BodyRequest) -> dict:
    """Solve for the body shape: fit report, tape loops (metres) and body shape. No mesh."""
    body = _fit(req)
    return {**body.to_dict(), "tapes": _tapes_in_metres(get_model(), body.result.params)}


@app.post("/api/measure")
def measure_shape(req: ShapeRequest) -> dict:
    """Measure a body given by shape parameters, e.g. after the user moved the sliders."""
    model = get_model()
    params = req.shape_params()
    got = measure(model, model.vertices(params))
    return {"achieved": {k: round(v, 2) for k, v in got.items()}, "body_shape": _shape_of(_sex_name(req.sex), got),
            "tapes": _tapes_in_metres(model, params)}


@app.get("/api/model.glb", response_class=Response)
def morph_model(request: Request) -> Response:
    """The morphable model (base mesh + 72 sparse morph targets) for blending on the GPU."""
    data = morph_model_gz()
    headers = {"Cache-Control": "no-cache"}
    if "gzip" in request.headers.get("accept-encoding", ""):
        return Response(data, media_type="model/gltf-binary", headers={**headers, "Content-Encoding": "gzip"})
    return Response(gzip.decompress(data), media_type="model/gltf-binary", headers=headers)


@app.post("/api/avatar", response_class=Response)
def avatar(req: BodyRequest) -> Response:
    """Fitted avatar as a .glb; the fit report and tape-measure loops ride along in scene extras."""
    model = get_model()
    body = _fit(req)
    extras = {"fit": body.to_dict(), "tapes": _tapes_in_metres(model, body.result.params)}
    return Response(glb_bytes(avatar_meshes(model, body.result.params), extras=extras), media_type="model/gltf-binary")


@app.post("/api/avatar.obj", response_class=Response)
def avatar_obj(req: BodyRequest) -> Response:
    """Fitted body as an OBJ download (opens in Blender / MeshLab)."""
    body = _fit(req)
    return Response(obj_text(get_model(), body.result.params), media_type="text/plain",
                    headers={"Content-Disposition": 'attachment; filename="avatar.obj"'})


@app.post("/api/export.glb", response_class=Response)
def export_glb(req: ShapeRequest) -> Response:
    """The body the sliders currently show, baked into a static .glb."""
    params = req.shape_params()
    return Response(glb_bytes(avatar_meshes(get_model(), params), extras={"params": params.to_dict()}),
                    media_type="model/gltf-binary", headers={"Content-Disposition": 'attachment; filename="avatar.glb"'})


@app.post("/api/export.obj", response_class=Response)
def export_obj(req: ShapeRequest) -> Response:
    """The body the sliders currently show, as an OBJ."""
    return Response(obj_text(get_model(), req.shape_params()), media_type="text/plain",
                    headers={"Content-Disposition": 'attachment; filename="avatar.obj"'})


# ---------------------------------------------------------------- garments (Phase 3)
SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"
MAX_UPLOAD = 15 * 1024 * 1024
MAX_GARMENTS = 8


@dataclass
class GarmentEntry:
    photo: GarmentPhoto | None
    garment: Garment
    version: int = 1
    glb: bytes | None = None


_garments: OrderedDict[str, GarmentEntry] = OrderedDict()
_garments_lock = Lock()


class CutRequest(BaseModel):
    """Change how a garment is cut; anything left out keeps its value (sliders) or is re-read from the photo."""

    kind: Literal["tshirt", "tanktop", "shirt", "peplum", "kurta", "dress", "skirt", "shorts",
                  "pants", "straight_pants", "palazzo"] | None = None
    fit: Literal["fitted", "regular", "loose", "oversized"] | None = None
    neckline: Literal["crew", "scoop", "v", "strapless"] | None = None
    sleeve: float | None = Field(None, ge=0, le=1, description="shoulder -> wrist fraction, 0 = sleeveless")
    top_hem: float | None = Field(None, ge=0.2, le=0.92, description="tops: waist (0) -> crotch (1)")
    skirt_length: float | None = Field(None, ge=0.1, le=0.95, description="skirt top (0) -> ankle (1)")
    flare: float | None = Field(None, ge=0, le=20, description="cm of extra width at a skirt's hem")
    leg: float | None = Field(None, ge=0.1, le=1.0, description="trousers / shorts: hip joint (0) -> ankle (1)")
    ease: float | None = Field(None, ge=0.3, le=6, description="cm between skin and cloth")
    puff: float | None = Field(None, ge=0, le=1, description="sleeves: 0 = plain, 1 = full puff sleeve")
    bell: float | None = Field(None, ge=0, le=1, description="sleeves: 0 = plain, 1 = full bell sleeve")
    taper: float | None = Field(None, ge=-0.1, le=0.2,
                                description="trouser legs: narrowing below the thigh, cm per cm (< 0 flares)")
    taper_below_knee: float | None = Field(None, ge=-0.1, le=0.2, description="trouser legs: narrowing below the knee")
    seam: float | None = Field(None, ge=0, le=0.75, description="peplum: where the flare starts, waist (0) -> crotch (1)")


def _garment(gid: str) -> GarmentEntry:
    entry = _garments.get(gid) or _underwear.get(gid)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown garment (the server keeps the last 8)")
    return entry


def _garment_json(gid: str, entry: GarmentEntry) -> dict:
    files = {name: f"/api/garment/{gid}/{name}?v={entry.version}" for name in entry.garment.textures}
    return {"id": gid, "version": entry.version, **entry.garment.summary(), "files": files,
            "model": f"/api/garment/{gid}/model.glb?v={entry.version}"}


# Underwear: built in (no photo), one shell per piece, shared by all clients and never evicted.
UNDERWEAR_COLOUR = (74, 77, 89)            # RGB, a soft charcoal
UNDERWEAR_BY_SEX = {"female": ("bra", "briefs"), "male": ("briefs",)}
_underwear: dict[str, GarmentEntry] = {}


@app.get("/api/underwear")
def underwear(sex: Literal["female", "male"] = "female") -> dict:
    """The built-in underwear for this sex, as garments (use the /api/garment/{id}/... routes)."""
    items = []
    for kind in UNDERWEAR_BY_SEX[sex]:
        gid = f"underwear-{kind}"
        with _garments_lock:
            if gid not in _underwear:
                _underwear[gid] = GarmentEntry(None, plain_garment(get_model(), kind, UNDERWEAR_COLOUR))
        items.append(_garment_json(gid, _underwear[gid]))
    return {"items": items}


@app.get("/api/samples")
def samples() -> dict:
    """Garment photos to try (CC0, Smithsonian Open Access)."""
    meta = json.loads((SAMPLES_DIR / "samples.json").read_text())
    return {**meta, "samples": [{**s, "url": f"/api/samples/{s['file']}"} for s in meta["samples"]]}


@app.get("/api/samples/{name}")
def sample_photo(name: str) -> FileResponse:
    path = SAMPLES_DIR / name
    if path.suffix != ".jpg" or path.parent != SAMPLES_DIR or not path.exists():
        raise HTTPException(status_code=404, detail="no such sample")
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/garment")
def upload_garment(file: UploadFile = File(...), kind: str | None = Form(None)) -> dict:
    """Segment, classify, cut and texture a garment photo. Returns its id, analysis and texture URLs."""
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="photo larger than 15 MB")
    try:
        photo = analyse_photo(data)
        garment = make_garment(get_model(), photo, kind or None)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    gid = uuid.uuid4().hex[:12]
    with _garments_lock:
        _garments[gid] = GarmentEntry(photo, garment)
        while len(_garments) > MAX_GARMENTS:
            _garments.popitem(last=False)
    return _garment_json(gid, _garments[gid])


@app.post("/api/garment/{gid}/cut")
def recut_garment(gid: str, req: CutRequest) -> dict:
    """Change the garment type, neckline or cut; textures and shell are rebuilt from the kept photo analysis."""
    entry = _garment(gid)
    if entry.photo is None:
        raise HTTPException(status_code=400, detail="built-in garments cannot be re-cut")
    current = entry.garment
    kind = req.kind or current.kind
    overrides = req.model_dump(exclude={"kind", "neckline"}, exclude_none=True)
    neckline = req.neckline
    if kind == current.kind:   # same type: keep the cut so far and change only what was sent
        keep = {k: getattr(current.cut, k)
                for k in ("sleeve", "top_hem", "skirt_length", "flare", "leg", "ease", "puff", "bell", "taper",
                          "taper_below_knee", "fit", "seam")}
        overrides = {**keep, **overrides}
        neckline = neckline or current.cut.neckline
    try:                       # a new type re-reads its cut from the photo
        garment = make_garment(get_model(), entry.photo, kind, neckline, overrides)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    garment.kind_source = "user" if req.kind else current.kind_source
    with _garments_lock:
        entry.garment, entry.version, entry.glb = garment, entry.version + 1, None
    return _garment_json(gid, entry)


@app.post("/api/garment/{gid}/outline")
def edit_garment_outline(gid: str, mask: UploadFile | None = File(None), turns: int = Form(0)) -> dict:
    """Correct the photo analysis by hand: `turns` more clockwise quarter turns (a sideways photo; the
    photo is segmented again), then optionally `mask`, the garment's outline drawn by the user (a PNG
    the size of the photo at /api/garment/{id}/source.jpg, white = garment, or its alpha channel).
    The cut and textures are rebuilt from the corrected photo."""
    entry = _garment(gid)
    if entry.photo is None:
        raise HTTPException(status_code=400, detail="built-in garments have no photo")
    current = entry.garment
    turns %= 4
    try:
        photo = turn_photo(entry.photo, turns) if turns else entry.photo
        if mask is not None:
            data = mask.file.read(MAX_UPLOAD + 1)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError("the outline must be a PNG image")
            m = img[..., 3] if img.ndim == 3 and img.shape[2] == 4 else (
                cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img)
            photo = edit_outline(photo, m)
        # a turned photo is classified again unless the user chose the type
        kind = current.kind if (current.kind_source == "user" or not turns) else None
        garment = make_garment(get_model(), photo, kind, current.cut.neckline if kind else None)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if kind:
        garment.kind_source = current.kind_source
    with _garments_lock:
        entry.photo, entry.garment, entry.version, entry.glb = photo, garment, entry.version + 1, None
    return _garment_json(gid, entry)


@app.get("/api/garment/{gid}/model.glb", response_class=Response)
def garment_model(gid: str) -> Response:
    """The garment shell with UVs, the front/back blend weight and the body's 72 morph targets."""
    entry = _garment(gid)
    if entry.glb is None:
        entry.glb = garment_glb(get_model(), entry.garment)
    return Response(entry.glb, media_type="model/gltf-binary")


class LayerRef(BaseModel):
    id: str
    size: str = "auto"


class FitRequest(ShapeRequest):
    """A body, the size to wear ("auto" = the recommended one), the garments worn underneath and the
    one worn over it (a top over a bottom: the bottom is gathered in to fit inside it)."""

    size: str = "auto"
    under: list[LayerRef] = Field(default_factory=list)
    over: list[LayerRef] = Field(default_factory=list)


@app.post("/api/garment/{gid}/fit", response_class=Response)
def garment_fit(gid: str, req: FitRequest) -> Response:
    """The garment draped on this body: float32 (n, 3) positions in metres, little-endian.
    The size worn, the recommended size and the per-measurement fit come in X-Size* headers."""
    entry = _garment(gid)
    under = [(_garment(ref.id).garment, ref.size) for ref in req.under if ref.id != gid]
    over = [(_garment(ref.id).garment, ref.size) for ref in req.over if ref.id != gid]
    try:
        positions, report = garment_positions(get_model(), entry.garment, req.shape_params(), req.size, under, over)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(positions.astype("<f4").tobytes(), media_type="application/octet-stream",
                    headers={"X-Vertex-Count": str(len(positions)), "X-Size": report["size"],
                             "X-Size-Recommended": report["recommended"] or "",
                             "X-Size-Fit": json.dumps(report["fit"], separators=(",", ":"))})


@app.get("/api/garment/{gid}/{name}")
def garment_file(gid: str, name: str) -> Response:
    entry = _garment(gid)
    data = entry.garment.textures.get(name)
    if data is None:
        raise HTTPException(status_code=404, detail="no such file")
    media = "image/png" if name.endswith(".png") else "image/jpeg"
    return Response(data, media_type=media, headers={"Cache-Control": "max-age=3600"})
