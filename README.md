# Measurement-driven 3D Avatar & Virtual Try-On

ICG course project (Theme 2: Intelligent 2D/3D Modelling, Reconstruction and Visualization).
Type in body measurements, or just height and weight, and get a 3D body with exactly those measurements.
Reshape it with sliders on the GPU, compare illumination models live, and dress it in a garment from a photo.

The plan, phase by phase, is in [docs/PLAN.md](docs/PLAN.md); report notes per phase are in [docs/notes/](docs/notes/).

![Bodies fitted to different measurements, with bust / waist / hip tape lines](docs/img/phase1_lineup.png)

![From a garment photo to a garment on the avatar](docs/img/phase3_pipeline.png)

## Layout

```
backend/
  tryon/            Python package
    body_model.py   blend-shape body model  V = V̄ + Σ wᵢΔᵢ
    measure.py      virtual tape measure (plane slicing + convex hull), landmark finding
    fit.py          measurements → shape parameters (regularised least squares)
    predict.py      missing measurements from height + weight (conditional Gaussian, ANSUR II)
    shape.py        body-shape classification (FFIT rules)
    pipeline.py     predict → fit → classify → refit with the body-shape preset
    garment/        photo → garment (Phase 3)
      segment.py      U²-Net mask + morphological clean-up, dress-form removal
      classify.py     CLIP zero-shot garment type and fabric
      landmarks.py    contour landmarks (convexity defects, extreme points)
      cut.py          sleeve / length / leg / flare read off the photo (analysis by synthesis)
      shell.py        cloth shells cut from the body: clipping, drape (incl. silhouette), push-out
      texture.py      UV panel, thin-plate-spline warp, pull-push fill, fabric tile, normal maps
      process.py      the whole pipeline, silhouette matching, built-in underwear, glTF export
    export.py       glTF binary (static or with morph targets) + OBJ writer
    api.py          FastAPI endpoints used by the viewer
    preview.py      software renderer for PNG previews / report figures
  scripts/
    build_body_model.py   download MakeHuman assets (pinned) → data/body_model.npz
    train_predictor.py    download ANSUR II (pinned), train + cross-validate → data/ansur_predictor.json
    download_models.py    U²-Net, CLIP and LaMa ONNX models (475 MB, pinned + SHA-256) → data/models/
    build_clip_prompts.py CLIP text embeddings of the class prompts → data/clip_prompts.json
    eval_garments.py      CLIP + pipeline evaluation on unseen museum photos → docs/notes/phase3_eval.json
    train_orientation.py  which way up is a photo: linear probe on CLIP features → data/orientation_probe.json
    make_avatar.py        command-line avatar generator
    render_lineup.py      regenerates docs/img/phase1_lineup.png
  data/body_model.npz        compiled body model + skeleton (committed, 2.6 MB)
  data/ansur_predictor.json  trained predictor + its evaluation (committed, 6 kB)
  data/clip_prompts.json     CLIP class embeddings (committed, 90 kB)
  data/samples/              garment photos to try (CC0, Smithsonian Open Access)
  tests/
frontend/           Vite + Three.js viewer
  src/main.js       UI, scene, API calls
  src/morph.js      GPU blend shapes: slider → morph weights, floor, exact normal re-anchoring
  src/shading.js    illumination models (Lambert, Phong, Blinn-Phong, Cook-Torrance) in one ShaderMaterial
  src/garment.js    garment on the avatar: fabric shader (triplanar tile, sheen), follows the body's morphs
docs/               plan, report notes and figures
```

## Setup (once per machine)

Requires Python 3.10+ and Node 18+. The project lives in `C:\dev\icg-tryon`. Keep it outside OneDrive (see Notes).

```bash
# from the project root (C:\dev\icg-tryon)
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r backend/requirements.txt

cd frontend
npm install

# the garment networks, once (about 475 MB; from backend/)
cd ../backend
python scripts/download_models.py
```

Without the networks the app still runs, but garment segmentation falls back to a background-colour method
(fine on plain backgrounds) and you pick the garment type yourself.
The body model, predictor and CLIP prompt embeddings are committed. To rebuild them from the original sources, run these from `backend/`:

```bash
python scripts/build_body_model.py   # MakeHuman assets, about 30 s
python scripts/train_predictor.py    # ANSUR II, about 5 s; prints the cross-validation table, redraws docs/img/phase2_predictor.png
python scripts/build_clip_prompts.py # CLIP text tower (64 MB download), embeds the class prompts
python scripts/eval_garments.py      # CLIP accuracy + pipeline success on unseen museum photos
python scripts/train_orientation.py  # photo orientation probe, about 2 min; prints its cross-validated accuracy
```

## Run

Two terminals:

```bash
# 1) API  (from backend/)
uvicorn tryon.api:app --reload --port 8000

# 2) viewer  (from frontend/)
npm run dev        # open http://localhost:5173
```

To run a second copy on other ports, start the API with `--port 8010` and the viewer with
`TRYON_API=http://127.0.0.1:8010 npx vite --port 5180` (bash syntax; in PowerShell set `$env:TRYON_API` first).

In the viewer: enter height + weight (the other fields show the AI prediction ± its uncertainty) or your own
measurements, then **Fit avatar**. Open **Shape sliders** to reshape the body on the GPU and
**Illumination model** to switch between Lambert, Phong, Blinn-Phong, Cook-Torrance and the three.js reference.
Under **Garment**, click a sample or upload a photo of a t-shirt, tank top, shirt, peplum top, kurta, dress, skirt,
shorts, trousers (tapered or straight-cut) or palazzos (front view, laid flat, on a hanger or on a dress form). You can
wear a top and a bottom at the same time: each upload goes into its slot (top or bottom, shown as chips; click one to
edit it) and the top is draped over the bottom. A dress is a full outfit and replaces both. Each garment is worn in the
standard size (XS–XXL) that fits the body's bust, waist and hips, and the panel shows the fit per measurement; pick
another size to see it looser or too small. Tops also have a fit (fitted, regular, loose, oversized). If the outline
is wrong (a hanger, a stand, a second garment in the photo), fix it with **Adjust outline**. The panel shows the mask and landmarks, the texture's UV layout and CLIP's
guesses. You can change the type, neckline, sleeve, length, leg length, flare and ease, the fabric (cotton, denim,
satin, knit), the colour and the relief. The garment's 3D shape follows the photo's outline (a peplum flares), and it
follows the body's sliders. The avatar wears plain underwear, which a garment hides where it covers it; turn it off
under **View**.

Command line, without the viewer (from `backend/`):

```bash
python scripts/make_avatar.py --sex female --height 165 --bust 90 --waist 72 --hips 100 --preview
python scripts/make_avatar.py --sex male --height 180 --weight 82      # everything else is predicted
# writes out/avatar.glb, out/avatar.obj (and out/avatar.png with --preview), prints target vs. achieved measurements
```

Tests (from `backend/`): `python -m pytest -q`

API (all under `/api`, see http://localhost:8000/docs):

| Endpoint | What it does |
|---|---|
| `GET defaults` | measurements of the average body |
| `POST predict` | predict empty measurements from height + weight + whatever is known |
| `POST fit` | measurements (and/or weight) → shape parameters, fit report, body shape, tape loops |
| `POST measure` | shape parameters (the sliders) → measurements, body shape, tape loops |
| `GET model.glb` | the morphable model: base mesh + 72 sparse morph targets (served gzipped) |
| `POST avatar`, `POST avatar.obj` | fitted body from measurements as .glb / .obj |
| `POST export.glb`, `POST export.obj` | body from shape parameters as .glb / .obj |
| `GET samples`, `GET samples/{file}` | the sample garment photos |
| `GET underwear?sex=female` | the built-in underwear as garments (use the `garment/{id}/...` routes below) |
| `POST garment` | upload a garment photo (multipart `file`, optional `kind`) → id, type, cut, texture URLs |
| `POST garment/{id}/cut` | change type, neckline, sleeve, puff / bell sleeve, length, leg length, leg taper, flare or ease |
| `POST garment/{id}/outline` | correct the photo: `turns` (quarter turns clockwise) and/or `mask` (PNG outline, the size of `source.jpg`) |
| `GET garment/{id}/model.glb` | the garment shell: UVs, front weight, rest pose, 72 morph targets |
| `POST garment/{id}/fit` | the garment draped on a body (shape parameters, `size` = `auto` or XS–XXL, `under` = garments worn beneath, `over` = the top worn over it) → float32 positions; size worn, recommended size and fit in `X-Size*` headers |
| `GET garment/{id}/{file}` | textures (`front.jpg`, `back.jpg`, normal maps) and previews |

## Notes

- **Keep it out of OneDrive.** OneDrive tries to sync `.venv/` and `node_modules/` (tens of thousands of files), which slows the laptop and causes "file in use" errors during installs. That's why the project was moved from `Documents\000_ICG_proj` to `C:\dev\icg-tryon`. A Python `.venv` can't be moved, so if you ever relocate the project, delete `.venv` and create it again with the setup steps.
- Units: the model works in decimetres internally (MakeHuman's convention); everything exported is in metres with the feet at y = 0.
- Measurements: *bust* is taken at the bust apex, *waist* at the natural (narrowest) waist, *hips* at the fullest point, *shoulder width* from shoulder tip to shoulder tip, *inseam* from crotch to floor.
  *Waist at navel* is the ANSUR II definition; predicted waists are fitted at that level.

## Credits

Base mesh and morph targets: [MakeHuman](https://github.com/makehumancommunity/makehuman) system assets, released under CC0 1.0
(pinned commit `a8bc2d54`).
Anthropometric data: ANSUR II public data (US Army, 2012; public domain), downloaded from the
[senihberkay/US-Army-ANSUR-II](https://github.com/senihberkay/US-Army-ANSUR-II) mirror (pinned commit `da756f4c`, SHA-256 checked).
Body-shape rules: Simmons, Istook & Devarajan, *Female Figure Identification Technique (FFIT) for Apparel*, 2004.
Skeleton and skinning weights: MakeHuman default rig (CC0 1.0), same pinned commit.
Networks (downloaded, not committed): U²-Net (Qin et al. 2020, Apache-2.0; the ONNX export used by rembg) and
CLIP ViT-B/32 (OpenAI, MIT; quantised ONNX export by Xenova, pinned revision).
Garment photos in `backend/data/samples` and the evaluation photos: Smithsonian Open Access, National Museum of
African American History and Culture, CC0 (titles and links in `samples.json`).
Garment photos shown in `docs/img/phase2_shading.png`, `phase3_pipeline.png` and `phase3_bodies.png` (field-test
photos, not committed): “Handloom Cotton Kurta in Tea Dyed” (Wikimedia Commons, CC BY 4.0); “Undershirt (ca. 1900)”
(The Met Open Access, CC0); “Jam: Men's T Shirt (blue) - Geisha Love” by Liverpool Design Festival (Flickr, CC BY-SA 2.0);
“Trainingpants.jpg” and “Chino pants.jpg” by Kuha455405 (Wikimedia Commons, CC BY-SA 3.0).
Everything in `backend/tryon` and `frontend/src` is original project code.
