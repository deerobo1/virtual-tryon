# Implementation plan — Measurement-driven 3D Avatar & Virtual Garment Try-On

**Course:** Interactive Computer Graphics · **Theme 2:** Intelligent 2D/3D Modelling, Reconstruction and Visualization
**Team:** solo · **Window:** 21 Oct → 18 Nov 2026 (4 phases ≈ 4 weeks)
**Course requirement (from the topic slide):** *"Each project must demonstrate meaningful integration of AI, CV, and CG concepts."*

---

## 1. What changed from the original plan (and why)

The original plan (from the AI chat in `Prompts/`) is a good outline. These are the places where it would have hurt us:

| # | Original plan | Refined plan | Why |
|---|---|---|---|
| 1 | AI is optional ("you don't strictly need AI") | **AI is a core deliverable**: a measurement predictor trained on real anthropometric data, garment segmentation (U²-Net) and zero-shot garment classification (CLIP) | The slide says every project *must* integrate AI, CV and CG. "Optional AI" risks losing marks on the main requirement. |
| 2 | Download any human OBJ, scale vertices with a falloff radius | **MakeHuman base mesh + 72 artist-made morph targets** (CC0 licence) combined as linear blend shapes: `V = V̄ + Σ wᵢ Δᵢ` | Hand-scaled regions look lumpy and distort joints. Blend shapes are the industry approach (SMPL uses the same idea, but needs a registration and a non-commercial licence). We still write all the maths. |
| 3 | Height multiplies Y; waist multiplies X/Z | **Measurements become an inverse problem**: a virtual tape measure (plane–mesh slicing + convex hull) plus regularised least squares that finds the shape matching the input to within 0.5 cm | Multiplying Y also stretches the head; scaling X/Z doesn't produce the circumference the user typed. Now the avatar's measured girth equals the requested one, and we can show that in a table. |
| 4 | Put the garment photo on the body's UV map ("3–5 lines of Three.js") | **Garment shells with their own UVs.** Separate garment meshes follow the body; the segmented photo is warped onto their front and back panels using landmarks found on the garment mask | A body's UV atlas is cut into islands (face, arms, legs, torso). A shirt photo set as the body texture smears over the whole body. |
| 5 | "Fabric texture" = image texture | **Fabric is a rendering feature**: a normal map derived from the photo (Sobel → height → normal), fabric presets (cotton, denim, satin with sheen, knit), and switchable shading models (Lambert / Phong / Blinn-Phong / PBR) in custom GLSL | This is the strongest material for an ICG viva: we can compare illumination models live. |
| 6 | Viewport only rotates the model | **Real-time morphing on the GPU**: body sliders drive glTF morph targets, evaluated in the vertex shader at 60 fps. Python is only called for the exact measurement solve | Makes the "Interactive" in the course title concrete. |
| 7 | Generic "Week 1–4" | Phases with dates, a "done when" check for each phase, and a **cut list** (section 6) | We need to know early if we're slipping, and what to drop. |

Unchanged: no Blender in the pipeline, Python backend + Three.js frontend, and no full cloth simulation in the core scope.

**Solo update (21 Oct):** the project is now a one-person project, so the two-person role split is gone. Each phase is a single ordered task list instead. The parts that satisfy the AI/CV/CG requirement come first, and each phase ends with an "if behind, cut" line. Phase 1 finished on day 1, and those extra days have gone to Phases 2 and 3.

**Later on 21 Oct:** Phase 2's core is done as well, so Phase 3 could start early. The dates below are unchanged until you decide what to do with the slack (for example, start the garment pipeline now and keep 22 Oct – 1 Nov as a buffer).

**Still 21 Oct:** Phase 3's core is done too. Phases 1–3 now meet their "done when" checks, so the remaining time can go to Phase 4 (integration, report, demo) and, if wanted, its stretch goals (cloth simulation, measurements from a body photo). The dates below are still the original plan.

---

## 2. Architecture

```
 Browser (Vite + Three.js)                         Python backend (FastAPI)
 ┌──────────────────────────────┐   JSON / .glb   ┌───────────────────────────────────────┐
 │ measurement form, AI hints    │ ─────────────▶ │ body_model.py  blend shapes V̄ + ΣwΔ    │
 │ morph.js  GPU blend shapes,   │                 │ measure.py     virtual tape measure    │
 │           sliders, normals    │ ◀───────────── │ fit.py         measurements → shape    │
 │ shading.js illumination models│                 │ predict.py     ANSUR II cond. Gaussian │
 │ orbit camera, lights, shadows │                 │ shape.py       FFIT body-shape rules   │
 │ garment.js fabric shader,     │                 │ pipeline.py    predict → fit → preset  │
 │   garment follows the body    │                 │ export.py      glTF (morph) / OBJ      │
 └──────────────────────────────┘                 │ garment/       segment (U²-Net), classify│
                                                   │   (CLIP), landmarks, cut, shell, texture│
                                                   └───────────────────────────────────────┘
```

---

## 3. Phases

### Phase 1 — Parametric body from measurements (21–27 Oct) · core finished on 21 Oct

**Goal:** typing measurements produces a realistic 3D body that has those measurements.

Built:
- `scripts/build_body_model.py` downloads MakeHuman assets from a pinned commit and compiles them into `backend/data/body_model.npz` (2.4 MB: 19,158 vertices, 72 morph targets, landmarks).
- `tryon/body_model.py`: blend-shape model with 20+ named parameters (sex, height, weight, muscle, bust, waist, belly, hips, shoulders, leg length, body-shape presets …), plus area-weighted vertex normals.
- `tryon/measure.py`: virtual tape measure. It slices the mesh with a plane (edge intersection + connected components to separate torso from arms), then takes the convex-hull perimeter (our own monotone-chain hull). Landmarks (bust, waist, hips, crotch, shoulder tips) are found automatically from girth profiles.
- `tryon/fit.py`: regularised least squares. Gauss-Newton with a precomputed sensitivity (Jacobian) matrix, falling back to SciPy's trust-region solver. Typically 4–8 mesh evaluations and 0.1–0.5 s. Error ≤ 0.4 cm across petite, plus-size, tall, female and male test bodies.
- `tryon/export.py`: our own glTF 2.0 binary writer (splits vertices at UV seams; normals computed before the split so shading stays smooth) and an OBJ export.
- `tryon/api.py`: FastAPI endpoints `/api/defaults`, `/api/fit`, `/api/avatar` (.glb with the fit report and tape loops in `extras`), `/api/avatar.obj`.
- `frontend/`: Three.js viewer with measurement form, orbit controls, hemisphere + key + rim lights, PCF soft shadows, tape-line overlay, wireframe toggle, fit report table and downloads.
- `tryon/preview.py`: software renderer (painter's algorithm + Lambert shading) for report figures → `docs/img/phase1_lineup.png`.
- 18 automated tests (`pytest`).

Still to do:
- [ ] Run it yourself (see README). Read `body_model.py`, `measure.py` and `fit.py` until you can explain them on a whiteboard.
- [ ] Create a GitHub repo and push. A local repo is already initialised in `C:\dev\icg-tryon`, with nothing committed yet.
- [ ] Try real measurements (yours, friends'). Note any that fall outside the model's range.

**Done when:** the browser generates an avatar and the measurement table shows < 0.5 cm error for realistic inputs. ✅

### Phase 2 — Interactive rendering + measurement intelligence (22 Oct – 1 Nov, 11 days) · core finished on 21 Oct

**Goal:** real-time interaction on the GPU, comparable illumination models, and a body from just height + weight.

Built (in the planned order; report notes with all the numbers are in [notes/phase2.md](notes/phase2.md)):
1. **Measurement predictor — AI.** `scripts/train_predictor.py` downloads ANSUR II (4,082 men, 1,986 women) from a GitHub mirror pinned to a commit, checks SHA-256, fits one Gaussian per sex over log(height, weight, bust, navel waist, hips, shoulder width, inseam) and evaluates it with 5-fold cross-validation → `data/ansur_predictor.json` + `docs/img/phase2_predictor.png`. `tryon/predict.py` conditions the Gaussian on whatever the user knows. From height + weight the held-out MAE is bust 3.4 / waist 3.8 / hips 2.3 cm for women (average-body baseline: 6.6 / 8.0 / 6.0) and 2.5 / 3.5 / 2.0 cm for men (7.0 / 9.1 / 6.1); the ±1σ band contains the truth 68–69% of the time. `/api/predict`, a weight field and a "Height + weight only" button in the form.
   - ANSUR measures the waist **at the navel**, our avatar at the natural waist. Rather than a fudge factor, the model now has a navel landmark (found automatically) and a `navel_waist` measurement, and predicted waists are fitted at that level.
   - The official openlab.psu.edu links still return an HTML page; two independent GitHub mirrors were compared cell by cell before pinning one.
2. **Real-time morphing on the GPU — CG.** `/api/model.glb` is the base mesh with all 72 targets as glTF morph targets in **sparse accessors** (8.5 MB instead of ~25 MB dense, 4.2 MB gzipped). `frontend/src/morph.js` turns slider values into the 72 weights with a piecewise-linear basis exported by the backend (no copied logic), finds the floor and height from ~2,300 candidate vertices on the CPU, and tweens to the solved fit. Normals blend linearly in the shader and are **re-anchored** exactly on the CPU when the body settles (mean error 2.5° → 0.1°). Measured on the Intel UHD laptop GPU: 0.8 ms weights + 2.1 ms render per slider frame (p95 2.7 + 7.1 ms), so 60 fps with room to spare.
3. **Switchable illumination models — CG.** `frontend/src/shading.js`: one `ShaderMaterial` with Lambert, Phong, Blinn-Phong and **Cook-Torrance (GGX)**, per-fragment or per-vertex (Gouraud), using the scene's three.js lights and shadow maps, formulas shown live in the UI; three.js `MeshStandardMaterial` as the reference → `docs/img/phase2_shading.png`.
4. **Body-shape classification — AI.** `tryon/shape.py`: FFIT rules (Simmons et al. 2004) for women, menswear "drop" rules for men; `tryon/pipeline.py` applies the matching MakeHuman preset and refits with it held fixed, so measurements are still met.
5. Polish: thick tape lines (`Line2`), camera presets, turntable, live height + fps readout, slider bodies measured by the backend on release, export of the slider body (`/api/export.glb|obj`). Not done: skin texture.

21 new tests (39 in total), including: GPU morph targets rebuild the CPU body to < 10 µm, the exported weight basis reproduces `influences()`, the predictor's evaluation beats the baseline and is calibrated.

Still to do:
- [ ] Run it yourself (see README) and read `predict.py`, `morph.js` and `shading.js` until you can explain them. The formula box in the UI is the viva cheat-sheet.
- [ ] Check the frame rate on the demo laptop with a real display (the numbers above come from headless Chrome on this laptop's GPU).
- [ ] Commit; nothing is committed yet.
- [ ] Optional: skin texture.

**Done when:** sliders morph the avatar at 60 fps, the shading-model switch works, and entering only height + weight gives a plausible body with a reported prediction error. ✅
**If behind on 30 Oct:** drop step 5 and Cook-Torrance. (Not needed.)

### Phase 3 — Garment pipeline (2 – 12 Nov, 11 days) · core finished on 21 Oct

**Goal:** a photo of a garment becomes a textured garment that fits any body.

Built (in the planned order; report notes with all the numbers are in [notes/phase3.md](notes/phase3.md), figures `docs/img/phase3_*.png`):
1. **Segmentation — AI + CV.** `tryon/garment/segment.py` runs **U²-Net** directly with onnxruntime (rembg's preprocessing, without rembg's heavy dependencies), then morphological open/close, largest component, hole filling. Dress forms below the hem are removed (width step + CIE Lab colour test). Without the model, a border-colour fallback works on plain backgrounds.
2. **Garment shells — CG.** `tryon/garment/shell.py`. Every cloth vertex is a fixed combination of model vertices (a sparse matrix A), so shells follow every body and get GPU morph targets for free. Tops and bodices are cut from the skin, skirts from `helper-skirt`.
   - Hems, sleeves (plane ∩ arm skinning weight), armholes and crew/scoop/V necklines are iso-lines of a field, clipped exactly.
   - Positions come from **MakeHuman's default skeleton** (CC0, now compiled into the model file).
   - Draping: ease offset, **tension** (slice convex hulls), **hang** below the bust, Taubin smoothing, then **push-out** both ways.
   - **0 skin vertices poke through** for every garment type on 5 bodies (a test).
3. **Texture placement — CV + CG.** `landmarks.py`, `cut.py`, `texture.py`.
   - Contour landmarks (convexity defects, extreme points, an outline walk for sleeveless underarms, a symmetry prior) run on the photo *and* on a rendered front view of the shell, so the pairs correspond by construction.
   - Sleeve, length and flare are read off the photo by **analysis by synthesis** (renders of our own shells, inverted).
   - **Thin-plate-spline** warp through about 40 landmark and outline correspondences (stretch goal 6 done), pull-push hole filling.
   - The plain-fabric tile is mapped **triplanarly** on the sides and back.
4. **Fabric shading — CV + CG.** Sobel normal maps; `frontend/src/garment.js` has GGX + **Charlie sheen** with cotton / denim / satin / knit presets, YIQ recolouring and a relief slider.
5. **Garment type from the photo — AI.** `classify.py`: **CLIP** ViT-B/32 zero-shot with prompt ensembles (text embeddings precomputed). It also suggests the fabric; the user can override both. **93% correct on 54 unseen museum photos** (7 classes; majority-class baseline 28%); the CV pipeline succeeded on all 54.
6. Trousers and shorts (stretch goal, done 5 Nov): cut from the skin of the hips and legs, each leg draped on its own.

**Added 5 Nov** (feedback after trying it): the photo's **silhouette now shapes the 3D cloth** (a peplum flares, a fitted top narrows), **tank tops, shorts and trousers**, and built-in **underwear** (bandeau bra, briefs) so the avatar isn't shown naked. Details in [notes/phase3.md](notes/phase3.md).

Also in this phase:
- `/api/garment` endpoints and a garment panel in the viewer (CC0 Smithsonian sample photos, upload, CLIP bars, type/neckline/cut/fabric controls).
- The shell follows the sliders on the GPU and is re-anchored on the exact drape when the body settles.
- Render-on-demand: a continuously redrawing viewer made the backend 5× slower on this laptop.
- 21 new tests (60 in total).

Still to do:
- [ ] Run it yourself (README: `python scripts/download_models.py` once, about 265 MB) and try your own garment photos.
- [ ] Read `shell.py`, `texture.py` and `garment.js` until you can explain the shell, the warp and the shader.
- [ ] Commit; nothing is committed yet.

**Done when:** a photo of a plain t-shirt and one of a dress each become a recognisable, correctly placed garment on several body sizes, with no skin poking through. ✅ (`docs/img/phase3_bodies.png`; the poke-through test)
**If behind on 9 Nov:** drop step 5 (user picks the garment type) and step 6. (Not needed.)

### Phase 4 — Integration, polish, report (13 – 18 Nov, 6 days)
- **Integration (2 days):** one end-to-end UI flow, loading states, error messages, a performance pass.
- **Report + slides (3 days):** structured as "CG / CV / AI" (table below). This is quick if you've kept notes at the end of each phase (see section 5).
- **Demo (1 day):** a **recorded demo video** as a fallback for the live demo, plus a rehearsal.
- Stretch goals, only if everything above is done:
  - simple skirt drape (mass-spring or position-based dynamics, Verlet integration, body collision);
  - measurements estimated from a full-body photo (MediaPipe Pose + segmentation, scaled by the known height).

---

## 4. Concept map for the report and viva

| Area | Concept | Where |
|---|---|---|
| CG | Polygon meshes, quad → triangle tessellation, UV seams & vertex splitting | `body_model.py`, `export.py` |
| CG | Linear blend shapes / morph targets, evaluated in the vertex shader | `body_model.py`, `morph.js` |
| CG | glTF morph targets in sparse accessors | `export.py` |
| CG | Area-weighted vertex normals; why normals don't blend linearly, exact re-anchoring | `vertex_normals()`, `morph.js` |
| CG | Plane–mesh intersection, convex hull (monotone chain) | `measure.py` |
| CG | Model / view / projection transforms, orbit camera | `main.js` |
| CG | Lambert, Phong, Blinn-Phong, Cook-Torrance (GGX); Gouraud vs Phong shading | `shading.js` |
| CG | Shadow mapping, tone mapping, sRGB vs linear colour | `main.js`, `shading.js` |
| CG | Painter's algorithm, back-face culling, Lambert shading (software renderer) | `preview.py` |
| CG | Garment shells: barycentric embedding, mesh clipping along iso-lines, Taubin smoothing, collision push-out | `garment/shell.py` |
| CG | Skeleton joints and skinning weights as anatomical coordinates | `body_model.py`, `garment/shell.py` |
| CG | Planar + triplanar texture mapping, normal mapping (cotangent frame), Charlie sheen, YIQ recolouring | `garment/texture.py`, `garment.js` |
| CG | Render-on-demand (the GPU and CPU share one power budget) | `main.js` |
| CV | Morphological clean-up, contours, convex hull and convexity defects, landmark detection | `garment/segment.py`, `garment/landmarks.py` |
| CV | Thin-plate-spline warping, pull-push hole filling, Sobel normal maps, box-filter patch search | `garment/texture.py` |
| CV | Analysis by synthesis: measuring renders to read a cut off a photo | `garment/cut.py` |
| AI | Inverse-problem optimisation (regularised least squares, Gauss-Newton) | `fit.py` |
| AI | Conditional Gaussian regression on ANSUR II, cross-validation, calibrated uncertainty | `predict.py`, `train_predictor.py` |
| AI | Rule-based body-shape classification (FFIT) | `shape.py` |
| AI | U²-Net segmentation, CLIP zero-shot classification with prompt ensembles, held-out evaluation | `garment/segment.py`, `garment/classify.py`, `eval_garments.py` |

---

## 5. Working solo

- **Weekly check (Sundays: 26 Oct, 2 Nov, 9 Nov, 16 Nov):** compare progress with the phase's "done when". If you're behind, apply that phase's cut line straight away rather than hoping to catch up.
- **Report notes as you go:** at the end of every phase, write half a page covering what you built, the algorithm, one figure and one number (error, fps, MAE). Phase 4 then becomes assembly, not writing from scratch.
- **Commit small and often** to GitHub. It doubles as a backup and as evidence of the work.
- Keep CG work and Python work on separate days where possible; switching between languages and toolchains costs time.

---

## 6. Risks and cut list

| Risk | Mitigation / what to cut first |
|---|---|
| Phase 2 runs late | Drop skin texture, thick lines and the turntable, then Cook-Torrance (keep Lambert / Phong / Blinn-Phong). |
| Phase 3 runs late | Drop CLIP (user chooses the garment type), then trousers and TPS. If still behind: tops only. **Never cut** segmentation + texture mapping onto a shell. |
| Minimum that still meets "AI + CV + CG" | ANSUR II predictor + U²-Net segmentation (AI) · mask clean-up, landmarks, warp, Sobel (CV) · GPU morphing, shading models, texture-mapped garment shell (CG). |
| ANSUR II download | Use a mirror. As a last resort, use a published size chart (only ~20 rows, so less "AI"). |
| Extreme measurements outside the model's range | The fit reports which parameters hit their limits, and the UI flags it. Don't extrapolate the morph targets. |
| Slow laptop | The fit takes 4–8 evaluations. Morph-target sliders run on the GPU. Load the `rembg`/CLIP models once at startup. Keep the project out of OneDrive. |
| Live demo fails | Recorded demo video + screenshots in the slides. |
