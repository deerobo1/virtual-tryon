# Phase 3 report notes: from a garment photo to a garment on any body

Raw material for the final report, written when the phase finished (21 Oct 2026). Timings are from
the development laptop (Intel UHD Graphics, CPU inference, no GPU for the networks).
Figures: `docs/img/phase3_pipeline.png`, `docs/img/phase3_bodies.png`, `docs/img/phase3_clip_confusion.png`.

![pipeline](../img/phase3_pipeline.png)

## Pipeline

photo → **segment** (U²-Net) → **classify** (CLIP) → **landmarks** → **cut** (analysis by synthesis)
→ **shell** (cut from the body, draped) → **panel** (UVs + the shell's own landmarks) → **warp** (thin-plate spline)
→ **textures** (front, back tile, normal maps) → GPU morph targets + **fabric shader** in the viewer.

End to end: 2–5 s per photo (segmentation ~1 s, CLIP 0.3 s, shell 0.2–0.4 s, textures 1–1.5 s).
Draping onto a different body: 0.1 s.

## AI

**Segmentation: U²-Net** (Qin et al. 2020), run with onnxruntime using rembg's preprocessing.
The mask is cleaned with morphological opening and closing, the largest component, and hole filling.
A product photo on a dress form is a problem for a salient-object network: it keeps the form under the hem as part of the "object".
- A heuristic removes it. If the mask touches the bottom edge and its width drops by more than 8% over 40 rows,
  every pixel below the step is reassigned to the garment or the stand by its distance in CIE Lab.
- On the three plain-background samples, U²-Net agrees with a classical border-colour segmentation at IoU > 0.9 (a test).

**Garment type and fabric: CLIP zero-shot** (ViT-B/32, 8-bit quantised ONNX image tower).
- Prompt ensembles: 3–6 phrasings × 6 templates per class, averaged.
  The text embeddings are computed once by `scripts/build_clip_prompts.py` and committed, so the text tower is not shipped.
- The photo is shown to CLIP the way it was trained: the garment cut out on white and padded to a square.
- Seven classes: t-shirt / short-sleeved top, tank top, shirt / blouse, dress, skirt, shorts, trousers.
- Evaluation on **54 museum photos never used for development** (`scripts/eval_garments.py`).
  These are Smithsonian Open Access images, CC0, labelled by keywords in their museum titles
  (photographs of people and ensembles excluded; so are the demo samples).
  - **93% correct** (50/54) against a 28% majority-class baseline.
  - T-shirts 5/5, shirts 2/2, skirts 15/15, shorts 2/2, trousers 15/15, dresses 11/15.
  - All four errors are dresses: two called shirts (T-shaped, short), two called skirts.
  - The classes are unbalanced because of the title filters, and no CC0 tank tops were found;
    more t-shirts, shirts, shorts and tank tops would make the number firmer.
  - The first 4-class version scored 89% on the 37 photos of those classes; adding three classes cost nothing there.
- Fabric (cotton / denim / satin / knit) is classified the same way and only pre-selects the shading preset.
  It recognised the denim skirt but called the white t-shirt denim, so the user can override it.

## CV

**Contour landmarks.** One detector runs on both the photo's mask and the rendered front view of the 3D shell,
so landmark pairs mean the same thing by construction.
- The detector uses the convex hull and its convexity defects.
  - The neckline is the top-centre defect whose two hull ends are both at the top.
  - Armpits are the topmost sharp *concave corner* inside the deepest side defect (turning angle between chords to
    points ±3% of the height away, with the chord's midpoint outside the mask). The deepest point alone fails on a
    peplum or belted top, whose waist notch is deeper and can share the underarm's concavity.
    For sleeveless garments, or lace without a notch, it walks along the outline
    from the strap to the first maximum of outward extent.
- Sleeve ends are the points of the shoulder-to-armpit outline path that stick out farthest.
- Hem corners are the extreme points of the bottom band; a dress's waist is its narrowest row.
- Sleeveless garments use a symmetry prior: if the two armpits disagree in height, trust the higher one.
- Trousers and shorts: waistband corners, the crotch (deepest concavity at the bottom centre) and an outer and inner
  hem corner per leg.
- Pipeline success (mask → landmarks → cut → textures, with the true type): 35/37 at the first run on the original
  37 photos, then 37/37 after fixing the two detector failures the run revealed (lace underarms, and a wide dress
  whose underarm concavity passed for the neckline). On the extended set of 54, including 17 trousers and shorts
  added after those fixes, **54/54**. The first 37 are no longer an unbiased test; the 17 new ones are.

**Cut from the photo, by analysis by synthesis.** Sleeve length, top length, dress length and flare are read as
ratios of landmark distances.
- Ratios compare lengths with lengths. A flat-lay garment is wider than the same garment seen from the front (½ girth vs girth/π),
  but its vertical lengths agree, so the ratios mean the same thing on flat lays, on dress forms and on our renders.
- Each ratio is turned into a cut parameter by rendering our own shells for 4–5 values of that parameter,
  measuring the same ratio with the same detector, and inverting the curve.
  A curve is used only if it rises monotonically (a test).

**Warp.** Correspondences are the shared landmarks plus 4 points at equal arc-length fractions along the outline between
each pair of consecutive landmarks, about 40 pairs in all.
- A thin-plate spline through them (bending-energy minimising, with light regularisation; an affine map as fallback)
  maps every UV pixel to a photo pixel, and `cv2.remap` pulls the colours.
  This is our own implementation; a test checks that it interpolates the controls and reproduces affine maps exactly.
- Matching whole silhouettes, not just landmarks, removed the background halos where the 3D cut was wider than the photo.
- UV pixels outside the photographed garment are filled by **pull-push** (Gortler et al. 1996):
  a pyramid of masked averages, filled back from coarse to fine.

**Fabric textures.**
- The back tile is the plainest square of fabric: the lowest Sobel edge energy plus a penalty for colours far from the garment's median,
  found with box filters. It is mirror-tiled, so it is seamless by construction.
- Normal maps treat high-passed luminance as height: Sobel gradients give n = normalize(−k gₓ, −k g_y, 1).

## CG

**Shells cut from the body.** Every cloth vertex is a fixed linear combination of model vertices, one row of a sparse matrix A.
So any body gives the cloth's base surface as A·V(w), and the viewer gets GPU morph targets for free (A·Δₖ).
- Tops and bodices come from the skin; skirts from MakeHuman's `helper-skirt` tube.
- Garment edges are the zero iso-line of a field on the canonical body, and triangles crossing it are clipped exactly.
  A test checks that the cut of a square follows a straight line and keeps exactly the right area.
- The fields:
  - **hem:** a plane;
  - **sleeve:** a plane at a fraction of the shoulder → wrist joint distance, intersected with "arm skinning weight > ½";
  - **armholes:** the iso-line where the arm's skinning weight crosses ½;
  - **neckline:** a crew, scoop or V profile below the neck-base joint.
- Joints and skinning weights come from MakeHuman's default skeleton (CC0), compiled into the model file.
  Joints are averages of base-mesh vertices, so the cut stays at the same anatomical place on every body.

**Draping on a body,** 0.03–0.1 s:
1. Offset by the ease (1–2 cm) along the normals; skirts flare horizontally towards the hem (A-line).
2. **Tension:** in each 1.5 cm horizontal slice, cloth moves towards the slice's convex hull,
   bridging the cleavage and the spine groove like a tape measure.
   A ray–polygon distance gives the hull radius in each direction.
3. **Hang:** below the bust, an envelope of hull radii is carried down around a vertical axis, so a loose top falls straight
   instead of following the waist.
4. **Taubin λ/μ smoothing,** a shrink-free low-pass filter. Boundary vertices smooth only along the boundary curve.
5. **Push-out:** cloth closer than 4 mm to the skin moves out along the nearest skin normal.
   Conversely, any covered skin vertex in front of its own cloth vertex pushes that vertex out.

**No skin pokes through.** That is the phase's acceptance criterion, and a test checks it for all 4 garment types on
5 bodies (thin, heavy, tall, male, female): 0 skin vertices in front of the cloth.
- Testing a skin vertex against its *own* cloth vertex matters. The nearest cloth vertex is wrong in creases,
  where it can be the opposite layer (the inner sleeve in the armpit).
- Without the push-out a few vertices poke through on extreme bodies (a dress on a heavy woman, a skirt on a heavy man).

| (skin vertices poking through) | avg F | heavy F | thin F | tall M | heavy M |
|---|---|---|---|---|---|
| dress: offset only / + smoothing / + push-out | 0/0/0 | 2/4/**0** | 0/0/0 | 0/0/0 | 2/0/**0** |
| skirt | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 2/0/**0** |

![bodies](../img/phase3_bodies.png)

**Following the sliders.** The garment mesh carries the body's 72 morph targets, so it moves with every slider on the GPU.
When the body settles, the exact drape is fetched and the shell is re-anchored:
base = P_exact − Σ wₖ (A Δₖ), exact at the current weights. This is the same idea as Phase 2's normal re-anchoring.

**Texturing.**
- The photo goes on the front through the planar front UVs.
- Elsewhere the fabric tile is mapped **triplanarly** on the shell's rest pose (x, y and z projections blended by |n|⁴).
  The planar projection stretches into streaks wherever the surface turns sideways, and the triplanar mapping removed them.
- The tile's normal map uses the "whiteout" triplanar blend (Golus 2017).
- The photo's normal map uses a cotangent frame from screen-space derivatives (Schüler 2013), so no tangent attribute is needed.

**Fabric shading** (one `ShaderMaterial`, the scene's shadow-mapped lights):
- Lambert + GGX specular + a **Charlie sheen lobe** (Estevez & Kulla 2017), the grazing glow of fibres.
- Presets (cotton, denim, satin, knit) set roughness, sheen and relief.
- Recolouring rotates the chroma around the luma axis in YIQ.
- Back faces are shaded as the darker inside of the garment.

**Render on demand.** The viewer used to redraw continuously, and on this laptop the backend's garment processing then ran
**5× slower** (an upload took 18–22 s instead of 3–5 s). The integrated GPU and the CPU share one power budget.
Now a frame is drawn only when the camera, the body, the garment or a control changes.

## Limitations

- **The cloth is a drape, not a simulation.** No folds form; wrinkles come from the photo's normal map.
  The planned mass-spring skirt drape (Phase 4 stretch) would add real folds.
- **One photo, front only.** The back is the plain fabric tile, so a print on the back of a garment is lost.
- **Necklines can't be seen in a silhouette.** A flat-lay photo shows the back of the garment through the neckline,
  so a V-neck must be chosen by hand. Otherwise the inside of the back is mapped onto the chest.
- **Narrow scope.** The landmark rules are tuned for tops, dresses and skirts photographed from the front;
  trousers and shorts have their own detector.
- **Trouser legs laid flat often touch**, so the visible gap between them (our crotch) starts low and the legs read
  short. Leg-length estimates outside a plausible range for the type are ignored (pants keep full length);
  the slider corrects the rest.

## Added later (5 Nov): silhouettes, trousers and shorts, underwear

**Silhouette-driven shape.** The cut fixes lengths, but two garments of the same length used to get the same cloth,
so a peplum top looked like a t-shirt. Now the photo's outline also shapes the 3D cloth:
- Width profiles are measured row by row from the armpits (a skirt's waistband) to the hem: on the photo's mask, and
  on the rendered front view of the shell. Only the run of garment pixels around the centre line counts, so sleeves
  hanging beside the body are ignored.
- Both profiles are divided by their width just below the armpits. That cancels the constant factor between a garment
  laid flat (½ girth wide) and one worn (girth/π), which is the same idea as the length ratios of the cut.
- Their ratio, smoothed and clamped to 0.8–1.8, scales every horizontal slice of cloth about its centre
  (`Shell.radial`), then the shell's front view is re-rendered for the texture warp.
- Flared cloth hangs freely like a skirt (full "hang"), so a peplum doesn't follow the body back in below the hips.
- On a synthetic peplum the ratio goes 1.0 at the chest → 0.88 at the waist → 1.35 at the hem, and the cloth flares
  accordingly (a test). It also narrows fitted tops and widens A-lines.

**More garments.** Tank top (a top with the armhole cut), shorts and trousers.
- Bottoms are cut from the skin of the hips and legs: a waistband plane at the navel, each leg cut along its own
  hip → ankle axis at the leg-length fraction, hands (hanging beside the hips) and feet excluded.
- Draping works per group: the hips, then each leg separately, because one convex hull around both legs would web
  them together. A slanted leg hangs about its own centre line, not a vertical axis (otherwise the legs bulged at the
  knee like harem pants).
- CLIP got three new classes; the trousers sample comes from the same Smithsonian collection.

**Underwear.** A bandeau bra (female) and briefs (both), built by the same shell machinery with plain charcoal
fine-rib knit textures, served as built-in garments. So they fit every body, follow the sliders on the GPU and are
re-draped exactly when the body settles. 0 skin vertices poke through on the 5 test bodies. A worn garment hides the
piece it covers, which also avoids two layers of cloth competing for the same few millimetres; a toggle hides them all.

## Added later (5 Nov): outfits, Indian garments, sizes

**A top and a bottom together.** The viewer has two garment slots. Bottoms (skirt, shorts, trousers, lehenga, lungi,
dhoti) go in one, tops (t-shirt, tank top, shirt, kurta) in the other; a dress or saree is a full outfit and takes off
the bottom. The top is draped over the bottom: `/fit` takes `under` (the bottom's id and size), the backend drapes the
bottom first and makes the top clear it as well as the skin.
- Per horizontal slice of the top, every vertex moves out along its ray until it is 8 mm outside the convex hull of
  the bottom's slice at that height (`Shell._enclose`). Moving whole slices radially keeps the cloth smooth; pushing
  single vertices along the bottom's normals made spikes of up to 80 cm on a heavy body.
- Small residuals are pushed locally with a capped step (≤ 1.2 cm per pass, only within 4 cm), alternating with
  smoothing and the skin push. The bottom's open edges and up/down-facing cloth are left out, since their normals
  point anywhere.
- Fixed on the way: the hang envelope ignored partial slices (a waistband over a big belly is an arc that does not
  contain the hang axis), which had flared trousers and dhotis out into "ears" at the waist.
- Measured on an average woman and a heavy man: a top moves at most 6–15 cm (p99 5–12 cm) to cover the bottom, and
  ≤ 19 of ~1,500 bottom vertices end up within 3 cm in front of the top (kurta over a dhoti on the heavy man; 0 for
  most pairs). The viewer draws the top with a polygon offset, which hides near-coincident ones.

**Indian garments.** Kurta (long top with long sleeves and a V neck, hanging well below the hips), saree (a cropped
choli, the pallu as a band across the body from the left shoulder to the right hip, lifted 9 mm over the choli, and a
skirt to the ankles), lehenga (a flared ankle-length skirt), lungi (a straight wrap to the ankles) and dhoti (baggy
trousers to the shin). Sarees, dhotis and lungis are draped lengths of fabric, so their photos rarely show a garment
outline to cut from: they use the default cut and the photo's fabric tiled over the whole garment (triplanar, 15 cm
tiles). CLIP has prompt ensembles for the five new classes.

**Sizes.** `tryon/sizing.py` holds standard women's and men's letter-size charts (XS–XXL: the bust/chest, waist and
hips each size is made for). The recommended size is the smallest whose chart values reach the body's measurements
(within 1 cm) for the measurements that matter: bust for tops, waist and hips for bottoms, all three for a dress. A
garment of a given size is scaled slice by slice by chart girth / body girth, interpolated between the hip, waist and
bust levels (clamped 0.8–1.35), so a bigger size hangs looser and a too-small one is shown skin-tight and reported
"too small". The fit report (body vs. chart per measurement: fits / loose / too small) comes back in response headers.
Example: average woman (bust 89.9, waist 75.2, hips 98 cm) → kurta M, trousers L (the waist is just over M's 74 cm).

## Added later (12 Nov): real product photos, generative fill, kurta shape

Tested on a kurta photographed on a dress form with a hanger (Wikimedia Commons, CC BY 4.0), which went wrong in
four places. Each fix is general, not kurta-specific:

- **Type.** CLIP said "shirt" (0.71; kurta 0.08): it reads style (collar, buttons) more than proportions. A shape
  prior now multiplies CLIP's probabilities by a logistic likelihood of the garment's length over its body width
  (≈ 1.2-1.8 for t-shirts and shirts, ≥ 2 for kurtas and dresses), then renormalises. The kurta becomes kurta
  (0.45, dress 0.25); every sample photo keeps its type.
- **Hanger and stand.** U²-Net keeps them as part of the object, which hid the neckline. A k-means palette of the
  torso's centre (prints included) defines the garment's colours; blobs in the top quarter far from all of them that
  reach the top of the outline are cut from the mask. Background showing through inside the outline (between a
  hanging sleeve and the body) is excluded from the texture source the same way (close to the backdrop's colour, far
  from the palette).
- **Hidden underarms.** Long sleeves hanging over the body hide the underarm; the first visible gap between sleeve and
  body is near the elbow, which made the sleeves short and squashed their print. If the detected underarm is more than
  0.75 torso widths below the neck, it is put at 0.5 widths (where sewn tops have it); the cuff search still uses the
  point on the outline.
- **Kurta shape.** It used to be a bodice plus a separate skirt tube from the waist, which flared like a peplum. The
  skirt is now draped together with the body as one group, so the hang envelope carries straight down from the chest:
  the radius changes by ≤ 3 % across the waist (a peplum-like cut: up to 19 %). Its length is measured from the
  armpits (a straight kurta has no narrow waist to measure from), at least mid-thigh; the photo's width profile is not
  used for kurtas, since hanging sleeves widen its upper rows. Default: knee length, flare 1.5 cm.

**Generative AI: LaMa inpainting** (Suvorov et al. 2022, big-lama ONNX export, Apache-2.0, 208 MB, CPU ≈ 7 s per fill
after a warm-up run at server start). LaMa is trained adversarially to fill large masked regions; its fast Fourier
convolutions see the whole image in every layer, so it continues stripes and checks into a hole, where pull-push
averaged them to a grey smear. Used twice:
- *Texture gaps*: panel pixels inside the garment's silhouette with no photo pixel (hidden by a sleeve, the cut-out
  stand, the outline's fringe) are inpainted; pull-push only fills outside the silhouette (texture filtering margin).
  On a striped test image the fill correlates with the true stripes (r > 0.6), and the photo's own pixels are kept.
- *Back fabric*: a large patch (pattern repeats included) is rolled by half its size, so its edges meet in a cross in
  the middle, and the cross is inpainted: a tile that repeats seamlessly without the kaleidoscope look of mirroring.

Without the model file the classical Telea inpainting and the mirrored tile are used. The test suite disables LaMa
for speed except in its own test.

Remaining: shading baked into the photo (a fold's shadow) repeats with the back tile; side slits are not modelled.

## Added later (15 Nov): outline editor, sideways photos, hangers, sleeve shapes, tops over bottoms

**Outline editor.** "Adjust outline…" in the garment panel opens the upright photo with the garment mask (outside
shaded). Add / Erase brushes (size, undo, reset) edit the mask at the photo's resolution; Apply sends it as a PNG to
`POST /api/garment/{id}/outline`, which keeps only its largest component, re-runs the photo analysis after
segmentation (CLIP, fabric tile, texture source) and rebuilds the cut and textures. "Rotate 90°" in the same dialog
turns a photo by hand (it is then segmented and classified again). Every garment serves `source.jpg` and `mask.png`
for this.

**Sideways photos.** OpenCV already applies a phone's EXIF orientation, so a sideways photo really shows the garment
on its side. CLIP's zero-shot prompts cannot tell ("an upside-down photo of a shirt" vs "... upright": 31/52 right on
rotated photos; its best class score alone: 36/52). Its image embedding can: a linear probe (4-way logistic regression,
`scripts/train_orientation.py`) trained on 69 garment photos × 4 turns × mirrored. One view alone is right 62 % of
the time (5-fold CV over photos); voting over the photo's 4 turns (hypothesis "turned by o" predicts turn o + j for
the view turned by a further j; joint log-likelihood) is right 98.6 %. Above a confidence of 0.4 (93 % of uploads)
it was right every time in cross-validation, and no upright photo was turned, so the photo is then turned and
segmented again; below it the panel asks the user to check (Rotate in the outline editor).

**Hangers.** Besides the colour test (blobs at the top far from the garment's palette), a hook of the garment's own
colour is trimmed by shape: rows at the top of the outline that are one narrow run near the centre (a camisole's
straps are two runs). Hanger pixels inside the final outline (in front of the collar) are kept out of the texture
source, so LaMa paints fabric there. Whatever remains can be erased in the outline editor.

**Puff and bell sleeves.** Two cut parameters (0-1), set from the photo and by sliders. In 3D, each sleeve vertex's
distance from the arm's axis (shoulder joint → wrist) is scaled by 1 + puff · 1.2 · sin(πt) + bell · 2 · t²
(t = 0 at the shoulder, 1 at the cuff), faded in from the armhole by the arm's skinning weight. Reading them from the
photo: the sleeves' area over the squared underarm distance (fullness) rises steadily with either parameter on
renders of our shells, for short and long sleeves; a sleeve ≥ 1.2 × as full as a plain one of the same length has a
shape. Where the extra width sits tells which: a bell is wider at 80 % of its length than halfway (cuff/middle ratio
above the plain sleeve's + 0.15); a puff is gathered back in. Very short sleeves count as puffs. The amount comes from
inverting the fullness calibration (analysis by synthesis, as for lengths). On drawn test tops: plain → plain,
puff → puff 0.51, bell → bell 0.80. The hidden-underarm rule now applies only to sleeves hanging down beside the body
(a puff also hides the underarm corner but sticks out).

**A top keeps its shape over a bottom.** Trousers hang loose by design, so a kurta draped over them had to clear
their full width around both legs and went A-line and boxy. (A first fix pressed the covered trousers flat against the
skin, but they then sprang back out just below the kurta's hem, right at calf height: "swollen calves". Replaced by
the fitting described below, the same day.)

## Added later (15 Nov, evening): trouser legs, and bottoms that fit inside tops

**Swollen calves.** Two causes, measured as each leg's radius at every height (woman, kurta over trousers): 5.4 cm of
body at the knee and calf, but trousers 6.0 cm at the kurta's hem, 8.5 cm at the calf and 6.3 cm above the ankle.
1. A trouser leg hung only 45 % of the way out from the thigh, so 55 % of the leg's own shape (the calf's bulge, the
   ankle's dip) showed through, exaggerated by the ease. Now a leg hangs fully from the thigh, and the hang envelope
   may shrink by at most `Cut.taper` (cm per cm of drop, 0.05 for trousers, 0.07 for a dhoti; a slider) as it is
   carried down: a tube narrowing smoothly from the thigh that touches the calf only where the cut is tighter. The
   leg's axis is each slice's outline centroid (a vertex mean drifts where vertices crowd one side and bulged rings).
   Radius from the thigh down (woman): 10.5, 9.8, 9.4, 9.0, 8.6, 8.5 (calf: +2 mm), 8.4, 8.0, 7.5 cm at the hem.
2. The flattened trousers under the kurta sprang back out over 8 cm below its hem. Now a bottom under a top is only
   *gathered in where the top is tighter* (`Shell.place(inside=...)`): in every horizontal slice of the top draped
   alone, cloth outside the top's outline (shrunk by 1 cm) moves in along its ray, checked against the slices at,
   above and below its height (the top clears whatever lies within one slice); where the top's surface dips inside
   its outline (the small of the back), cloth less than 1 cm behind it moves in along the top's normal. Below the
   hem this fades out over one slice plus 4 cm, so the visible part of the trousers hangs exactly as it would alone.
   Where a fitted top leaves less room than two layers need (a t-shirt sits 1.5 cm off the hips), fitting inside the
   top wins over the bottom's skin clearance, but only above the top's hem, where nobody sees it.
   The top's outlines come from points spread over its triangles: a skirt tube's vertex rings are ~3 cm apart, so a
   1.5 cm slice of vertices alone can hold only an arc.

Two latent layering bugs surfaced on the way and are fixed: the top's "clear the garment underneath" step took its
rays from the mean of the top's own slice (an arc at the front for a partial slice: vertices flew 17 cm sideways), now
from the centroid of the inner garment's outline; and the local push moved the top along the *inner* garment's normal
(sideways in the crease of a dhoti's seat, which with smoothing pulled the kurta 1.4 cm in), now along the top's own
normal where the two surfaces face the same way. Trouser legs also stay 1 cm apart at the midline (hanging fully from
the thigh their inner sides met, and the front view, used to calibrate the cut, lost its crotch gap).

Result, on an average woman, a man and a heavy man, kurta or t-shirt over trousers or a dhoti: no bottom point in
front of the top's surface anywhere it covers (was up to 59 for the dhoti); the kurta moves ≤ 1.2 cm from its shape
alone (95 % of it ≤ 1 mm); a t-shirt ≤ 4.3 cm at its hem (95 % ≤ 5 mm).

Tried and dropped: reading the taper from the photo (thigh over hem width, calibrated on renders). Widths of a garment
laid flat (half the girth) and worn (seen from the front, where hips are much wider than deep) do not compare like
lengths do; the sample trousers read as no taper at all, i.e. palazzo-wide legs.

## Added later (16 Nov): slimmer trousers, palazzos, skirts under a top

**Slimmer trousers.** Default taper 0.05 → 0.075 and ease 1.2 → 1.0 cm; and a size's extra hip room (girth
scale) now fades out over the first 30 cm below the crotch, so a size L widens the seat and thighs, not the whole
leg. Average woman, thigh → hem: 10.2, 9.8, 9.4, 9.0, 8.5, 8.2, 7.8, 7.7, 7.7, 7.3, 6.5 cm at taper 0.065 (it was
10.5 → 9.4 → 8.5 → 7.5); 0.075 narrows the lower leg by about another 0.5 cm.

**Palazzos** (new kind, a bottom): wide legs hanging straight from the hips and flaring towards the ankle — a
negative taper (-0.06) grows the hang envelope down the leg. Cloth that hangs freely from the waistband
(looseness 1: palazzo, dhoti) starts each leg's envelope from the hips' outline on its side (`_drape(seed=...)`),
so the leg falls on from the seat and hip instead of stepping in to its own thigh, and gets 48 smoothing passes
instead of 12 (moving that far left ripples on the coarse leg mesh). The legs stay 1 cm apart at the midline.
CLIP has a palazzo class ("palazzo pants", "flowy palazzo trousers", …); generic phrases like "wide-leg trousers"
pulled ordinary pleated trousers over, so they were left out. Wide trousers and palazzos remain close for CLIP
(sample trousers: pants 0.41, palazzo 0.39).

**Skirts and wide legs under a top.** A lehenga under a kurta was gathered in under the kurta, then fanned straight
back out to its full flare below the hem: a balloon. `_Confinement.carry_down` now takes in all hanging cloth
(skirt and leg groups) below the top's hem by the amount it is gathered at the hem, per direction from the top's
centre (cloth already inside, like the inner sides of trouser legs, is left alone): it keeps flaring at its own
rate but from where the top lets it out. Lehenga radius just below the kurta's hem is now within 2 cm of the
kurta's hem (it was ~10 cm wider); nothing shows through for lehenga or palazzo under a kurta or t-shirt, and the
kurta keeps its shape to ≤ 1 cm.

Known: re-cutting a *trouser* photo as a skirt or lehenga leaves the gap between the trouser legs to the texture
fill, which paints a pale wedge at the front (a skirt photo has fabric there).

## Added later (22 Nov): palazzo shape, peplum tops, straight-cut trousers, fits for tops

**Palazzo no longer boxy.** It hung freely from the waistband (looseness 1), so it fell as a box from the waist and
the legs bulged out of it. Now it is fitted at the waist and hips like trousers (looseness 0.45) and its legs flare
strongly from the thigh (taper -0.12): the classic fitted-hip, wide-hem silhouette. (-0.18 made the legs meet like a
skirt.)

**Peplum tops** (new kind, a top): a fitted bodice ending 3 cm below the helper-skirt's top, plus a short skirt piece
(default 12 % of waist -> ankle, flare 7 cm) — the dress construction, short. Its length and flare are read from the
photo like a dress's (waist = the narrowest row between armpits and hem), with its own calibration grid for short
lengths (0.08-0.35); sleeves are detected like a dress's (has_sleeves), and puff/bell sleeves apply. CLIP's peplum
phrases moved from the t-shirt / tank-top classes into a peplum class.

**Straight-cut trousers** (new kind): `Cut.taper_below_knee` sets a second taper rate below the knee (the knee joints'
height): 0.07 from the thigh to the knee, 0.005 below, so the leg falls straight to the hem (within ~1 cm from the knee
down), where the default trousers keep narrowing (now labelled "Trousers (tapered)").

**Fit for tops** (`Cut.fit`, a select for t-shirt, tank top, shirt, peplum, kurta, dress): fitted (-0.6 cm ease, the
cloth follows the waist in), regular (as cut), loose (+1.5 cm, hangs 85 % from the bust), oversized (+3 cm, hangs
straight). The extra room is added along the surface normal, sleeves included, and fades in from the neckline to the
bust. A first version also scaled the body cloth's girth (×1.06 / ×1.15): that floated the neckline off the neck and
tore the body cloth away from the (unscaled) sleeves at the armholes, so it was dropped. Measured on three tops:
median cloth-to-skin distance below the bust rises fitted < regular < loose < oversized; necklines move < 1 cm.

**Field test (22 Nov).** One open-licence photo per garment type (Openverse, Wikimedia Commons, The Met Open Access),
uploaded in the viewer without a type, on the default body. Type detected correctly for 9 of 15 (misses: tank top ->
skirt, peplum -> dress, lehenga -> skirt (0.34 vs 0.32), lungi -> saree, tapered -> straight trousers (0.34 vs 0.33),
dhoti photographed on a person -> kurta). After correcting the type, 8 results were good (t-shirt, kurta, saree, skirt,
lungi, shorts, both trouser cuts), 1 usable (shirt: sleeve embroidery landed on the shoulders) and 6 poor: photos with
more than one thing in them (lehenga with its blouse, a dress form's neck read as puff sleeves, a dhoti on a person),
the peplum read too long, a sheer mesh tank top, and the palazzo's print smeared over the flare. 12-26 s per photo
(the first upload ~108 s while the networks warm up). One photo per type is a spot check, not an accuracy figure.

## Added later (22 Nov, later): fewer types, and fixes from the field test

**Removed garment types:** saree, lehenga, dhoti and lungi (with the saree's pallu piece, the fabric-tile mode for
draped garments, their CLIP classes and their size rules). Eleven types remain: t-shirt, tank top, shirt, peplum top,
kurta, dress, skirt, shorts, tapered and straight-cut trousers, palazzo.

**Fixes, each traced to a field-test failure:**
- *Embroidered sleeves were cut off as a "hanger".* The hanger test drops blobs at the top of the outline whose colour
  is far from the garment's palette; the shirt's black sleeve bands reached the top edge and were dropped. Hangers and
  stands are centred, so only blobs within 20 % of the width from the centre count now.
- *A flat shirt with its arms straight out had its neck points on the sleeve ends.* Its whole top edge is one shallow
  concavity; a neckline is narrow, so hull ends farther than a quarter of the width from the centre are ignored.
- *A dress form became puff sleeves.* Colour cannot tell a white form from white lace (distance ~14 against a
  threshold of 28), texture can: the form is ~4.5x smoother. A narrow centred column at the top (the form's neck)
  plus the smooth region connected to it in the top 30 % is removed, only when the garment itself is textured (median
  edge energy >= 40), followed by an opening that clears slivers along the form's edge. A plain garment is as smooth as
  a form and is left alone.
- *Strapless dresses.* A new neckline: the bodice is cut straight across 5 cm above the bust, front and back.
  It is detected for dresses and peplums when, below the top 2 %, the outline's top rows are one run nearly as wide
  as the bodice; landmarks of strapless outlines use the top edge's corners and the narrowest row of the upper half
  as the waist (on photo and render alike, so the length calibration works: 1.6 / 2.6 / 3.6 / 4.5 for 0.25-0.85).
  Sleeves on a dress are looked for in its top 22 % only (a full skirt filled the old top third).
- *Ball gown ballooned.* The photo's width profile is made non-decreasing from its waist down (its rounded hem
  corners said the skirt narrowed again), so the target is a bell, never a balloon (see also the second round below).
- *Peplum called a dress, too long, puff sleeves.* Peplums are exempt from the short-top length prior (a tunic
  peplum is long and narrow-waisted); an outline cue (hem > 1.25 x the waist, waist -> hem < 1.4 x top -> waist)
  multiplies peplum by 3 and dress by 0.5. Drop-waist peplums: `Cut.seam` lowers where the flounce starts (the bodice
  runs on to it), set from the photo's first row 10 % wider than the waist, converted geometrically with the body's
  lengths (on renders the bodice follows the hips, so that row cannot be found there). Short sleeves need 1.48x the
  plain fullness (was 1.2) to count as puffs.
- *Palazzo print smeared.* The legs touched in the photo, so the outline had no crotch until the hem and the warp
  stretched the strip between them over each leg. A thin backdrop-coloured line near the centre reaching the gap at
  the hem is cut open again (`segment.open_leg_gap`).
- *Trouser types near a coin toss.* With both legs separate at 60 % and 95 % of the height, hem/knee < 0.8 says
  tapered (x2), >= 0.85 not tapered (x0.5), > 1.1 palazzo (x2), and two legs rule out skirt and dress (x0.3). Leg width
  against the waistband did not separate palazzos from straight-cut trousers (0.49 vs 0.47), so CLIP decides those.
- *Tank top.* The stand-in in the first test was titled "Mesh Peplum Top"; a real singlet (The Met) replaced it.
  Sleeveless armholes are now the deepest side notch in the upper half (a singlet widening to its hem made the outline
  walk overshoot). Singlets' armholes are deeper than the shell's, which makes them read short: tank-top lengths
  below 0.45 are treated as misreads (default 0.65 kept). That is a guard, not a measurement.

**Second round of fixes, from re-running the field test on the eleven types:**
- *Tank top ballooned at the belly* (front and side). The silhouette scale (photo width / cloth width per height)
  was measured once, on the cloth as cut, but a scale above 1 also lets the cloth hang freely from the bust
  (`Shell.drape`), which widens it again: a straight singlet on a curvy body overshot the waist (1.09 for 1.01), and
  the photo's rounded hem corners (0.46 on the last row) pulled the hem in. Now `fit_silhouette` draws the reshaped
  cloth again, measures it and corrects the scale, three damped steps (exponent 0.7; mean width error 0.13 -> 0.03),
  and the hem row is treated as noisy like the armpit row.
- *Oversized t-shirt came out cropped with puff sleeves.* Two causes. The hanging-sleeve test summed mask values
  (0/255) against a pixel count, a threshold 255x too low, so a few stray pixels moved one armpit into the sleeve.
  And a dropped-shoulder tee shows its underarm 0.8 x the torso width below the neck (sewn tops 0.4-0.66), so
  lengths measured from there read 0.3. The hidden-underarm rule now covers dropped shoulders too: beyond 0.75 x the
  width, both armpits go to 0.5 x the width below the neck for measuring, and the visible ones are kept as
  `underarm_l/r`; above them the silhouette profile takes the body as straight (the rows hold sleeve too). The tee
  now reads hip length (0.91) with elbow sleeves (0.37), plain.
- *Long tops ended like a bodysuit.* A top's cloth was also cut where the thigh bones' weight passes 1/2, so a hem
  near the crotch rose to the hips at the sides (its height varied by 9 cm, a leg opening in front). The hem is at
  most 0.92 of the way from the waist to the crotch, so the legs are below it anyway: that cut is gone, and a long
  t-shirt or shirt now ends level (within 2 cm).
- *Gown had a ledge 10 cm below the waist.* Our skirt piece starts at the hips; the bodice above it flared with the
  photo's bell, hung from the bust and stuck out over the skirt's top. A flaring scale no longer makes a dress's
  bodice hang from the bust (`Shell._drape(round_flare=True)`), and the scale grows at most 0.2 per profile step
  (~5 cm) going down, instead of taking the photo's width at once (that made a shelf). See below for where it starts.
- *Gown was a gourd in side view* (wide at the hips, pinched at the knees, wide at the hem) on the viewer's default
  body. Skirt cloth hangs from the slices above it, but the photo's scale was applied after the hang, slice by
  slice: the hips (scale 1.7) stuck out over the cloth below them, scaled less because the skirt's own flare
  already widens it. For skirt cloth the scale now comes first (`Shell._drape(scale_first=True)`), so what hangs
  below a widened slice falls from its widened outline. The skirt's front-to-back depth no longer shrinks going
  down (it shrank by 6 cm below the hips before).
- *Gown bulged at the back of the hips* (reported after the second round). Three causes, measured on the viewer's
  default body as the skirt's front and back extents per 5 cm slice:
  1. The flare started at the skirt piece's top, the hips, 10 cm below the photo's waist, so the gown's dome sat at
     the hips. Now the flare ramps up from the photo's waist, and the bodice between the waist and the skirt
     widens with it (it is the same cloth line in the photo).
  2. Widening multiplied each vertex's distance from its slice's centre, which magnified the body's shape: the seat,
     farther from the centre than the belly, became a bustle. Skirt cloth (and a dress's bodice) now widens round:
     every vertex moves out by the slice's mean radius x (scale - 1) (`_widen_round`).
  3. Widened along the body's own line, the waist ~4 cm in front of the seat, the back flared 2.8x as much as the
     front over the skirt's top 25 cm. A flared skirt now hangs centred under the waist: slices move towards the
     vertical line through the body's middle at the waist, smoothly over 30 cm, as far as the photo flares the skirt
     (`_CentreLine`). The widening's middle and the line come from the body, not the cloth: a 1.5 cm slice of a
     skirt often holds only part of a tilted ring, whose own middle is far off, and the resulting sawtooth was
     smoothed into a 3 cm bump and dip in the front.
  Also, a widened skirt falling from its widest slice keeps flaring (12 mm per 10 cm) instead of dropping as a
  column, and the hang envelope's taper now follows the height actually dropped between slices (empty slices were
  skipped, which halved the rate on a skirt's 3 cm rings; trouser legs move by at most 6 mm). Over the skirt's top
  25 cm, front and back of the field-test gown now flare 6.7 and 6.5 cm (were 4.3 and 9.6); its front-view widths
  still match the photo (mean error 0.05).

## Added later (23 Nov): trousers at the crotch, the gown's depth, men's field test

**Trousers looked like male anatomy on a woman.** At the crotch midline, trousers over the built-in briefs stood
7.4 cm in front of the body (it should be the ease, 1-2 cm): a rounded pouch. Three causes, each measured on the
viewer's default body:
- The trousers' hips cloth is draped with tension 0.8 (a tape measure spanning dips) and hangs from the waistband
  (looseness 0.45). In a slice just above the crotch, the convex hull spans from the front of one thigh to the
  other, in front of the pubic area, and the hang adds the belly's reach. Now, over the last 12 cm above the crotch
  (`CROTCH_FADE_DM`), tension and hang fade out at the front (by the vertex's direction from the slice's middle;
  the seat still spans), so the cloth follows the body with its ease. Briefs get the same (2.6 cm -> 0.6 cm).
- Layering pushed the trousers outside the convex hull of the briefs at each height, which spans the same dip. The
  hips of trousers now clear the outline of what is under them (`_outline_radius`: the farthest point in each 3
  degrees, interpolated around, since the briefs' vertices are ~15 degrees apart there; a gap over 60 degrees -
  part of a ring - falls back to the hull). A trouser leg clears only what is on its own side of the midline.
- The envelope's taper is applied per height actually dropped (empty slices were skipped; see the gown below).
Now 1.8-1.9 cm at the crotch for all four bottoms of the field test (was 6.7-7.4). On the male body the trousers
stand ~3 cm in front there, which is the shape of a man's body under them.

**The gown looked inflated around the hips and seat.** Seen from the front it matched the photo (relative to the
waist the render's widths are within 0.13 of the photo's at the hip samples). The photo shows width only; widened
round, the skirt gained as much depth as width, ~10 cm more front and back at the hips. A skirt now gains half as
much depth as width (`SKIRT_DEPTH = 0.5`): 43 cm deep at the hips on a 37 cm body (was 57).

**Men's field test.** Seven men's garments on the viewer's default male body (178 cm, 80 kg): photos from
Openverse and Wikimedia Commons (The Met's image server now blocks scripted downloads), one per type that men wear;
no clean photo of men's tapered trousers turned up, so the unisex track pants of the women's test were reused.
Types detected from the photo: 4 of 7 (a tank top read as a t-shirt, 0.38 vs 0.34; a long white kurta as a shirt,
0.59; knee-length board shorts as trousers, 0.39 vs 0.33). After correcting the type: 5 good, 1 usable (the tank
top, a boxy vest), 1 poor (a chambray shirt photographed with its sleeves folded down over its front: the outline
has no sleeves, so they came out as short puffs and the folded sleeves were textured onto the body).

## Added later (23 Nov, later): the chambray shirt, singlets that cling, a gown that hangs

**A shirt photographed with its sleeves folded over its front** (the men's field test) came out with short puff
sleeves and the folded sleeves printed on its body. The outline has no sleeves then: on one side the cuff point the
detector finds is the underarm itself, so the sleeve read 0.12 (the calibration's minimum) and the area at the
shoulders read as a full puff. Now, when the outline shows no sleeve on a side (cuff within 0.15 x the armpit -> neck
height of the underarm, `cut.sleeves_unseen`) or a shirt's sleeve reads shorter than 0.2 (`PLAUSIBLE`), the sleeves
keep the kind's own length (a shirt's 0.92), stay plain, and their cuff landmarks are dropped, so the texture warp
does not stretch the shoulders down the sleeves; they get the photo's fabric from the fill. The photo's front still
shows the folded sleeves (the shirt under them was never photographed). Every other sleeved field-test photo keeps
its measured sleeves. Also: the last three rows of a top's width profile may widen but no longer narrow. Narrowing
there comes from rounded hem corners, a shirt's curved tails or cuffs folded down over the hem, and pulled our level
hem in like a band.

**Singlets were boxes.** Laid flat, a knit singlet is straight; worn, it clings. Matched to the flat photo's straight
outline (scale up to 1.3 at the waist) and hanging from the chest, the men's tank top stood 18 cm wider and 12 cm
deeper than the man's waist. A singlet's silhouette scale is now capped at 1.0 (`PROFILE_RANGE_KIND`: it may
narrow, not widen), it hangs only as loosely as its cut says (`CLINGS`, looseness 0.05), and the photo's width no
longer makes it hang freely. Now 5 cm wider and 4 cm deeper than his waist (the ease), and it follows a woman's bust
and belly. The Fit menu's loose and oversized still give a roomy one.

**The gown still looked inflated on the body.** From the front it matched the photo, which is the trouble: the photo
is a 1950s gown on a dress form, whose skirt domes out under the waist over a petticoat. The skirt's scale may now grow
only 0.07 per profile sample (~4 cm) below the waist, not 0.2: about 20 degrees from vertical, as a full skirt hangs
without a petticoat. It is an A-line to the photo's full hem: 55 cm wide at the hips on a 36 cm body (was 69), standing
out 7-9 cm a side in the first 10 cm below the waist (was 12-16). Front to back it gains 0.3 of its widening (was 0.5).
With the skirt this close, hanging it fully under the waist line pushed the front out; it now hangs under the waist as
far as it is flared at each height (full at 2x), so front and back flare alike. The front view no longer copies the
photo's dome (mean width error 0.10, was 0.05).

**Backdrop showing through, in shadow.** The chambray shirt lay on a wooden floor, and the floor showed through two
gaps between its folded sleeves and its body. The gaps are in shadow, 25-54 darker than the floor around the shirt,
so the backdrop test (within 20 of the backdrop's colour, CIE Lab) kept them as fabric, and the wood was printed on the
shirt. On a coloured backdrop (chroma over 15) a shadow of it now counts as backdrop too: its hue (a, b within 10) at up
to 60 darker, where far from every garment colour. Not on white, grey or black backdrops: a shadow there is grey, and
so are pale petals of a print photographed on white (a wider plain threshold took them on the palazzo). Of the 18
field-test photos only the shirt changes. The garment's colour palette (k-means) now starts from a fixed seed: it drew
from OpenCV's global generator, so the same photo could be cut slightly differently depending on what ran before.

**A woman's bra on the man (frontend).** Switching to the male body right after the page loaded: the women's
underwear, requested at load, could arrive after the men's and stay (the old function cleared its layers before its
request returned), so a man wore the bandeau bra under his top and two pairs of briefs. `loadUnderwear` now drops
replies to all but its latest call. Reproduced three times out of three with the old function in headless Chrome
(three cloth meshes in the scene), none of three with the fix (one).

## Added later (27 Nov): the chambray shirt, mapped from its torso

**The shirt photographed with its sleeves along its sides** (one folded across its front) had long plain sleeves since
23 Nov, but its front was skewed: the whole outline, sleeves and all, was mapped onto the cloth's front, and its armpit
landmarks were the outer edges of the sleeves. With sleeves the outline does not show, only the torso is mapped now
(`process._torso_only`): the band between the hem corners, with its underarms half the band's width below the neck,
as for a sewn top. The cloth's sleeves (`_sleeve_pixels`) get the photo's fabric tile repeated at the photo's scale
(`_fabric_on`), not a generative fill (which came out smooth beside the woven body). The yoke, collar, placket and
pockets now come out symmetric and centred. A wide shallow top edge no longer keeps a neck centre point off the
neckline (`landmarks.py`: it pulled a shoulder onto the cloth's centre front). The width profile ignores holes inside
the outline (an area erased in the outline editor).

**The fabric tile** repeated on every garment's back (and now on unseen sleeves) is taken from the garment's main
fabric: the larger of two k-means colour groups (`texture._main_fabric`). Windows are scored by edges after a slight
blur (0.4 % of the garment's size; the weave's own grain hid seams and folds), by colour distance from the main
fabric, and by how much of the other group they hold. If the best window still crosses a few seams (2-12 % of its
pixels above the 90th edge percentile), a smaller one is tried; prints, with edges everywhere, keep the first size.
The shirt's tile had been its denim placket, a snap and a folded cuff; it is plain chambray now. Across the 18 field
photos no back or side got worse, and the men's t-shirt and singlet lost streaks from their old tiles.

**Floor in deep shadow.** At the edges of the gaps beside the shirt's sleeves the floor is 77 darker than around the
shirt and 24 off its hue, beyond the shadow rule. On a coloured backdrop a gap found by colour now grows into the
pixels next to it (up to 1.5 % of the garment's size) that are no garment colour. Only the shirt (+2,900 px) and the
men's board shorts (+29 px) change.

**Still off:** the forearm and cuff folded across the shirt's front stay printed on it (the photo never shows the
shirt under them). Erasing them in the outline editor does not help: the erased stroke reaches the outline's edge,
which moves the landmarks and twists the mapping.

## Added later (27 Nov, later): outlines, and singlets read as t-shirts

**The chambray shirt's outline lost its collar.** A shirt laid flat has its collar standing up between the shoulders, a
narrow centred column at the top: the shape `_remove_form` looks for (a dress form's neck). The shirt is woven, but one
smooth patch on its collar (the brand label, dark and flat) was connected to the column, and the whole column went,
plus slivers along both shoulders (12,700 px). A form's neck is smooth throughout: now at least 35 % of the column must
be smooth (`FORM_NECK_SMOOTH`; the collar 13 %, the field-test dress form 51 %, the synthetic one 75 %). Next the hanger
step took the dark shadow under the collar's fold for part of a hanger; blobs at the top now count as a hanger only from
1 % of the garment's area (`HANGER_MIN_AREA`: the kurta's black hanger 2.5 %; the collar's shadow 0.4 %, the shorts'
drawstring 0.5 % and the palazzo's label 0.65 %, all the garments' own parts, are now kept).

With the collar back, the neck points went wrong: with no neckline dip, the topmost points beside the centre put one on
top of the (tilted, off-centre) collar and the other on a shoulder, a skewed front. Without a dip the neck points are
now the hollows where the collar meets the shoulders when both exist; and a neckline dip must be at least 1 % of the
width deep (a slanted collar edge, drawn in pixels, has 1-px steps that passed for one). All field-test tops keep level
neck points (within 1.5 % of the height).

The outline drawn on the photo (the viewer's "outline and landmarks" and the reports) is the whole garment again: for
sleeves the outline does not show it had shown the torso band that is mapped, which looked like a failed outline.

**A men's singlet was read as a t-shirt** (CLIP 0.38 vs 0.34) and the t-shirt made from it was boxy and uneven: its straps
were read as elbow-length puffed sleeves. Outline widths do not separate singlets from t-shirts (an oversized,
dropped-shoulder tee is as narrow at the top as a singlet). What does: the hollow at each side of the outline's upper
half starts, under a sleeve, at the sleeve's end, at the garment's full width (0.49-0.51 of it from the centre on every
sleeved field-test top), and as an armhole at a strap, inside it (0.32-0.40 on both singlets) (`landmarks.armholes`).
Armholes on both sides multiply tank top by 2.5 and t-shirt and shirt by 0.4; a sleeve sticking out, tank top by 0.4.
The singlet is now a tank top (0.70); every other field-test photo keeps its type. A t-shirt or shirt chosen for a
sleeveless photo keeps its own sleeves (plain, default length; mapped from the torso only), instead of strap-sleeves.
