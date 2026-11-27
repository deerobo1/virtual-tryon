# Phase 2 report notes: interactive rendering and measurement intelligence

Raw material for the final report, written as the phase finished (21 Oct 2026). Numbers come from
`scripts/train_predictor.py`, the test suite, and in-browser measurements on the development laptop
(Intel UHD Graphics, Chrome via ANGLE / Direct3D 11).

## AI: predicting the measurements people don't know

**Problem.** Few people know their hip girth or inseam, but almost everyone knows their height and weight.

**Data.** ANSUR II (US Army anthropometric survey, 2012; public domain), 4,082 men and 1,986 women.
The official download links return an HTML page, so the data comes from a GitHub mirror pinned to a commit
and checked by SHA-256. A second, independent mirror agreed cell for cell on every measurement column.

**Model.** One multivariate Gaussian per sex over
x = log(height, weight, bust, navel waist, hips, shoulder width, inseam).
With logs, multiplicative relations (girth ∝ √(weight / height)) become linear, and the spread scales with body size.
Given any set K of known values, the rest U follow the conditional Gaussian

  μ<sub>U|K</sub> = μ<sub>U</sub> + Σ<sub>UK</sub> Σ<sub>KK</sub><sup>−1</sup> (x<sub>K</sub> − μ<sub>K</sub>),
  Σ<sub>U|K</sub> = Σ<sub>UU</sub> − Σ<sub>UK</sub> Σ<sub>KK</sub><sup>−1</sup> Σ<sub>KU</sub>,

so every value the user does know is kept exactly and also sharpens the other predictions.
The prediction is exp(μ) (the median), and the conditional σ gives a ±1σ band.

**Evaluation** (5-fold cross-validation, mean absolute error on held-out people, cm). Figure: `docs/img/phase2_predictor.png`.

| | bust | waist (navel) | hips | shoulder width | inseam |
|---|---|---|---|---|---|
| Women, population average | 6.59 | 7.95 | 6.02 | 1.45 | 3.55 |
| Women, height only | 6.40 | 7.75 | 5.60 | 1.18 | 1.89 |
| **Women, height + weight** | **3.38** | **3.80** | **2.28** | **1.15** | **1.88** |
| Men, population average | 7.03 | 9.07 | 6.08 | 1.50 | 3.71 |
| Men, height only | 6.82 | 8.90 | 5.74 | 1.27 | 1.88 |
| **Men, height + weight** | **2.50** | **3.48** | **2.02** | **1.14** | **1.84** |

- Weight is what makes the girths predictable: height alone barely beats the average.
- The ±1σ band contains the true value for 68.1% of women and 69.2% of men (68.3% expected), so the uncertainty shown in the UI is calibrated.
- Ablation: the same Gaussian on raw cm is slightly worse (e.g. men's bust 2.55 vs 2.50), so the log transform helps a little.
- Knowing the bust as well lowers the waist error further, e.g. women's waist 3.80 → 3.51.

**Matching definitions.** ANSUR measures the waist at the navel; the avatar's "waist" is the natural (narrowest) waist.
On our mesh the ratio between the two varies from 1.05 (apple) to 1.14 (hourglass) for women, so a constant
conversion factor would be wrong. Instead the model gained a navel landmark, detected automatically as the deepest
dent of the front midline profile, and a `navel_waist` measurement. Predicted waists are fitted at the navel, exactly
as ANSUR measured them.

**End to end.** Height + weight → prediction → fit gives avatars within 0.3 cm of every predicted value in about
5 mesh evaluations (< 0.1 s). Bodies outside the model's range (e.g. 158 cm / 95 kg, BMI 38) are flagged by the fit's
`at_limit` report rather than extrapolated.

**Body shape.** Women's shapes follow FFIT (Simmons, Istook & Devarajan, 2004), with its thresholds converted from
inches. Without a high-hip girth, FFIT's spoon folds into pear and its bottom hourglass into hourglass; an apple class
was added (waist within 2″ of bust and hips). For men we use menswear "drop" rules (chest − waist ≥ 8″ inverted
triangle, ≥ 4″ trapezoid). The matching MakeHuman preset is applied at 50% and held fixed while the fit re-solves,
so the preset moves volume around while the measured girths stay on target. Example: for a pear preset the solver
lowers the local hips parameter to −0.46 to compensate.

**Limitations.** ANSUR II covers US soldiers aged 17–58, who are fitter than the general population.
The male body-shape thresholds are tailoring heuristics, not a validated scheme like FFIT.

## CG: blend shapes on the GPU

**What happens per frame.** The viewer loads the model once: the base mesh plus all 72 MakeHuman targets as glTF morph
targets. A slider only changes the 72 weights w<sub>k</sub>; the vertex shader computes V = V̄ + Σ w<sub>k</sub> Δ<sub>k</sub>.
There is no server round-trip and no mesh upload. The Python backend is only called for the exact fit and,
on slider release, to measure the new body (tapes and table).

- **Weights from sliders without duplicated code.** `influences()` is piecewise linear per sex
  (w = base + Σ up<sub>p</sub>·max(p, 0) + down<sub>p</sub>·max(−p, 0), mixed linearly between sexes).
  The backend exports that basis as data and the browser evaluates it. A test checks it reproduces `influences()`.
- **Sparse accessors.** Most targets move only part of the body: 62 of 72 position targets are stored sparse.
  The file is 8.5 MB (4.2 MB gzipped) instead of about 25 MB dense. Test: the GPU formula rebuilds the CPU body to < 10 µm.
- **Floor and height.** The lowest and highest vertex always lie within 5 cm of the base mesh's soles and crown,
  about 2,300 vertices. Their y is evaluated on the CPU every frame, which keeps the feet on the ground and drives a live height readout.

**Normals don't blend linearly.** glTF morph normals are offsets n(V̄ + Δ<sub>k</sub>) − n(V̄) that the shader adds up and
renormalises. Normals are a nonlinear function of the positions, so the result is approximate:
mean error 2.4–3.0°, up to ~50° in folds such as under the bust.
**Fix:** once the body stops changing (120 ms), compute exact area-weighted normals on the CPU and set the base normal
attribute to N<sub>exact</sub>(w) − Σ w<sub>k</sub> ΔN<sub>k</sub>. The shader's sum is then exact at the current weights,
and a first-order expansion around them.

| Normals during a drag | mean error | max error |
|---|---|---|
| plain glTF linear blend | 2.4–3.0° | 46–50° |
| after re-anchoring, then a +0.3 slider move | 0.08–0.16° | 5–7° |

**Speed** (Intel UHD Graphics, 1080 × 960 canvas, shadows on). Per slider frame: 0.8 ms to compute the weights and
floor + 2.1 ms to render (95th percentile 2.7 + 7.1 ms), against a budget of 16.7 ms for 60 fps.
A static frame renders in 0.7 ms; morphing adds about 0.1 ms on the GPU and shadows about 0.4 ms.
The exact-normal pass takes about 15 ms, once per settle. Caveat: measured in headless Chrome with `gl.finish()`;
confirm with a real display on the demo laptop.

## CG: illumination models

One `ShaderMaterial` (`frontend/src/shading.js`) implements every model with the scene's own three.js lights:
hemisphere ambient + two directional lights, with the key light's PCF shadow map. Units match three.js's physically
based materials, so all models are directly comparable:

  L<sub>o</sub> = k<sub>d</sub>/π · E<sub>amb</sub>(N) + Σ<sub>i</sub> E<sub>i</sub> max(0, N·L<sub>i</sub>) (k<sub>d</sub>/π + f<sub>s</sub>)

| Model | f<sub>s</sub> |
|---|---|
| Lambert | 0 |
| Phong | k<sub>s</sub> (n+2)/(2π) · max(0, R·V)<sup>n</sup> |
| Blinn-Phong | k<sub>s</sub> (n+8)/(8π) · max(0, N·H)<sup>n</sup> |
| Cook-Torrance | D·F·G / (4 (N·L)(N·V)): GGX D, Schlick F (F<sub>0</sub> = 0.028 for skin), Smith/Schlick-GGX G |

Each model runs per fragment (Phong shading) or per vertex (Gouraud shading; only the shadow lookup stays per pixel).
Figure: `docs/img/phase2_shading.png`. What it shows:
- Blinn-Phong's highlight is wider than Phong's at the same n (n<sub>Blinn</sub> ≈ 4 n<sub>Phong</sub> matches).
- Gouraud smears highlights along triangle edges.
- Our Cook-Torrance is visually indistinguishable from three.js's `MeshStandardMaterial`, which validates the implementation.
