// Phase 2 viewer. The avatar is one morphable model loaded once (GPU blend shapes,
// see morph.js); the Python API predicts missing measurements (ANSUR II), solves
// the exact fit and measures bodies, while sliders morph the body locally at frame rate.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { FABRICS, GarmentLayer } from './garment.js';
import { MorphableBody } from './morph.js';
import { OutlineEditor } from './outline.js';
import { MODELS, SkinShading } from './shading.js';
import './style.css';

const MEASUREMENTS = ['height', 'bust', 'waist', 'navel_waist', 'hips', 'shoulder_width', 'inseam'];
const FIELDS = ['height', 'weight', 'bust', 'waist', 'hips', 'shoulder_width', 'inseam'];
const LABELS = {
  height: 'Height', bust: 'Bust / chest', waist: 'Waist', navel_waist: 'Waist at navel', hips: 'Hips',
  shoulder_width: 'Shoulder width', inseam: 'Inseam',
};
const TAPE_COLORS = { bust: 0xd6336c, waist: 0x1c7ed6, navel_waist: 0x7048e8, hips: 0x2f9e44 };
const SKIN = 0xcc9e85;                     // sRGB (0.80, 0.62, 0.52), same as Phase 1
const SEX = { female: 0, male: 1 };
const EXAMPLE = { female: { height: 165, weight: 62 }, male: { height: 178, weight: 80 } };
const TOLERANCE_CM = 0.5;

const SLIDER_GROUPS = {
  Body: ['height', 'weight', 'muscle'],
  Torso: ['bust', 'cup', 'underbust', 'waist', 'belly', 'hips', 'shoulders', 'torso_length', 'waist_to_hip', 'neck'],
  Limbs: ['arm_length', 'upper_arm', 'leg_length', 'thigh', 'calf'],
  'Body-shape presets': ['apple', 'pear', 'hourglass', 'rectangle', 'inverted_triangle', 'trapezoid'],
};
const PARAM_LABELS = {
  height: 'Height', weight: 'Weight', muscle: 'Muscle', bust: 'Bust', cup: 'Cup size', underbust: 'Underbust',
  waist: 'Waist', belly: 'Belly', hips: 'Hips', shoulders: 'Shoulders', torso_length: 'Torso length',
  waist_to_hip: 'Waist to hip', neck: 'Neck', arm_length: 'Arm length', upper_arm: 'Upper arm',
  leg_length: 'Leg length', thigh: 'Thigh', calf: 'Calf', apple: 'Apple', pear: 'Pear', hourglass: 'Hourglass',
  rectangle: 'Rectangle', inverted_triangle: 'Inverted triangle', trapezoid: 'Trapezoid',
};
const CAMERA_VIEWS = {
  front: [0, 1.0, 4.6], side: [4.6, 1.0, 0], back: [0, 1.0, -4.6], 'three-quarter': [0.9, 1.25, 4.4],
};

// ------------------------------------------------------------------ scene
// Render on demand: a frame is drawn only when something changed (camera, body, garment, a
// control). On a laptop the integrated GPU shares its power budget with the CPU, and redrawing
// a still scene made the backend's garment processing 5x slower.
let renderRequested = true;
const requestRender = () => { renderRequested = true; };

const viewport = document.getElementById('viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
viewport.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const darkMode = window.matchMedia('(prefers-color-scheme: dark)');
const setBackground = () => { scene.background = new THREE.Color(darkMode.matches ? 0x15181e : 0xeef0f4); };
setBackground();
darkMode.addEventListener('change', () => { setBackground(); requestRender(); });

// Perspective camera orbiting the avatar's centre of mass (~ hip height).
const camera = new THREE.PerspectiveCamera(32, 1, 0.05, 50);
camera.position.set(...CAMERA_VIEWS['three-quarter']);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.9, 0);
controls.enableDamping = true;
controls.minDistance = 0.8;
controls.maxDistance = 9;
controls.maxPolarAngle = Math.PI * 0.94;   // do not orbit below the floor
controls.autoRotateSpeed = 3;

// Three-light setup: hemisphere fill (sky / ground bounce), shadow-casting key, cool rim.
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a7a6c, 1.4));
const key = new THREE.DirectionalLight(0xffffff, 2.4);
key.position.set(2.0, 4.0, 3.0);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, { left: -1.5, right: 1.5, top: 2.4, bottom: -0.4, near: 0.5, far: 12 });
key.shadow.normalBias = 0.02;
scene.add(key);
const rim = new THREE.DirectionalLight(0xc4d4ff, 1.2);
rim.position.set(-3.0, 3.0, -3.5);
scene.add(rim);

// Ground: a shadow catcher plus a reference grid with 20 cm cells.
const ground = new THREE.Mesh(new THREE.CircleGeometry(3, 64), new THREE.ShadowMaterial({ opacity: 0.2 }));
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);
const grid = new THREE.GridHelper(6, 30, 0x9aa1ad, 0xc9cdd4);
grid.material.transparent = true;
grid.material.opacity = 0.35;
scene.add(grid);

const shading = new SkinShading(SKIN);
let avatar = null;            // MorphableBody
let garment = null;           // GarmentLayer the garment controls edit (one of the slots)
let tapes = new THREE.Group();
scene.add(tapes);
const tapeMaterials = [];

function resize() {
  const { clientWidth: w, clientHeight: h } = viewport;
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = `${w}px`;
  renderer.domElement.style.height = `${h}px`;
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
  tapeMaterials.forEach((m) => m.resolution.set(w, h));
  requestRender();
}
new ResizeObserver(resize).observe(viewport);
resize();

// ------------------------------------------------------------------ render loop
const hud = document.getElementById('hud');
let cameraTween = null;
let frameMs = 16.7;
let lastFrame = performance.now();
let hudAt = 0;

renderer.setAnimationLoop((now) => {
  let changed = renderRequested;
  if (avatar) {
    const tweening = avatar.tween !== null;
    changed = avatar.update(now) || avatar.consumeChange() || changed;
    if (tweening && avatar.tween === null) onTweenDone();
  }
  if (cameraTween) {
    stepCameraTween(now);
    changed = true;
  }
  changed = controls.update() || changed;   // true while the camera moves (damping, turntable)
  if (!changed) return;
  renderRequested = false;
  if (now - lastFrame < 100) frameMs += 0.1 * ((now - lastFrame) - frameMs);   // only consecutive frames
  lastFrame = now;
  renderer.render(scene, camera);
  if (avatar && now > hudAt) {
    hudAt = now + 250;
    const active = avatar.weights.reduce((n, w) => n + (w !== 0), 0);
    hud.textContent = `${(avatar.heightM * 100).toFixed(1)} cm · ${active} active morph targets · ${Math.round(1000 / frameMs)} fps`;
  }
});

function setCameraView(name) {
  const to = new THREE.Vector3(...CAMERA_VIEWS[name]);
  cameraTween = { from: camera.position.clone(), to, fromTarget: controls.target.clone(), start: performance.now() };
}

function stepCameraTween(now) {
  const t = Math.min((now - cameraTween.start) / 600, 1);
  const e = t * t * (3 - 2 * t);
  camera.position.lerpVectors(cameraTween.from, cameraTween.to, e);
  controls.target.lerpVectors(cameraTween.fromTarget, new THREE.Vector3(0, 0.9, 0), e);
  if (t === 1) cameraTween = null;
}

// ------------------------------------------------------------------ tapes
// Tape-measure loops come from the backend (convex hull of each girth's cross-section),
// in metres above the floor. Pushed 0.5% outwards from their centre so they sit on the skin.
function buildTapes(loops, names) {
  scene.remove(tapes);
  tapes.traverse((o) => { if (o.isLine2) o.geometry.dispose(); });
  tapeMaterials.splice(0).forEach((m) => m.dispose());
  tapes = new THREE.Group();
  for (const [name, points] of Object.entries(loops)) {
    if (!names.includes(name)) continue;
    const pts = points.map(([x, y, z]) => new THREE.Vector3(x, y, z));
    const centre = pts.reduce((c, p) => c.add(p), new THREE.Vector3()).divideScalar(pts.length);
    pts.forEach((p) => p.sub(centre).multiplyScalar(1.005).add(centre));
    pts.push(pts[0]);
    const geometry = new LineGeometry().setPositions(pts.flatMap((p) => [p.x, p.y, p.z]));
    const material = new LineMaterial({ color: TAPE_COLORS[name], linewidth: 2.5 });
    material.resolution.set(viewport.clientWidth, viewport.clientHeight);
    tapeMaterials.push(material);
    tapes.add(new Line2(geometry, material));
  }
  tapes.visible = tapesToggle.checked;
  scene.add(tapes);
  requestRender();
}

function tapeNames(targets = {}) {
  return ['bust', 'waist', 'hips', ...('navel_waist' in targets ? ['navel_waist'] : [])];
}

// ------------------------------------------------------------------ API
async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = JSON.stringify((await res.json()).detail); } catch { /* keep statusText */ }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res;
}

const post = (path, body) => api(path, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
});

// ------------------------------------------------------------------ UI elements
const form = document.getElementById('body-form');
const statusEl = document.getElementById('status');
const report = document.getElementById('report');
const shapeCard = document.getElementById('shape-card');
const predictNote = document.getElementById('predict-note');
const defaultNote = predictNote.innerHTML;
const generateBtn = document.getElementById('generate');
const hwOnlyBtn = document.getElementById('hw-only');
const applyShape = document.getElementById('apply-shape');
const tapesToggle = document.getElementById('show-tapes');
const wireframeToggle = document.getElementById('show-wireframe');
const turntableToggle = document.getElementById('turntable');
const glbBtn = document.getElementById('download-glb');
const objBtn = document.getElementById('download-obj');
const slidersEl = document.getElementById('sliders');

const state = {
  sex: 'female',
  fit: null,          // last /api/fit response (targets, predictions)
  defaults: null,     // measurements of the average body of the current sex
};

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle('error', isError);
}

function readForm() {
  const data = new FormData(form);
  const body = { sex: data.get('sex'), body_shape: applyShape.checked };
  for (const name of FIELDS) {
    const value = data.get(name);
    if (value !== '' && value !== null) body[name] = Number(value);
  }
  return body;
}

const fmt = (v, digits = 1) => v.toFixed(digits);

// ------------------------------------------------------------------ AI prediction
let predictTimer = 0;
let predictSeq = 0;

function schedulePredict() {
  clearTimeout(predictTimer);
  predictTimer = setTimeout(predict, 250);
}

function showPredictions(predicted) {
  for (const span of form.querySelectorAll('.pred[data-for]')) {
    const name = span.dataset.for;
    const p = predicted?.[name];
    const avg = state.defaults?.[name === 'navel_waist' ? 'waist' : name];
    const filled = span.previousElementSibling.value !== '';
    if (filled) {
      span.textContent = '';
      span.className = 'pred';
      span.title = '';
    } else if (p) {
      span.textContent = `${name === 'navel_waist' ? 'navel ' : ''}≈${fmt(p.value)} ±${fmt(p.sd)}`;
      span.className = 'pred ai';
      span.title = name === 'navel_waist'
        ? 'Predicted waist girth at the navel (how ANSUR II measures it); the avatar is fitted at that level.'
        : 'Predicted from your other values; ± is one standard deviation of the conditional Gaussian.';
    } else {
      span.textContent = avg !== undefined && !predicted ? `avg ${fmt(avg)}` : '';
      span.className = 'pred';
      span.title = predicted ? '' : 'Left empty: the average body keeps this value.';
    }
  }
}

async function predict() {
  const body = readForm();
  const seq = ++predictSeq;
  if (!(body.height >= 135 && body.weight >= 35)) {
    showPredictions(null);
    predictNote.innerHTML = defaultNote;
    return;
  }
  try {
    const res = await (await post('/api/predict', body)).json();
    if (seq !== predictSeq) return;   // a newer request is under way
    showPredictions(res.predicted);
    const { mae_cm: mae, folds, subjects, within_1sd: inside } = res.evaluation;
    const ours = mae['height + weight'], avg = mae['population average'];
    predictNote.innerHTML = `Empty fields are predicted from height + weight (conditional Gaussian on ANSUR II, `
      + `${subjects.toLocaleString()} ${body.sex === 'female' ? 'women' : 'men'}). Held-out error, ${folds}-fold CV: `
      + `bust ${fmt(ours.bust)}, waist ${fmt(ours.navel_waist)}, hips ${fmt(ours.hips)} cm `
      + `(average body: ${fmt(avg.bust)} / ${fmt(avg.navel_waist)} / ${fmt(avg.hips)} cm); `
      + `${Math.round(inside * 100)}% of people fall inside the ± band.`;
  } catch (err) {
    if (seq === predictSeq) predictNote.textContent = `Prediction failed (${err.message}).`;
  }
}

// ------------------------------------------------------------------ report
function showReport(achieved, targets = {}, predicted = {}) {
  const rows = MEASUREMENTS.filter((n) => n in achieved && (n !== 'navel_waist' || n in targets)).map((name) => {
    const color = TAPE_COLORS[name] ? `#${TAPE_COLORS[name].toString(16).padStart(6, '0')}` : 'transparent';
    const label = `<span class="swatch" style="background:${color}"></span>${LABELS[name]}`;
    const got = fmt(achieved[name]);
    const target = targets[name];
    if (target === undefined) return `<tr><td>${label}</td><td>&ndash;</td><td>${got}</td><td></td></tr>`;
    const err = achieved[name] - target;
    const cls = Math.abs(err) <= TOLERANCE_CM ? 'ok' : 'off';
    const ai = name in predicted ? ' <span class="badge" title="predicted by the ANSUR II model">AI</span>' : '';
    return `<tr><td>${label}${ai}</td><td>${fmt(target)}</td><td>${got}</td>`
      + `<td class="${cls}">${err >= 0 ? '+' : ''}${fmt(err, 2)}</td></tr>`;
  });
  report.tBodies[0].innerHTML = rows.join('');
  report.hidden = false;
  report.classList.remove('stale');
}

function showShape(shape, note = '') {
  let applied = '';
  if (shape.applied) applied = `Preset <b>${shape.label.toLowerCase()}</b> applied at ${Math.round(shape.amount * 100)}%, then refitted.`;
  else if (note) applied = note;
  shapeCard.innerHTML = `<div><span class="shape-name">${shape.label}</span><span class="muted"> body shape</span></div>`
    + `<div class="muted small">${shape.rule}</div>${applied ? `<div class="small">${applied}</div>` : ''}`;
  shapeCard.hidden = false;
}

// ------------------------------------------------------------------ sliders
const sliderInputs = {};

function buildSliders() {
  const available = new Set(avatar.params.filter((p) => p.sexes.includes(state.sex)).map((p) => p.name));
  const ranges = Object.fromEntries(avatar.params.map((p) => [p.name, p]));
  slidersEl.innerHTML = '';
  for (const name of Object.keys(sliderInputs)) delete sliderInputs[name];
  for (const [group, names] of Object.entries(SLIDER_GROUPS)) {
    const box = document.createElement('div');
    box.className = 'slider-group';
    box.innerHTML = `<h3>${group}</h3>`;
    for (const name of names.filter((n) => available.has(n))) {
      const { min, max } = ranges[name];
      const label = document.createElement('label');
      label.className = 'range';
      label.innerHTML = `${PARAM_LABELS[name]} <input type="range" min="${min}" max="${max}" step="0.01" value="0" /><output></output>`;
      const input = label.querySelector('input');
      input.addEventListener('input', () => onSlider(name, Number(input.value)));
      input.addEventListener('change', scheduleMeasure);
      sliderInputs[name] = input;
      box.appendChild(label);
    }
    slidersEl.appendChild(box);
  }
  syncSliders();
}

function syncSliders() {
  for (const [name, input] of Object.entries(sliderInputs)) {
    const v = avatar.values[name] ?? 0;
    input.value = v;
    input.nextElementSibling.textContent = (v >= 0 ? '+' : '') + v.toFixed(2);
  }
}

function onSlider(name, value) {
  avatar.tween = null;
  pendingFit = null;
  const values = { ...avatar.values, [name]: value };
  avatar.apply(SEX[state.sex], values);
  sliderInputs[name].nextElementSibling.textContent = (value >= 0 ? '+' : '') + value.toFixed(2);
  tapes.visible = false;               // stale until the body is measured again
  report.classList.add('stale');
}

let measureTimer = 0;
function scheduleMeasure() {
  clearTimeout(measureTimer);
  measureTimer = setTimeout(measureCurrent, 150);
}

function currentShape() {
  const params = Object.fromEntries(Object.entries(avatar.values).filter(([, v]) => v !== 0));
  return { sex: SEX[state.sex], params };
}

async function measureCurrent() {
  try {
    const res = await (await post('/api/measure', currentShape())).json();
    showReport(res.achieved, state.fit?.targets, state.fit?.predicted);
    buildTapes(res.tapes, tapeNames(state.fit?.targets));
    showShape(res.body_shape, 'Classified from the current body.');
    setStatus('Measured the slider body (targets are from the last fit).');
  } catch (err) {
    setStatus(`Could not measure the body (${err.message}).`, true);
  }
}

// ------------------------------------------------------------------ fit
let pendingFit = null;

async function fit() {
  const body = readForm();
  generateBtn.disabled = true;
  setStatus('Fitting body shape…');
  try {
    const res = await (await post('/api/fit', body)).json();
    state.fit = res;
    const { sex, ...values } = res.params;
    pendingFit = res;
    avatar.tweenTo(sex, values);
    const note = res.within_tolerance ? '' : ` · outside model range (${res.at_limit.join(', ')})`;
    setStatus(`Fitted in ${res.seconds.toFixed(2)} s · ${res.evaluations} mesh evaluations${note}`, !res.within_tolerance);
    glbBtn.disabled = objBtn.disabled = false;
  } catch (err) {
    setStatus(`Could not fit the avatar (${err.message}). Is the backend running on port 8000?`, true);
  } finally {
    generateBtn.disabled = false;
  }
}

// Called by the render loop when a fit animation has finished.
function onTweenDone() {
  syncSliders();
  if (!pendingFit) return;
  const res = pendingFit;
  pendingFit = null;
  showReport(res.achieved, res.targets, res.predicted);
  buildTapes(res.tapes, tapeNames(res.targets));
  showShape(res.body_shape, res.body_shape.applied ? '' : 'Not applied: needs bust, waist and hips (enter them or your weight).');
}

// ------------------------------------------------------------------ shading controls
const modelSelect = document.getElementById('shading-model');
const formulaEl = document.getElementById('formula');
modelSelect.innerHTML = MODELS.map((m) => `<option value="${m.id}">${m.label}</option>`).join('');
modelSelect.value = shading.model;

function updateShadingUI() {
  const model = MODELS.find((m) => m.id === modelSelect.value);
  shading.set('model', model.id);
  if (avatar) avatar.body.material = shading.material;
  for (const label of document.querySelectorAll('label.range[data-param]')) {
    label.hidden = !model.params.includes(label.dataset.param);
  }
  document.getElementById('per-vertex').closest('label').hidden = model.id === 'standard';
  formulaEl.innerHTML = model.formula.map((line) => `<div class="eq">${line}</div>`).join('') + `<p>${model.note}</p>`;
}

modelSelect.addEventListener('change', updateShadingUI);
document.getElementById('per-vertex').addEventListener('change', (e) => shading.set('perVertex', e.target.checked));
for (const id of ['ks', 'shininess', 'roughness']) {
  const input = document.getElementById(id);
  const out = input.nextElementSibling;
  const sync = () => { shading.set(id, Number(input.value)); out.textContent = input.value; };
  input.addEventListener('input', sync);
  sync();
}
updateShadingUI();

// ------------------------------------------------------------------ other controls
function download(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement('a'), { href: url, download: filename });
  a.click();
  URL.revokeObjectURL(url);
}

async function loadDefaults(sex) {
  state.defaults = await (await api(`/api/defaults?sex=${sex}`)).json();
  for (const name of FIELDS) form.elements[name].value = EXAMPLE[sex][name] ?? '';
  showPredictions(null);
}

form.addEventListener('submit', (e) => { e.preventDefault(); fit(); });
form.addEventListener('input', (e) => { if (e.target.type === 'number') schedulePredict(); });
form.querySelectorAll('input[name="sex"]').forEach((radio) => radio.addEventListener('change', async () => {
  state.sex = radio.value;
  state.fit = null;
  await loadDefaults(radio.value);
  avatar.apply(SEX[state.sex], {});
  loadUnderwear(state.sex).catch((err) => setGarmentStatus(`Underwear unavailable (${err.message}).`, true));
  buildSliders();
  await predict();
  fit();
}));
hwOnlyBtn.addEventListener('click', () => {
  for (const name of ['bust', 'waist', 'hips', 'shoulder_width', 'inseam']) form.elements[name].value = '';
  if (!form.elements.weight.value) {
    form.elements.weight.focus();
    setStatus('Enter your weight to predict the other measurements.', true);
    return;
  }
  predict().then(fit);
});
document.getElementById('reset-sliders').addEventListener('click', () => {
  avatar.tweenTo(SEX[state.sex], {}, 400);
  pendingFit = null;
  setTimeout(measureCurrent, 450);
});
tapesToggle.addEventListener('change', () => { tapes.visible = tapesToggle.checked; });
wireframeToggle.addEventListener('change', () => {
  shading.wireframe = wireframeToggle.checked;
  avatar?.meshes.forEach((m) => { if (m !== avatar.body) m.material.wireframe = wireframeToggle.checked; });
});
turntableToggle.addEventListener('change', () => { controls.autoRotate = turntableToggle.checked; });
document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => setCameraView(b.dataset.view)));
glbBtn.addEventListener('click', async () => download(await (await post('/api/export.glb', currentShape())).blob(), 'avatar.glb'));
objBtn.addEventListener('click', async () => download(await (await post('/api/export.obj', currentShape())).blob(), 'avatar.obj'));

// ------------------------------------------------------------------ garments (Phase 3)
// Two slots: a top and a bottom, worn together (the top over the bottom: the server pushes it
// clear of the bottom like skin). A full outfit (a dress) is worn in the top slot alone.
// The panel's controls edit the active slot's garment.
const garmentStatus = document.getElementById('garment-status');
const garmentInfo = document.getElementById('garment-info');
const kindSelect = document.getElementById('garment-kind');
const necklineSelect = document.getElementById('garment-neckline');
const fitSelect = document.getElementById('garment-fit');
const fabricSelect = document.getElementById('garment-fabric');
const sizeSelect = document.getElementById('garment-size');
const sizeFit = document.getElementById('size-fit');
const wearingEl = document.getElementById('wearing');
const KIND_LABELS = {
  tshirt: 'T-shirt / top', tanktop: 'Tank top', shirt: 'Shirt / blouse', kurta: 'Kurta', dress: 'Dress',
  skirt: 'Skirt', shorts: 'Shorts', pants: 'Trousers',
  palazzo: 'Palazzo', peplum: 'Peplum top', straight_pants: 'Straight trousers',
};
const SLOT_OF = {
  tshirt: 'top', tanktop: 'top', shirt: 'top', kurta: 'top', dress: 'full', skirt: 'bottom',
  shorts: 'bottom', pants: 'bottom', palazzo: 'bottom',
  peplum: 'top', straight_pants: 'bottom',
};
const MEASURE_LABELS = { bust: 'Bust / chest', waist: 'Waist', hips: 'Hips' };
const slots = {};                     // 'top' | 'bottom' -> GarmentLayer
let activeSlot = 'top';
fabricSelect.innerHTML = Object.entries(FABRICS).map(([id, f]) => `<option value="${id}">${f.label}</option>`).join('');

function setGarmentStatus(text, isError = false) {
  garmentStatus.textContent = text;
  garmentStatus.classList.toggle('error', isError);
}

function scoreRows(title, scores, labels) {
  const rows = Object.entries(scores).sort((a, b) => b[1] - a[1]).slice(0, 6).map(([name, p]) => (
    `<div class="row"><span>${labels[name] ?? name}</span><span class="track"><span class="bar" style="display:block;width:${(p * 100).toFixed(1)}%"></span></span>`
    + `<span class="value">${Math.round(p * 100)}%</span></div>`));
  return `<div class="title">${title}</div>${rows.join('')}`;
}

function showGarment(info) {
  document.getElementById('garment-photo').src = info.files['photo.jpg'];
  document.getElementById('garment-uv').src = info.files['uv.jpg'];
  const scores = document.getElementById('garment-scores');
  scores.innerHTML = info.scores
    ? scoreRows('CLIP zero-shot: garment type', info.scores.kind, KIND_LABELS)
      + scoreRows('CLIP zero-shot: fabric', info.scores.fabric, Object.fromEntries(Object.entries(FABRICS).map(([k, f]) => [k, f.label])))
    : '<div class="title">CLIP model not downloaded: choose the type yourself.</div>';
  kindSelect.value = info.kind;
  necklineSelect.value = info.cut.neckline;
  fitSelect.value = info.cut.fit ?? 'regular';
  for (const label of garmentInfo.querySelectorAll('[data-kinds]')) {
    label.hidden = !label.dataset.kinds.split(' ').includes(info.kind);
  }
  for (const label of garmentInfo.querySelectorAll('label[data-cut]')) {
    const input = label.querySelector('input');
    input.value = info.cut[label.dataset.cut];
    input.nextElementSibling.textContent = Number(input.value).toFixed(2);
  }
  fabricSelect.value = garment.fabric ?? info.fabric;
  for (const [id, uniform] of [['garment-hue', 'hueShift'], ['garment-relief', 'relief']]) {
    const input = document.getElementById(id);
    input.value = garment.material.uniforms[uniform].value;
    input.nextElementSibling.textContent = Number(input.value).toFixed(2);
  }
  showSize(garment.sizeReport);
  showNotice(info);
  garmentInfo.hidden = false;
  const t = info.seconds;
  const total = Object.values(t).reduce((a, b) => a + b, 0);
  const how = { clip: 'CLIP', user: 'you', default: 'default' }[info.kind_source];
  setGarmentStatus(`${KIND_LABELS[info.kind]} (chosen by ${how}) · ${info.vertices.toLocaleString()} cloth vertices · `
    + `${total.toFixed(1)} s (segment ${t.segment?.toFixed(1) ?? '–'}, cut ${t.cut.toFixed(1)}, texture ${t.texture.toFixed(1)})`);
}

// What the analysis did on its own (or could not decide): a turned photo, sleeve style, an edited outline.
function showNotice(info) {
  const notice = document.getElementById('garment-notice');
  const notes = [];
  let warn = false;
  if (info.orientation === 'turned') notes.push(`The photo was sideways: turned ${info.turned}\u00b0 upright.`);
  if (info.orientation === 'uncertain') {
    notes.push('Not sure this photo is upright. If the garment lies sideways, use Adjust outline \u2192 Rotate.');
    warn = true;
  }
  if (info.sleeve_style === 'puff' || info.sleeve_style === 'bell') notes.push(`${info.sleeve_style === 'puff' ? 'Puff' : 'Bell'} sleeves detected.`);
  if (info.outline === 'edited') notes.push('Outline edited by hand.');
  notice.textContent = notes.join(' ');
  notice.classList.toggle('warn', warn);
  notice.hidden = notes.length === 0;
  document.getElementById('edit-outline').hidden = !info.files['source.jpg'];
}

// The size worn, the recommended one, and per measurement: body vs. size chart.
function showSize(report) {
  const label = sizeSelect.closest('label');
  if (!report || !report.recommended) {
    label.hidden = true;
    sizeFit.innerHTML = report ? '<div class="row"><span>Size</span><span>Free size (draped)</span><span></span></div>' : '';
    return;
  }
  label.hidden = false;
  sizeSelect.options[0].textContent = `Auto (${report.recommended})`;
  sizeSelect.value = garment.size;
  const rows = Object.entries(report.fit).map(([m, f]) => {
    const cls = f.verdict === 'too small' ? 'bad' : f.verdict === 'loose' ? 'loose' : 'ok';
    return `<div class="row"><span>${MEASURE_LABELS[m]}</span><span>body ${f.body} cm · size ${report.size} up to ${f.size} cm</span>`
      + `<span class="${cls}">${f.verdict}</span></div>`;
  });
  sizeFit.innerHTML = rows.join('') + (report.size === report.recommended ? ''
    : `<div class="row"><span></span><span>Recommended for this body: <b>${report.recommended}</b></span><span></span></div>`);
}

function renderWearing() {
  const worn = Object.entries(slots).filter(([, layer]) => layer.info);
  wearingEl.hidden = worn.length === 0;
  wearingEl.innerHTML = worn.map(([slot, layer]) => {
    const name = SLOT_OF[layer.info.kind] === 'full' ? 'Outfit' : slot === 'top' ? 'Top' : 'Bottom';
    const size = layer.sizeReport?.recommended ? ` · ${layer.sizeReport.size}` : '';
    return `<span class="chip${slot === activeSlot ? ' active' : ''}" data-slot="${slot}" role="button" tabindex="0">`
      + `<span class="slot">${name}</span> ${KIND_LABELS[layer.info.kind]}${size}`
      + `<button type="button" class="off" data-off="${slot}" title="Take it off">×</button></span>`;
  }).join('');
}

function selectSlot(slot) {
  activeSlot = slot;
  garment = slots[slot];
  if (garment.info) showGarment(garment.info);
  else garmentInfo.hidden = true;
  renderWearing();
}

function takeOff(slot) {
  slots[slot].remove();
  if (slot === 'bottom' && slots.top.info) slots.top.drape().catch(() => {});   // nothing under it now
  if (slot === 'top' && slots.bottom.info) slots.bottom.drape().catch(() => {});   // nothing over it now
  const other = slot === 'top' ? 'bottom' : 'top';
  selectSlot(slots[other].info ? other : slot);
  updateUnderwearVisibility();
  if (!slots.top.info && !slots.bottom.info) setGarmentStatus('');
}

// Put a garment (an /api/garment response) on: into its slot, moving it if its type changed slot.
async function wear(info, from = null) {
  const kind = SLOT_OF[info.kind];
  const target = kind === 'bottom' ? 'bottom' : 'top';
  if (from && from !== target) slots[from].remove();
  if (kind === 'full' && slots.bottom.info) slots.bottom.remove();
  if (kind === 'bottom' && slots.top.info && SLOT_OF[slots.top.info.kind] === 'full') slots.top.remove();
  await slots[target].load(info);
  if (target === 'bottom' && slots.top.info) await slots.top.drape();   // the top now covers it
  if (target === 'top' && slots.bottom.info) await slots.bottom.drape();   // ... and the bottom lies flat under it
  selectSlot(target);
  updateUnderwearVisibility();
}

async function useGarment(request, message, from = null) {
  setGarmentStatus(message);
  garmentInfo.classList.add('busy');
  try {
    const info = await (await request()).json();
    await wear(info, from);
    return info;
  } catch (err) {
    setGarmentStatus(`Could not use this garment (${err.message}).`, true);
    return null;
  } finally {
    garmentInfo.classList.remove('busy');
  }
}

async function uploadGarment(blob, name) {
  const body = new FormData();
  body.append('file', blob, name);
  const info = await useGarment(() => api('/api/garment', { method: 'POST', body }),
    'Segmenting (U²-Net), classifying (CLIP), cutting and texturing…');
  if (info) {
    garment.setFabric(info.fabric);
    garment.fabric = info.fabric;
    fabricSelect.value = info.fabric;
    syncFabricSliders();
  }
}

function recut(change) {
  if (!garment.info) return;
  return useGarment(() => post(`/api/garment/${garment.info.id}/cut`, change), 'Re-cutting the garment…', activeSlot);
}

function syncFabricSliders() {
  const relief = document.getElementById('garment-relief');
  relief.value = FABRICS[fabricSelect.value].relief;
  relief.nextElementSibling.textContent = Number(relief.value).toFixed(2);
}

async function loadSamples() {
  const { samples } = await (await api('/api/samples')).json();
  const box = document.getElementById('samples');
  box.innerHTML = '';
  for (const s of samples) {
    const b = document.createElement('button');
    b.type = 'button';
    b.title = `${s.title} (Smithsonian, CC0)`;
    b.innerHTML = `<img src="${s.url}" alt="${s.title}" loading="lazy" />`;
    b.addEventListener('click', async () => {
      box.querySelectorAll('button').forEach((x) => x.classList.toggle('active', x === b));
      await uploadGarment(await (await api(s.url)).blob(), s.file);
    });
    box.appendChild(b);
  }
}

document.getElementById('garment-file').addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (file) uploadGarment(file, file.name);
  e.target.value = '';
});
wearingEl.addEventListener('click', (e) => {
  const off = e.target.closest('[data-off]');
  if (off) { takeOff(off.dataset.off); return; }
  const chip = e.target.closest('[data-slot]');
  if (chip) selectSlot(chip.dataset.slot);
});
kindSelect.addEventListener('change', () => recut({ kind: kindSelect.value }));

// Outline editor: the user's mask (or a quarter turn of a sideways photo) replaces the segmentation.
function postOutline(fields, message) {
  const body = new FormData();
  for (const [k, v] of Object.entries(fields)) {
    if (v instanceof Blob) body.append(k, v, `${k}.png`);
    else body.append(k, v);
  }
  return useGarment(() => api(`/api/garment/${garment.info.id}/outline`, { method: 'POST', body }), message, activeSlot);
}
const outlineEditor = new OutlineEditor(document.getElementById('outline-editor'), {
  apply: (png) => postOutline({ mask: png }, 'Re-cutting the garment from your outline\u2026'),
  rotate: () => postOutline({ turns: '1' }, 'Turning the photo and segmenting it again\u2026'),
});
document.getElementById('edit-outline').addEventListener('click', () => {
  if (garment.info) outlineEditor.open(garment.info).catch((err) => setGarmentStatus(err.message, true));
});
necklineSelect.addEventListener('change', () => recut({ neckline: necklineSelect.value }));
fitSelect.addEventListener('change', () => recut({ fit: fitSelect.value }));
sizeSelect.addEventListener('change', async () => {
  garment.size = sizeSelect.value;
  setGarmentStatus(`Fitting size ${sizeSelect.value === 'auto' ? 'recommended' : sizeSelect.value}…`);
  await garment.drape();
  if (garment === slots.bottom && slots.top.info) await slots.top.drape();   // the top sits on it
  if (garment === slots.top && slots.bottom.info) await slots.bottom.drape();   // its hem moved
  setGarmentStatus(`Wearing size ${garment.sizeReport.size}.`);
  renderWearing();
});
for (const label of garmentInfo.querySelectorAll('label[data-cut]')) {
  const input = label.querySelector('input');
  input.addEventListener('input', () => { input.nextElementSibling.textContent = Number(input.value).toFixed(2); });
  input.addEventListener('change', () => recut({ [label.dataset.cut]: Number(input.value) }));
}
fabricSelect.addEventListener('change', () => {
  garment.setFabric(fabricSelect.value);
  garment.fabric = fabricSelect.value;
  syncFabricSliders();
});
for (const [id, uniform] of [['garment-hue', 'hueShift'], ['garment-relief', 'relief']]) {
  const input = document.getElementById(id);
  input.addEventListener('input', () => {
    garment.set(uniform, Number(input.value));
    input.nextElementSibling.textContent = Number(input.value).toFixed(2);
  });
}
document.getElementById('garment-show').addEventListener('change', (e) => {
  for (const layer of Object.values(slots)) layer.setVisible(e.target.checked);
  updateUnderwearVisibility();
});

function makeSlots() {
  slots.bottom = new GarmentLayer(avatar, post, requestRender);
  slots.top = new GarmentLayer(avatar, post, requestRender, { outer: true });
  slots.top.under = () => (slots.bottom.info ? [{ id: slots.bottom.info.id, size: slots.bottom.size }] : []);
  slots.bottom.over = () => (slots.top.info && SLOT_OF[slots.top.info.kind] === 'top'
    ? [{ id: slots.top.info.id, size: slots.top.size }] : []);
  for (const layer of Object.values(slots)) {
    layer.onSize = (report) => {
      if (layer === garment) showSize(report);
      renderWearing();
    };
  }
  garment = slots.top;
}

// ------------------------------------------------------------------ underwear
// Built-in bra and briefs, made by the same cloth machinery as garments (so they fit every body
// and follow the sliders). A worn garment hides the piece it covers, which also avoids two
// layers of cloth fighting for the same few millimetres.
const COVERS = {
  tshirt: ['bra'], tanktop: ['bra'], shirt: ['bra'], kurta: ['bra', 'briefs'], dress: ['bra', 'briefs'],
  skirt: ['briefs'], shorts: ['briefs'],
  pants: ['briefs'], palazzo: ['briefs'], peplum: ['bra'], straight_pants: ['briefs'],
};
const underwear = new Map();          // kind -> GarmentLayer
const underwearToggle = document.getElementById('show-underwear');

// Only the latest call counts: switching to male right after the page loaded, the women's set (requested
// on load) could arrive after the men's and stay, so a man wore the bandeau bra.
let underwearRequest = 0;

async function loadUnderwear(sex) {
  const request = ++underwearRequest;
  const { items } = await (await api(`/api/underwear?sex=${sex}`)).json();
  if (request !== underwearRequest) return;
  for (const layer of underwear.values()) layer.remove();
  underwear.clear();
  await Promise.all(items.map(async (info) => {
    const layer = new GarmentLayer(avatar, post, requestRender);
    underwear.set(info.kind, layer);
    await layer.load(info);
    if (request !== underwearRequest) {          // superseded while loading: its mesh was added at the end
      layer.remove();
      return;
    }
    layer.setFabric('knit');
  }));
  if (request === underwearRequest) updateUnderwearVisibility();
}

function updateUnderwearVisibility() {
  const covered = Object.values(slots).filter((l) => l.info && l.visible).flatMap((l) => COVERS[l.info.kind] ?? []);
  for (const [kind, layer] of underwear) layer.setVisible(underwearToggle.checked && !covered.includes(kind));
}

underwearToggle.addEventListener('change', updateUnderwearVisibility);

function drapeAll() {
  for (const layer of [...Object.values(slots), ...underwear.values()]) {
    layer.drape().catch((err) => setGarmentStatus(`Draping failed (${err.message}).`, true));
  }
}

for (const type of ['input', 'change', 'click']) document.querySelector('.panel').addEventListener(type, requestRender);

// ------------------------------------------------------------------ start-up
async function loadModel() {
  setStatus('Loading the morphable body model…');
  const buffer = await (await api('/api/model.glb')).arrayBuffer();
  const gltf = await new GLTFLoader().parseAsync(buffer, '');
  avatar = new MorphableBody(gltf);
  for (const mesh of avatar.meshes) {
    mesh.castShadow = true;
    mesh.receiveShadow = true;
  }
  avatar.body.material = shading.material;
  scene.add(avatar.root);
  avatar.apply(SEX[state.sex], {});
  buildSliders();
  makeSlots();
  avatar.onSettle = drapeAll;
  loadUnderwear(state.sex).catch((err) => setGarmentStatus(`Underwear unavailable (${err.message}).`, true));
  if (import.meta.env.DEV) {
    window.tryon = {
      avatar, shading, slots, underwear, renderer, scene, camera, controls, fit, setCameraView, uploadGarment,
      get garment() { return garment; },
    };
  }
}

// The backend takes a while to start (body model, networks): wait for it rather than fail.
async function waitForBackend(timeoutMs = 180000) {
  const start = performance.now();
  for (;;) {
    try {
      if ((await fetch('/api/defaults?sex=female')).ok) return;
    } catch { /* not up yet */ }
    if (performance.now() - start > timeoutMs) throw new Error('no answer from the backend');
    setStatus('Waiting for the backend to start… (uvicorn tryon.api:app --port 8000, from backend/)');
    await new Promise((resolve) => setTimeout(resolve, 2000));
  }
}

waitForBackend()
  .then(() => {
    loadSamples().catch(() => setGarmentStatus('Samples unavailable.', true));
    return Promise.all([loadModel(), loadDefaults(state.sex)]);
  })
  .then(predict)
  .then(fit)
  .catch((err) => setStatus(`Backend not reachable (${err.message}). Start it with: uvicorn tryon.api:app --port 8000`, true));
