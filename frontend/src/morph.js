// GPU morphing (Phase 2): the body is the MakeHuman base mesh with all 72 targets
// as glTF morph targets, so three.js evaluates  V = V_base + sum_k w_k Delta_k  in
// the vertex shader. Moving a slider only changes the 72 weights w_k; no mesh
// data is sent to the GPU and no server call is needed.
//
// The weights come from the named shape parameters through the piecewise-linear
// basis exported by the backend (BodyModel.influence_basis):
//   w = (1 - sex) * w_female + sex * w_male,
//   w_sex = base + sum_p up[p] * max(p, 0) + down[p] * max(-p, 0)
import * as THREE from 'three';

const RENORMAL_DELAY_MS = 120;

function dense(sparse, n) {
  const w = new Float32Array(n);
  for (const [k, v] of Object.entries(sparse)) w[Number(k)] = v;
  return w;
}

export class MorphableBody {
  constructor(gltf) {
    this.root = gltf.scene;
    const morph = this.root.userData.morph;
    this.params = morph.params;
    this.meshes = [];
    this.root.traverse((o) => { if (o.isMesh && o.morphTargetInfluences) this.meshes.push(o); });
    this.body = this.meshes.find((m) => m.name === 'body') ?? this.meshes[0];
    this.nTargets = this.body.morphTargetInfluences.length;

    this.basis = {};
    for (const sex of ['female', 'male']) {
      const b = morph.influence[sex];
      this.basis[sex] = {
        base: dense(b.base, this.nTargets),
        up: Object.fromEntries(Object.entries(b.up).map(([p, s]) => [p, dense(s, this.nTargets)])),
        down: Object.fromEntries(Object.entries(b.down).map(([p, s]) => [p, dense(s, this.nTargets)])),
      };
    }

    // Floor and height: the lowest / highest vertex of any body lies in these small sets,
    // so their y-coordinates are cheap to evaluate on the CPU every frame.
    const geo = this.body.geometry;
    const pick = (ids) => ({
      base: Float32Array.from(ids, (i) => geo.attributes.position.getY(i)),
      delta: geo.morphAttributes.position.map((a) => Float32Array.from(ids, (i) => a.getY(i))),
    });
    this.floorSet = pick(morph.floor_vertices);
    this.topSet = pick(morph.top_vertices);

    for (const mesh of this.meshes) {
      // Keep the exported base normals n(V_base); the normal attribute itself gets re-anchored.
      mesh.userData.baseNormals = mesh.geometry.attributes.normal.array.slice();
      mesh.userData.weld = weldMap(mesh.geometry.attributes.position.array);
      mesh.frustumCulled = false;   // the bounding sphere of the base mesh does not follow the morphs
    }

    this.sex = 0;
    this.values = {};
    this.weights = new Float32Array(this.nTargets);
    this.heightM = 0;
    this.tween = null;
    this.renormalAt = 0;
    this.followers = new Set();   // other meshes with the same 72 morph targets (garments)
    this.onSettle = null;         // called once the body has stopped changing
    this.changed = true;          // something visible changed since the last consumeChange()
  }

  /** True once after each visible change (for rendering on demand). */
  consumeChange() {
    const c = this.changed;
    this.changed = false;
    return c;
  }

  // ---------------------------------------------------------------- weights
  computeWeights(sex, values) {
    const w = new Float32Array(this.nTargets);
    for (const [name, s] of [['female', 1 - sex], ['male', sex]]) {
      if (s === 0) continue;
      const b = this.basis[name];
      for (let k = 0; k < w.length; k++) w[k] += s * b.base[k];
      for (const [p, v] of Object.entries(values)) {
        if (!v) continue;
        const vec = v > 0 ? b.up[p] : b.down[p];
        const a = s * Math.abs(v);
        for (let k = 0; k < w.length; k++) w[k] += a * vec[k];
      }
    }
    return w;
  }

  /** Show the body with these parameters immediately (GPU blend + floor), normals re-anchored shortly after. */
  apply(sex, values) {
    this.sex = sex;
    this.values = { ...values };
    this.weights = this.computeWeights(sex, this.values);
    for (const mesh of [...this.meshes, ...this.followers]) {
      this.weights.forEach((wk, k) => { mesh.morphTargetInfluences[k] = wk; });
    }

    const evalY = (set) => {
      const y = set.base.slice();
      this.weights.forEach((wk, k) => {
        if (wk === 0) return;
        const d = set.delta[k];
        for (let i = 0; i < y.length; i++) y[i] += wk * d[i];
      });
      return y;
    };
    const floor = Math.min(...evalY(this.floorSet));
    this.root.position.y = -floor;
    this.heightM = Math.max(...evalY(this.topSet)) - floor;
    this.renormalAt = performance.now() + RENORMAL_DELAY_MS;
    this.changed = true;
  }

  /** Animate the parameters linearly to a new body (e.g. the solved fit). */
  tweenTo(sex, values, durationMs = 700) {
    const names = new Set([...Object.keys(this.values), ...Object.keys(values)]);
    this.tween = {
      from: { sex: this.sex, values: { ...this.values } },
      to: { sex, values: { ...values } },
      names: [...names],
      start: performance.now(),
      duration: durationMs,
    };
  }

  /** Call once per frame. Returns true while something changed. */
  update(now) {
    if (this.tween) {
      const { from, to, names, start, duration } = this.tween;
      const t = Math.min((now - start) / duration, 1);
      const e = t * t * (3 - 2 * t);                                 // smoothstep easing
      const lerp = (a = 0, b = 0) => a + (b - a) * e;
      const values = Object.fromEntries(names.map((n) => [n, lerp(from.values[n], to.values[n])]));
      this.apply(lerp(from.sex, to.sex), values);
      if (t === 1) {
        this.apply(to.sex, to.values);
        this.tween = null;
      }
      return true;
    }
    if (this.renormalAt && now >= this.renormalAt) {
      this.renormalAt = 0;
      for (const mesh of this.meshes) this.reanchorNormals(mesh);
      this.onSettle?.();
      return true;
    }
    return false;
  }

  // ---------------------------------------------------------------- exact normals
  // The vertex shader blends normals linearly, N = N_attr + sum_k w_k dN_k, but true normals
  // are not linear in w (the error peaks in folds such as under the bust). When the body has
  // settled we compute the exact normals n(V(w)) on the CPU and set
  //     N_attr = n(V(w)) - sum_k w_k dN_k
  // so the shader's sum is exact at w and a first-order expansion around w nearby.
  reanchorNormals(mesh) {
    const geo = mesh.geometry;
    const pos = geo.attributes.position.array;
    const n = pos.length;
    const P = pos.slice();
    const sumDN = new Float32Array(n);
    this.weights.forEach((wk, k) => {
      if (wk === 0) return;
      const dp = geo.morphAttributes.position[k].array;
      const dn = geo.morphAttributes.normal[k].array;
      for (let i = 0; i < n; i++) {
        P[i] += wk * dp[i];
        sumDN[i] += wk * dn[i];
      }
    });

    const exact = areaWeightedNormals(P, geo.index.array, mesh.userData.weld);
    const normal = geo.attributes.normal;
    for (let i = 0; i < n; i++) normal.array[i] = exact[i] - sumDN[i];
    normal.needsUpdate = true;
  }

  /**
   * Angle (degrees) between the normals the shader shows now and the exact ones; leaves the
   * mesh re-anchored. anchored = false measures the plain glTF blend from the base mesh instead.
   */
  normalErrorDegrees(mesh = this.body, anchored = true) {
    const geo = mesh.geometry;
    if (!anchored) geo.attributes.normal.array.set(mesh.userData.baseNormals);
    const linear = blendNormals(geo, this.weights);
    this.reanchorNormals(mesh);
    const exact = blendNormals(geo, this.weights);
    let sum = 0, max = 0;
    for (let i = 0; i < linear.length; i += 3) {
      const d = Math.min(1, linear[i] * exact[i] + linear[i + 1] * exact[i + 1] + linear[i + 2] * exact[i + 2]);
      const deg = THREE.MathUtils.radToDeg(Math.acos(d));
      sum += deg;
      max = Math.max(max, deg);
    }
    return { mean: sum / (linear.length / 3), max };
  }
}

// Area-weighted vertex normals: each triangle adds its cross product (length = 2 * area) to its
// corners; summing per welded vertex keeps the shading smooth across UV seams.
export function areaWeightedNormals(P, index, { weld, count } = identityWeld(P.length / 3)) {
  const acc = new Float32Array(count * 3);
  for (let t = 0; t < index.length; t += 3) {
    const a = index[t] * 3, b = index[t + 1] * 3, c = index[t + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (let j = t; j < t + 3; j++) {
      const w = weld[index[j]] * 3;
      acc[w] += nx; acc[w + 1] += ny; acc[w + 2] += nz;
    }
  }
  const out = new Float32Array(P.length);
  for (let v = 0; v < out.length / 3; v++) {
    const w = weld[v] * 3;
    const len = Math.hypot(acc[w], acc[w + 1], acc[w + 2]) || 1;
    out[v * 3] = acc[w] / len; out[v * 3 + 1] = acc[w + 1] / len; out[v * 3 + 2] = acc[w + 2] / len;
  }
  return out;
}

function identityWeld(n) {
  return { weld: Uint32Array.from({ length: n }, (_, i) => i), count: n };
}

// Vertices split at UV seams share a position; give every distinct position one id.
function weldMap(positions) {
  const ids = new Map();
  const weld = new Uint32Array(positions.length / 3);
  for (let v = 0; v < weld.length; v++) {
    const key = `${positions[v * 3]},${positions[v * 3 + 1]},${positions[v * 3 + 2]}`;
    if (!ids.has(key)) ids.set(key, ids.size);
    weld[v] = ids.get(key);
  }
  return { weld, count: ids.size };
}

// What the vertex shader computes for normals, normalised.
function blendNormals(geo, weights) {
  const out = geo.attributes.normal.array.slice();
  weights.forEach((wk, k) => {
    if (wk === 0) return;
    const dn = geo.morphAttributes.normal[k].array;
    for (let i = 0; i < out.length; i++) out[i] += wk * dn[i];
  });
  for (let i = 0; i < out.length; i += 3) {
    const len = Math.hypot(out[i], out[i + 1], out[i + 2]) || 1;
    out[i] /= len; out[i + 1] /= len; out[i + 2] /= len;
  }
  return out;
}
