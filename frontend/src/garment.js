// Phase 3: the garment on the avatar.
//
// The backend cuts a cloth shell out of the body and drapes it (offset, tension,
// hang, smoothing, push-out); this file shows it. The shell has the body's 72 morph
// targets (A * Delta_k), so it follows the sliders on the GPU like the body does;
// when the body settles, the exact drape for that body is fetched and the shell is
// re-anchored on it:  base = P_exact - sum_k w_k * Delta_k.
//
// Texturing: the photo (warped to the shell's planar front UVs) on the front, and a
// seamless tile of the fabric everywhere else, mapped triplanarly on the shell's rest
// pose so the sides and back never show the stretch of a planar projection.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { areaWeightedNormals } from './morph.js';

// Fabric presets: microfacet roughness, sheen (fibre glow at grazing angles) and relief
// (normal-map strength). Satin is smooth with a strong sheen; denim is rough with deep relief.
export const FABRICS = {
  cotton: { label: 'Cotton', roughness: 0.85, sheen: 0.2, sheenRoughness: 0.6, relief: 1.0 },
  denim: { label: 'Denim', roughness: 0.9, sheen: 0.1, sheenRoughness: 0.5, relief: 2.2 },
  satin: { label: 'Satin', roughness: 0.32, sheen: 0.8, sheenRoughness: 0.3, relief: 0.35 },
  knit: { label: 'Knit', roughness: 0.95, sheen: 0.55, sheenRoughness: 0.8, relief: 1.8 },
};

const vertexShader = /* glsl */ `
attribute float _front;
attribute vec3 _rest;
attribute vec3 _restnormal;
varying vec2 vUv;
varying float vFront;
varying vec3 vRest;
varying vec3 vRestNormal;
varying vec3 vViewPosition;

#include <common>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <shadowmap_pars_vertex>

void main() {
  vUv = uv;
  vFront = _front;
  vRest = _rest;
  vRestNormal = _restnormal;
  #include <beginnormal_vertex>
  #include <morphinstance_vertex>
  #include <morphnormal_vertex>
  #include <defaultnormal_vertex>
  #include <normal_vertex>
  #include <begin_vertex>
  #include <morphtarget_vertex>
  #include <project_vertex>
  vViewPosition = - mvPosition.xyz;
  #include <worldpos_vertex>
  #include <shadowmap_vertex>
}
`;

const fragmentShader = /* glsl */ `
uniform sampler2D frontMap;
uniform sampler2D frontNormalMap;
uniform sampler2D backMap;
uniform sampler2D backNormalMap;
uniform float tileScale;
uniform mat3 normalMatrix;
uniform float hueShift;
uniform float relief;
uniform float roughness;
uniform float sheen;
uniform float sheenRoughness;
varying vec2 vUv;
varying float vFront;
varying vec3 vRest;
varying vec3 vRestNormal;
varying vec3 vViewPosition;

#include <common>
#include <packing>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <shadowmap_pars_fragment>

// Recolour: rotate the chroma (I, Q) around the luma axis Y of the YIQ colour space.
vec3 hueRotate( vec3 c, float angle ) {
  const mat3 toYIQ = mat3( 0.299, 0.596, 0.211, 0.587, -0.274, -0.523, 0.114, -0.322, 0.312 );
  const mat3 toRGB = mat3( 1.0, 1.0, 1.0, 0.956, -0.272, -1.106, 0.621, -0.647, 1.703 );
  vec3 yiq = toYIQ * c;
  float s = sin( angle ), k = cos( angle );
  yiq.yz = vec2( k * yiq.y - s * yiq.z, s * yiq.y + k * yiq.z );
  return max( toRGB * yiq, 0.0 );
}

// Tangent frame from screen-space derivatives (no tangent attribute needed): T and B are the
// surface directions in which u and v grow.
mat3 cotangentFrame( vec3 N, vec3 p, vec2 uv ) {
  vec3 dp1 = dFdx( p ), dp2 = dFdy( p );
  vec2 duv1 = dFdx( uv ), duv2 = dFdy( uv );
  vec3 dp2perp = cross( dp2, N ), dp1perp = cross( N, dp1 );
  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
  float invmax = inversesqrt( max( max( dot( T, T ), dot( B, B ) ), 1e-12 ) );
  return mat3( T * invmax, B * invmax, N );
}

// Triplanar mapping: project the rest pose along x, y and z and blend the three samples by
// |n|^4, so every surface takes the projection it faces most directly.
vec3 triplanarWeights( vec3 n ) {
  vec3 w = pow( abs( n ), vec3( 4.0 ) );
  return w / ( w.x + w.y + w.z );
}

vec3 tileColour( vec3 p, vec3 w ) {
  return w.x * texture2D( backMap, p.zy * tileScale ).rgb + w.y * texture2D( backMap, p.xz * tileScale ).rgb
    + w.z * texture2D( backMap, p.xy * tileScale ).rgb;
}

// Triplanar normal map with the "whiteout" blend (Golus 2017): each projection's tangent-space
// normal is added to the matching components of the surface normal, then swizzled back.
vec3 tileNormal( vec3 p, vec3 n, vec3 w ) {
  vec3 tx = texture2D( backNormalMap, p.zy * tileScale ).xyz * 2.0 - 1.0;
  vec3 ty = texture2D( backNormalMap, p.xz * tileScale ).xyz * 2.0 - 1.0;
  vec3 tz = texture2D( backNormalMap, p.xy * tileScale ).xyz * 2.0 - 1.0;
  tx.xy *= relief; ty.xy *= relief; tz.xy *= relief;
  tx = vec3( tx.xy + n.zy, abs( tx.z ) * n.x );
  ty = vec3( ty.xy + n.xz, abs( ty.z ) * n.y );
  tz = vec3( tz.xy + n.xy, abs( tz.z ) * n.z );
  return normalize( tx.zyx * w.x + ty.xzy * w.y + tz.xyz * w.z );
}

// Diffuse (energy left after Fresnel) + GGX specular + Charlie sheen (Estevez & Kulla 2017),
// the retro-reflective glow of fibres seen at grazing angles.
vec3 fabricBRDF( vec3 N, vec3 L, vec3 V, vec3 albedo ) {
  vec3 H = normalize( L + V );
  float NdotL = max( dot( N, L ), 1e-4 ), NdotV = max( dot( N, V ), 1e-4 );
  float NdotH = max( dot( N, H ), 0.0 ), VdotH = max( dot( V, H ), 0.0 );
  float a = roughness * roughness, a2 = a * a;
  float d = NdotH * NdotH * ( a2 - 1.0 ) + 1.0;
  float D = a2 / ( PI * d * d );
  float F = 0.04 + 0.96 * pow( 1.0 - VdotH, 5.0 );
  float k = ( roughness + 1.0 ) * ( roughness + 1.0 ) / 8.0;
  float G = NdotL / ( NdotL * ( 1.0 - k ) + k ) * NdotV / ( NdotV * ( 1.0 - k ) + k );
  float specular = D * F * G / ( 4.0 * NdotL * NdotV );
  float sa = max( sheenRoughness * sheenRoughness, 1e-3 );
  float sinH = sqrt( max( 1.0 - NdotH * NdotH, 0.0 ) );
  float Ds = ( 2.0 + 1.0 / sa ) * pow( sinH, 1.0 / sa ) / ( 2.0 * PI );
  float Vs = 1.0 / ( 4.0 * ( NdotL + NdotV - NdotL * NdotV ) );
  vec3 sheenColour = mix( vec3( 1.0 ), albedo, 0.5 ) * sheen;
  return albedo * RECIPROCAL_PI * ( 1.0 - F ) + vec3( specular ) + sheenColour * Ds * Vs;
}

void main() {
  vec3 restN = normalize( vRestNormal );
  vec3 w = triplanarWeights( restN );
  vec3 albedo = hueRotate( mix( tileColour( vRest, w ), texture2D( frontMap, vUv ).rgb, vFront ), hueShift );

  vec3 N = normalize( vNormal );
  float facing = gl_FrontFacing ? 1.0 : -1.0;
  if ( ! gl_FrontFacing ) { N = - N; albedo *= 0.7; }         // the inside of the garment
  // front: the photo's normal map in the frame of its UVs
  vec3 nf = texture2D( frontNormalMap, vUv ).xyz * 2.0 - 1.0;
  nf.xy *= relief;
  vec3 Nfront = normalize( cotangentFrame( N, - vViewPosition, vUv ) * nf );
  // elsewhere: the tile's relief, found in the rest pose and carried over to the current normal
  vec3 Ntile = normalize( N + facing * normalMatrix * ( tileNormal( vRest, restN, w ) - restN ) );
  N = normalize( mix( Ntile, Nfront, vFront ) );
  vec3 V = normalize( vViewPosition );

  vec3 colour = vec3( 0.0 );
  #if NUM_HEMI_LIGHTS > 0
  #pragma unroll_loop_start
  for ( int i = 0; i < NUM_HEMI_LIGHTS; i ++ ) {
    colour += albedo * RECIPROCAL_PI * getHemisphereLightIrradiance( hemisphereLights[ i ], N );
  }
  #pragma unroll_loop_end
  #endif
  #if NUM_DIR_LIGHTS > 0
  vec3 E;
  #pragma unroll_loop_start
  for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {
    E = directionalLights[ i ].color;
    #if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_DIR_LIGHT_SHADOWS )
    if ( receiveShadow ) E *= getShadow( directionalShadowMap[ i ], directionalLightShadows[ i ].shadowMapSize,
      directionalLightShadows[ i ].shadowIntensity, directionalLightShadows[ i ].shadowBias,
      directionalLightShadows[ i ].shadowRadius, vDirectionalShadowCoord[ i ] );
    #endif
    colour += E * max( dot( N, directionalLights[ i ].direction ), 0.0 ) * fabricBRDF( N, directionalLights[ i ].direction, V, albedo );
  }
  #pragma unroll_loop_end
  #endif
  gl_FragColor = vec4( colour, 1.0 );
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

function fabricMaterial() {
  const blank = new THREE.DataTexture(new Uint8Array([128, 128, 255, 255]), 1, 1);
  blank.needsUpdate = true;
  return new THREE.ShaderMaterial({
    name: 'Fabric',
    lights: true,
    side: THREE.DoubleSide,
    uniforms: THREE.UniformsUtils.merge([THREE.UniformsLib.lights, {
      frontMap: { value: null }, frontNormalMap: { value: blank },
      backMap: { value: null }, backNormalMap: { value: blank },
      tileScale: { value: 10 }, hueShift: { value: 0 }, relief: { value: 1 },
      roughness: { value: 0.85 }, sheen: { value: 0.2 }, sheenRoughness: { value: 0.6 },
    }]),
    vertexShader,
    fragmentShader,
  });
}

async function loadTexture(url, colour, repeat = false) {
  const tex = await new THREE.TextureLoader().loadAsync(url);
  tex.flipY = false;                                  // UVs follow the glTF convention (v down)
  tex.colorSpace = colour ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  if (repeat) tex.wrapS = tex.wrapT = THREE.MirroredRepeatWrapping;
  tex.anisotropy = 8;
  return tex;
}

export class GarmentLayer {
  constructor(avatar, post, onChange = () => {}, { outer = false } = {}) {
    this.avatar = avatar;
    this.post = post;               // (path, json) -> fetch Response
    this.onChange = onChange;       // something visible changed (render on demand)
    this.info = null;               // API summary of the current garment
    this.mesh = null;
    this.material = fabricMaterial();
    if (outer) {                    // worn over another garment: win the depth test where they touch
      Object.assign(this.material, { polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2 });
    }
    this.seq = 0;
    this.visible = true;
    this.size = 'auto';             // the size worn: "auto" (recommended) or XS .. XXL
    this.under = () => [];          // garments worn underneath: [{ id, size }]
    this.over = () => [];           // garments worn over it (a bottom under a top lies flat there)
    this.sizeReport = null;         // { size, recommended, fit } from the last drape
    this.onSize = () => {};
  }

  /** Show the garment described by an /api/garment response. */
  async load(info) {
    const buffer = await (await fetch(info.model)).arrayBuffer();
    const gltf = await new GLTFLoader().parseAsync(buffer, '');
    let mesh = null;
    gltf.scene.traverse((o) => { if (o.isMesh && !mesh) mesh = o; });
    const [front, frontN, back, backN] = await Promise.all([
      loadTexture(info.files['front.jpg'], true), loadTexture(info.files['front_n.png'], false),
      loadTexture(info.files['back.jpg'], true, true), loadTexture(info.files['back_n.png'], false, true),
    ]);
    const u = this.material.uniforms;
    for (const t of [u.frontMap.value, u.backMap.value]) t?.dispose();
    u.frontMap.value = front;
    u.frontNormalMap.value = frontN;
    u.backMap.value = back;
    u.backNormalMap.value = backN;
    u.tileScale.value = 1 / info.tile_m;               // tiles per metre

    if (this.info?.id !== info.id) this.size = 'auto';   // a new garment starts in the recommended size
    this.remove();
    mesh.removeFromParent();
    mesh.material = this.material;
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    mesh.visible = false;           // until draped on the current body
    this.mesh = mesh;
    this.info = info;
    this.avatar.root.add(mesh);
    this.avatar.followers.add(mesh);
    this.avatar.weights.forEach((w, k) => { mesh.morphTargetInfluences[k] = w; });
    await this.drape();
  }

  remove() {
    if (!this.mesh) return;
    this.avatar.followers.delete(this.mesh);
    this.mesh.removeFromParent();
    this.mesh.geometry.dispose();
    this.mesh = null;
    this.info = null;
    this.sizeReport = null;
  }

  /** Fetch the exact drape for the current body and re-anchor the shell on it. */
  async drape() {
    if (!this.mesh) return;
    const seq = ++this.seq;
    const weights = this.avatar.weights.slice();
    const params = Object.fromEntries(Object.entries(this.avatar.values).filter(([, v]) => v !== 0));
    const res = await this.post(`/api/garment/${this.info.id}/fit`,
      { sex: this.avatar.sex, params, size: this.size, under: this.under(), over: this.over() });
    const P = new Float32Array(await res.arrayBuffer());
    if (seq !== this.seq || !this.mesh) return;     // a newer drape is on its way
    this.sizeReport = {
      size: res.headers.get('X-Size'), recommended: res.headers.get('X-Size-Recommended') || null,
      fit: JSON.parse(res.headers.get('X-Size-Fit') || '{}'),
    };
    this.onSize(this.sizeReport);
    const geo = this.mesh.geometry;
    const base = P.slice();
    weights.forEach((wk, k) => {
      if (wk === 0) return;
      const d = geo.morphAttributes.position[k].array;
      for (let i = 0; i < base.length; i++) base[i] -= wk * d[i];
    });
    geo.attributes.position.array.set(base);
    geo.attributes.position.needsUpdate = true;
    geo.attributes.normal.array.set(areaWeightedNormals(P, geo.index.array));
    geo.attributes.normal.needsUpdate = true;
    this.mesh.visible = this.visible;
    this.onChange();
  }

  setFabric(name) {
    const f = FABRICS[name];
    const u = this.material.uniforms;
    u.roughness.value = f.roughness;
    u.sheen.value = f.sheen;
    u.sheenRoughness.value = f.sheenRoughness;
    u.relief.value = f.relief;
    this.onChange();
  }

  set(name, value) {
    this.material.uniforms[name].value = value;
    this.onChange();
  }

  setVisible(on) {
    this.visible = on;
    if (this.mesh) this.mesh.visible = on;
    this.onChange();
  }
}
