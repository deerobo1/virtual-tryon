// Switchable illumination models in one custom ShaderMaterial (Phase 2).
//
// All models use the scene's own three.js lights (hemisphere + directional,
// shadow maps included) and the same physically based units as three.js's
// built-in materials: a light of colour E reflects E * max(0, N.L) * f, where
// f is the BRDF and the Lambert term is k_d / pi. That makes the models directly
// comparable with each other and with MeshStandardMaterial.
//
// Every model can be evaluated per fragment (Phong shading: interpolate the
// normal, light every pixel) or per vertex (Gouraud shading: light the
// vertices, interpolate the colour).
import * as THREE from 'three';

const frac = (num, den) => `<span class="frac"><span>${num}</span><span>${den}</span></span>`;
const kd = 'k<sub>d</sub>';
// Shared by all our models: hemisphere ambient + every directional light through the BRDF.
const REFLECTION = [
  `L<sub>o</sub> = ${frac(kd, '&pi;')} E<sub>amb</sub>(N)`,
  `&emsp;&ensp;+ &Sigma;<sub>i</sub> E<sub>i</sub> max(0, N&middot;L<sub>i</sub>) ( ${frac(kd, '&pi;')} + f<sub>s</sub> )`,
];

export const MODELS = [
  {
    id: 'lambert', label: 'Lambert', params: [],
    formula: [...REFLECTION, 'f<sub>s</sub> = 0'],
    note: 'Ideal diffuse surface: brightness depends only on the angle to the light, not on where you look from.',
  },
  {
    id: 'phong', label: 'Phong', params: ['ks', 'shininess'],
    formula: [...REFLECTION, `f<sub>s</sub> = k<sub>s</sub> ${frac('n + 2', '2&pi;')} max(0, R&middot;V)<sup>n</sup>`,
      'R = reflect(&minus;L, N)'],
    note: 'Specular lobe around the mirror direction R. (n+2)/2&pi; keeps the reflected energy constant as n changes.',
  },
  {
    id: 'blinn', label: 'Blinn-Phong', params: ['ks', 'shininess'],
    formula: [...REFLECTION, `f<sub>s</sub> = k<sub>s</sub> ${frac('n + 8', '8&pi;')} max(0, N&middot;H)<sup>n</sup>`,
      `H = ${frac('L + V', '|L + V|')}`],
    note: 'Half-vector instead of R: cheaper, and highlights stay round at grazing angles. The same n gives a wider highlight than Phong (n<sub>Blinn</sub> &asymp; 4 n<sub>Phong</sub> matches).',
  },
  {
    id: 'cook', label: 'Cook-Torrance (GGX)', params: ['roughness'],
    formula: [...REFLECTION, `f<sub>s</sub> = ${frac('D(H) F(V&middot;H) G(L, V)', '4 (N&middot;L)(N&middot;V)')}`],
    note: 'Microfacet BRDF: D = GGX facet distribution (&alpha; = roughness&sup2;), F = Schlick Fresnel with F<sub>0</sub> = 0.028 (skin, n &asymp; 1.4), G = Smith/Schlick-GGX shadowing-masking. The diffuse term is scaled by (1 &minus; F).',
  },
  {
    id: 'standard', label: 'three.js Standard (reference)', params: ['roughness'],
    formula: ['three.js MeshStandardMaterial'],
    note: 'The library\'s built-in PBR material (GGX with multiple-scattering compensation) with the same colour, roughness and lights, to check our Cook-Torrance against.',
  },
];

const MODEL_INDEX = { lambert: 0, phong: 1, blinn: 2, cook: 3 };

// Shared by both stages: BRDFs and the per-light / ambient sums. Directions are in view space.
const lighting = /* glsl */ `
uniform int shadingModel;
uniform vec3 albedo;
uniform float ks;
uniform float shininess;
uniform float roughness;

const float F0 = 0.028;   // reflectance at normal incidence of skin (refractive index ~1.4)

vec3 brdf( vec3 N, vec3 L, vec3 V ) {
  vec3 diffuse = albedo * RECIPROCAL_PI;
  float spec = 0.0;
  if ( shadingModel == 1 ) {                       // Phong
    vec3 R = reflect( -L, N );
    spec = ks * ( shininess + 2.0 ) / ( 2.0 * PI ) * pow( max( dot( R, V ), 0.0 ), shininess );
  } else if ( shadingModel == 2 ) {                // Blinn-Phong
    vec3 H = normalize( L + V );
    spec = ks * ( shininess + 8.0 ) / ( 8.0 * PI ) * pow( max( dot( N, H ), 0.0 ), shininess );
  } else if ( shadingModel == 3 ) {                // Cook-Torrance
    vec3 H = normalize( L + V );
    float NdotL = max( dot( N, L ), 1e-4 ), NdotV = max( dot( N, V ), 1e-4 );
    float NdotH = max( dot( N, H ), 0.0 ), VdotH = max( dot( V, H ), 0.0 );
    float a = roughness * roughness, a2 = a * a;
    float d = NdotH * NdotH * ( a2 - 1.0 ) + 1.0;
    float D = a2 / ( PI * d * d );                                   // GGX / Trowbridge-Reitz
    float F = F0 + ( 1.0 - F0 ) * pow( 1.0 - VdotH, 5.0 );            // Schlick
    float k = ( roughness + 1.0 ) * ( roughness + 1.0 ) / 8.0;       // Schlick-GGX, direct lighting
    float G = NdotL / ( NdotL * ( 1.0 - k ) + k ) * NdotV / ( NdotV * ( 1.0 - k ) + k );
    spec = D * F * G / ( 4.0 * NdotL * NdotV );
    diffuse *= 1.0 - F;                                              // energy refracted into the skin
  }
  return diffuse + vec3( spec );
}

// Hemisphere light: irradiance blends ground -> sky colour with the normal's elevation.
vec3 ambientIrradiance( vec3 N ) {
  vec3 E = vec3( 0.0 );
  #if NUM_HEMI_LIGHTS > 0
  #pragma unroll_loop_start
  for ( int i = 0; i < NUM_HEMI_LIGHTS; i ++ ) {
    E += getHemisphereLightIrradiance( hemisphereLights[ i ], N );
  }
  #pragma unroll_loop_end
  #endif
  return E;
}

vec3 directRadiance( vec3 N, vec3 V, vec3 L, vec3 E ) {
  return E * max( dot( N, L ), 0.0 ) * brdf( N, L, V );
}
`;

const vertexShader = /* glsl */ `
varying vec3 vViewPosition;
uniform bool perVertex;
varying vec3 vShadowedLight;   // Gouraud: radiance from shadow-casting lights (shadow applied per pixel)
varying vec3 vOtherLight;      // Gouraud: everything else

#include <common>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <shadowmap_pars_vertex>
#include <lights_pars_begin>
${lighting}

void main() {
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

  vShadowedLight = vec3( 0.0 );
  vOtherLight = vec3( 0.0 );
  if ( perVertex ) {
    vec3 N = normalize( transformedNormal );
    vec3 V = normalize( vViewPosition );
    vOtherLight = albedo * RECIPROCAL_PI * ambientIrradiance( N );
    #if NUM_DIR_LIGHTS > 0
    #pragma unroll_loop_start
    for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {
      #if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_DIR_LIGHT_SHADOWS )
      vShadowedLight += directRadiance( N, V, directionalLights[ i ].direction, directionalLights[ i ].color );
      #else
      vOtherLight += directRadiance( N, V, directionalLights[ i ].direction, directionalLights[ i ].color );
      #endif
    }
    #pragma unroll_loop_end
    #endif
  }
}
`;

const fragmentShader = /* glsl */ `
varying vec3 vViewPosition;
uniform bool perVertex;
varying vec3 vShadowedLight;
varying vec3 vOtherLight;

#include <common>
#include <packing>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <shadowmap_pars_fragment>
${lighting}

void main() {
  vec3 color;
  if ( perVertex ) {
    // Gouraud: only the shadow test is per pixel (one shadow-casting light assumed).
    float shadow = 1.0;
    #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0
    if ( receiveShadow ) shadow = getShadow( directionalShadowMap[ 0 ], directionalLightShadows[ 0 ].shadowMapSize,
      directionalLightShadows[ 0 ].shadowIntensity, directionalLightShadows[ 0 ].shadowBias,
      directionalLightShadows[ 0 ].shadowRadius, vDirectionalShadowCoord[ 0 ] );
    #endif
    color = vOtherLight + shadow * vShadowedLight;
  } else {
    vec3 N = normalize( vNormal );
    vec3 V = normalize( vViewPosition );
    color = albedo * RECIPROCAL_PI * ambientIrradiance( N );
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
      color += directRadiance( N, V, directionalLights[ i ].direction, E );
    }
    #pragma unroll_loop_end
    #endif
  }
  gl_FragColor = vec4( color, 1.0 );
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// Our material and the three.js reference material, kept in sync; the viewer swaps between them.
export class SkinShading {
  constructor(color) {
    this.custom = new THREE.ShaderMaterial({
      name: 'IlluminationModels',
      lights: true,
      uniforms: THREE.UniformsUtils.merge([THREE.UniformsLib.lights, {
        shadingModel: { value: 3 },
        perVertex: { value: false },
        albedo: { value: new THREE.Color(color) },
        ks: { value: 0.15 },
        shininess: { value: 24 },
        roughness: { value: 0.55 },
      }]),
      vertexShader,
      fragmentShader,
    });
    this.reference = new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0 });
    this.model = 'cook';
  }

  get material() {
    return this.model === 'standard' ? this.reference : this.custom;
  }

  set(name, value) {
    if (name === 'model') {
      this.model = value;
      if (value in MODEL_INDEX) this.custom.uniforms.shadingModel.value = MODEL_INDEX[value];
    } else if (name === 'perVertex') {
      this.custom.uniforms.perVertex.value = value;
    } else {
      this.custom.uniforms[name].value = value;
      if (name === 'roughness') this.reference.roughness = value;
    }
  }

  set wireframe(on) {
    this.custom.wireframe = this.reference.wireframe = on;
  }

  dispose() {
    this.custom.dispose();
    this.reference.dispose();
  }
}
