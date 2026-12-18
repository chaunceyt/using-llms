// glsl.js — GLSL ES 3.00 shader sources for the vendored WebGL2 renderer.
//
// Design notes:
// - One unified fragment shader covers Basic / Lambert / Phong / Standard via
//   preprocessor defines (USE_BASIC, USE_PHONG, USE_STANDARD). Lambert is the
//   default (no specular defines).
// - Lighting happens in WORLD space: varyings carry world position/normal,
//   light positions/directions/colors are world-space uniforms.
// - Lighting intensity semantics (see core/Light.js): light color is
//   premultiplied by intensity on the CPU; there is NO 1/PI normalization, so
//   a directional light of intensity 1 on a white surface facing it yields
//   exactly 1.0. Directional ~1.6 + hemisphere ~0.55 + ambient ~0.25 reads
//   bright-but-not-blown-out on mid-gray albedo (game tuning per contract).
// - Shadows: depth is stored in a DEPTH_COMPONENT24 texture and compared
//   manually with step() so PCF tap counts/radii are fully under our control.
//   Sampler-array indexing only ever happens with loop variables (which are
//   constant-index-expressions in ESSL 3.00) — never with free variables.
// - flatShading uses dFdx/dFdy on the view-space position, exactly like
//   Three.js (cross(dFdx(vViewPosition), dFdy(vViewPosition))).
// - No color management (§0): colors go to the framebuffer as authored.

export function shaderPrefix(defineLines = []) {
  const lines = [
    '#version 300 es',
    'precision highp float;',
    'precision highp int;',
    'precision highp sampler2D;',
  ];
  for (const line of defineLines) lines.push(line);
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Lit / basic mesh shaders (shared vertex; unified fragment)
// ---------------------------------------------------------------------------

export const LIT_VERTEX_SHADER = `
in vec3 position;
in vec3 normal;
in vec2 uv;

uniform mat4 modelMatrix;
uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
uniform mat3 normalMatrix;
uniform vec4 uUvTransform;

out vec3 vWorldPosition;
out vec3 vWorldNormal;
out vec2 vUv;
out vec3 vViewPosition;

void main() {
  vec4 worldPosition = modelMatrix * vec4(position, 1.0);
  vWorldPosition = worldPosition.xyz;
  vWorldNormal = normalMatrix * normal;
  vUv = uv * uUvTransform.xy + uUvTransform.zw;
  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
  vViewPosition = -mvPosition.xyz;
  gl_Position = projectionMatrix * mvPosition;
}
`;

export const LIT_FRAGMENT_SHADER = `
in vec3 vWorldPosition;
in vec3 vWorldNormal;
in vec2 vUv;
in vec3 vViewPosition;

uniform vec3 uCameraPosition;
uniform vec3 uDiffuse;
uniform float uOpacity;

#ifdef USE_MAP
uniform sampler2D uMap;
#endif

#ifdef ALPHA_TEST
uniform float uAlphaTest;
#endif

#ifndef USE_BASIC
uniform vec3 uEmissive;
#endif

#ifdef USE_PHONG
uniform vec3 uSpecular;
uniform float uShininess;
#endif

#ifdef USE_STANDARD
uniform float uRoughness;
uniform float uMetalness;
#endif

uniform vec3 uAmbientLight;
uniform vec3 uHemiSkyColor;
uniform vec3 uHemiGroundColor;

uniform int uNumDirectionalLights;
uniform vec3 uDirectionalDirections[8];
uniform vec3 uDirectionalColors[8];

uniform int uNumPointLights;
uniform vec3 uPointPositions[8];
uniform vec3 uPointColors[8];
uniform float uPointDistances[8];
uniform float uPointDecays[8];

#ifdef USE_SHADOWS
uniform int uDirectionalShadowOn[8];
uniform mat4 uDirectionalShadowMatrices[8];
uniform vec2 uDirectionalShadowBias[8];    // x = depth bias, y = normal bias
uniform vec2 uDirectionalShadowTexel[8];   // 1.0 / shadow map size
uniform float uDirectionalShadowRadius[8];
uniform sampler2D uDirectionalShadowMaps[8];
#endif

#ifdef USE_FOG
uniform vec3 uFogColor;
uniform float uFogNear;
uniform float uFogFar;
uniform float uFogDensity;
#endif

out vec4 fragColor;

float pointAttenuation(float d, float cutoff, float decay) {
  if (cutoff > 0.0) {
    float t = clamp(1.0 - d / cutoff, 0.0, 1.0);
    return pow(t, max(decay, 0.0));
  }
  return 1.0 / (1.0 + 0.02 * d * d);
}

void main() {
  vec4 texel = vec4(1.0);
  #ifdef USE_MAP
    texel = texture(uMap, vUv);
  #endif

  vec3 albedo = uDiffuse * texel.rgb;
  float alpha = uOpacity * texel.a;

  #ifdef ALPHA_TEST
    if (alpha < uAlphaTest) discard;
  #endif

  #ifdef USE_BASIC
    vec3 color = albedo;
  #else
    vec3 N = normalize(vWorldNormal);

    #ifdef FLAT_SHADED
      vec3 fdx = dFdx(vViewPosition);
      vec3 fdy = dFdy(vViewPosition);
      N = normalize(cross(fdx, fdy));
    #endif

    #ifdef SIDE_BACK
      N = -N;
    #endif

    #ifdef DOUBLE_SIDED
      if (!gl_FrontFacing) N = -N;
    #endif

    vec3 V = normalize(uCameraPosition - vWorldPosition);

    // Ambient + hemisphere (hemisphere blended by normal.Y).
    vec3 irradiance = uAmbientLight;
    irradiance += mix(uHemiGroundColor, uHemiSkyColor, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));

    vec3 diffuseAccum = vec3(0.0);
    vec3 specularAccum = vec3(0.0);

    // ---- Directional lights (with optional shadows) ----
    for (int i = 0; i < 8; i++) {
      if (i >= uNumDirectionalLights) break;
      vec3 L = uDirectionalDirections[i];
      float ndl = dot(N, L);
      if (ndl <= 0.0) continue;
      vec3 lightColor = uDirectionalColors[i];

      float shadow = 1.0;
      #ifdef USE_SHADOWS
        if (uDirectionalShadowOn[i] == 1) {
          vec3 sp = vWorldPosition + N * uDirectionalShadowBias[i].y;
          vec4 lp = uDirectionalShadowMatrices[i] * vec4(sp, 1.0);
          vec3 sc = lp.xyz / lp.w;
          sc = sc * 0.5 + 0.5;
          if (sc.x >= 0.0 && sc.x <= 1.0 && sc.y >= 0.0 && sc.y <= 1.0 && sc.z <= 1.0) {
            float sb = uDirectionalShadowBias[i].x;
            vec2 ts = uDirectionalShadowTexel[i] * max(uDirectionalShadowRadius[i], 0.25);
            #if SHADOW_MODE == 0
              // BasicShadowMap: single tap.
              shadow = step(sc.z - sb, texture(uDirectionalShadowMaps[i], sc.xy).r);
            #elif SHADOW_MODE == 1
              // PCFShadowMap: center tap + 4 neighbors scaled by radius (blur approx).
              float s = step(sc.z - sb, texture(uDirectionalShadowMaps[i], sc.xy).r);
              s += step(sc.z - sb, texture(uDirectionalShadowMaps[i], sc.xy + vec2(ts.x, 0.0)).r);
              s += step(sc.z - sb, texture(uDirectionalShadowMaps[i], sc.xy - vec2(ts.x, 0.0)).r);
              s += step(sc.z - sb, texture(uDirectionalShadowMaps[i], sc.xy + vec2(0.0, ts.y)).r);
              s += step(sc.z - sb, texture(uDirectionalShadowMaps[i], sc.xy - vec2(0.0, ts.y)).r);
              shadow = s / 5.0;
            #else
              // PCFSoftShadowMap: 3x3 PCF taps scaled by radius.
              float s = 0.0;
              for (int dx = -1; dx <= 1; dx++) {
                for (int dy = -1; dy <= 1; dy++) {
                  vec2 off = vec2(float(dx), float(dy)) * ts;
                  s += step(sc.z - sb, texture(uDirectionalShadowMaps[i], sc.xy + off).r);
                }
              }
              shadow = s / 9.0;
            #endif
          }
        }
      #endif

      lightColor *= shadow;

      #ifdef USE_STANDARD
        float roughness = clamp(uRoughness, 0.045, 1.0);
        float metalness = clamp(uMetalness, 0.0, 1.0);
        vec3 diffuseColor = albedo * (1.0 - metalness);
        vec3 f0 = mix(vec3(0.04), albedo, metalness);
        vec3 H = normalize(L + V);
        float ndh = clamp(dot(N, H), 0.0, 1.0);
        float ndv = clamp(dot(N, V), 0.001, 1.0);
        float a = roughness * roughness;
        float a2 = a * a;
        float dDenom = ndh * ndh * (a2 - 1.0) + 1.0;
        float D = a2 / (3.14159265 * dDenom * dDenom + 1e-7);
        float k = roughness + 1.0;
        k = (k * k) / 8.0;
        float gV = ndv / (ndv * (1.0 - k) + k);
        float gL = ndl / (ndl * (1.0 - k) + k);
        float geometry = gV * gL;
        vec3 f = f0 + (1.0 - f0) * pow(1.0 - clamp(dot(V, H), 0.0, 1.0), 5.0);
        vec3 spec = (D * geometry / (4.0 * ndv * ndl + 1e-4)) * f;
        specularAccum += spec * ndl * lightColor;
        diffuseAccum += diffuseColor * ndl * lightColor;
      #else
        diffuseAccum += albedo * ndl * lightColor;
        #ifdef USE_PHONG
          vec3 H = normalize(L + V);
          float ndh = clamp(dot(N, H), 0.0, 1.0);
          float specScale = (max(uShininess, 1.0) + 8.0) / 25.132741;
          float spec = pow(ndh, max(uShininess, 1.0)) * specScale;
          specularAccum += uSpecular * (spec * ndl) * lightColor;
        #endif
      #endif
    }

    // ---- Point lights (no shadows) ----
    for (int i = 0; i < 8; i++) {
      if (i >= uNumPointLights) break;
      vec3 toLight = uPointPositions[i] - vWorldPosition;
      float dist = length(toLight);
      vec3 L = toLight / max(dist, 1e-4);
      float ndl = dot(N, L);
      if (ndl <= 0.0) continue;
      float att = pointAttenuation(dist, uPointDistances[i], uPointDecays[i]);
      vec3 lightColor = uPointColors[i] * att;

      #ifdef USE_STANDARD
        float roughness = clamp(uRoughness, 0.045, 1.0);
        float metalness = clamp(uMetalness, 0.0, 1.0);
        vec3 diffuseColor = albedo * (1.0 - metalness);
        vec3 f0 = mix(vec3(0.04), albedo, metalness);
        vec3 H = normalize(L + V);
        float ndh = clamp(dot(N, H), 0.0, 1.0);
        float ndv = clamp(dot(N, V), 0.001, 1.0);
        float a = roughness * roughness;
        float a2 = a * a;
        float dDenom = ndh * ndh * (a2 - 1.0) + 1.0;
        float D = a2 / (3.14159265 * dDenom * dDenom + 1e-7);
        float k = roughness + 1.0;
        k = (k * k) / 8.0;
        float gV = ndv / (ndv * (1.0 - k) + k);
        float gL = ndl / (ndl * (1.0 - k) + k);
        float geometry = gV * gL;
        vec3 f = f0 + (1.0 - f0) * pow(1.0 - clamp(dot(V, H), 0.0, 1.0), 5.0);
        vec3 spec = (D * geometry / (4.0 * ndv * ndl + 1e-4)) * f;
        specularAccum += spec * ndl * lightColor;
        diffuseAccum += diffuseColor * ndl * lightColor;
      #else
        diffuseAccum += albedo * ndl * lightColor;
        #ifdef USE_PHONG
          vec3 H = normalize(L + V);
          float ndh = clamp(dot(N, H), 0.0, 1.0);
          float specScale = (max(uShininess, 1.0) + 8.0) / 25.132741;
          float spec = pow(ndh, max(uShininess, 1.0)) * specScale;
          specularAccum += uSpecular * (spec * ndl) * lightColor;
        #endif
      #endif
    }

    #ifdef USE_STANDARD
      float roughness = clamp(uRoughness, 0.045, 1.0);
      float metalness = clamp(uMetalness, 0.0, 1.0);
      vec3 f0 = mix(vec3(0.04), albedo, metalness);
      vec3 ambientSpec = irradiance * f0 * (1.0 - roughness) * 0.5;
      vec3 color = irradiance * albedo * (1.0 - metalness) + ambientSpec
                 + diffuseAccum + specularAccum + uEmissive;
    #else
      vec3 color = irradiance * albedo + diffuseAccum + specularAccum + uEmissive;
    #endif
  #endif

  #ifdef USE_FOG
    float fogDepth = vViewPosition.z;
    #ifdef FOG_EXP2
      float fogFactor = 1.0 - exp(-uFogDensity * uFogDensity * fogDepth * fogDepth);
    #else
      float fogFactor = smoothstep(uFogNear, uFogFar, fogDepth);
    #endif
    color = mix(color, uFogColor, clamp(fogFactor, 0.0, 1.0));
  #endif

  fragColor = vec4(color, alpha);
}
`;

// ---------------------------------------------------------------------------
// Sprite shaders — billboarded in the vertex shader using the object's world
// scale; corners are offset in view space (camera right/up), which is exactly
// "camera right/up in world space" after the view transform.
// ---------------------------------------------------------------------------

export const SPRITE_VERTEX_SHADER = `
in vec3 position;
in vec2 uv;

uniform mat4 modelMatrix;
uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
uniform vec4 uUvTransform;
uniform vec2 uCenter;
uniform float uSpriteRotation;

out vec2 vUv;
out float vFogDepth;

void main() {
  vec4 mvCenter = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
  vec2 scale = vec2(length(modelMatrix[0].xyz), length(modelMatrix[1].xyz));
  vec2 aligned = position.xy - (uCenter - vec2(0.5));
  float c = cos(uSpriteRotation);
  float s = sin(uSpriteRotation);
  aligned = mat2(c, s, -s, c) * aligned;
  aligned *= scale;
  mvCenter.xy += aligned;
  vUv = uv * uUvTransform.xy + uUvTransform.zw;
  vFogDepth = -mvCenter.z;
  gl_Position = projectionMatrix * mvCenter;
}
`;

export const SPRITE_FRAGMENT_SHADER = `
in vec2 vUv;
in float vFogDepth;

uniform vec3 uDiffuse;
uniform float uOpacity;

#ifdef USE_MAP
uniform sampler2D uMap;
#endif

#ifdef USE_FOG
uniform vec3 uFogColor;
uniform float uFogNear;
uniform float uFogFar;
uniform float uFogDensity;
#endif

out vec4 fragColor;

void main() {
  vec4 texel = vec4(1.0);
  #ifdef USE_MAP
    texel = texture(uMap, vUv);
  #endif

  vec3 color = uDiffuse * texel.rgb;
  float alpha = uOpacity * texel.a;

  #ifdef USE_FOG
    #ifdef FOG_EXP2
      float fogFactor = 1.0 - exp(-uFogDensity * uFogDensity * vFogDepth * vFogDepth);
    #else
      float fogFactor = smoothstep(uFogNear, uFogFar, vFogDepth);
    #endif
    color = mix(color, uFogColor, clamp(fogFactor, 0.0, 1.0));
  #endif

  fragColor = vec4(color, alpha);
}
`;

// ---------------------------------------------------------------------------
// Depth-only shader for the shadow pass (depth written automatically).
// ---------------------------------------------------------------------------

export const DEPTH_VERTEX_SHADER = `
in vec3 position;
uniform mat4 uShadowMatrix;
void main() {
  gl_Position = uShadowMatrix * vec4(position, 1.0);
}
`;

export const DEPTH_FRAGMENT_SHADER = `
out vec4 fragColor;
void main() {
  fragColor = vec4(1.0);
}
`;

// ---------------------------------------------------------------------------
// ShaderMaterial support — Three.js-style GLSL1 sources are normalized to
// GLSL ES 3.00 with preprocessor defines (attribute->in, varying->out/in,
// texture2D->texture, gl_FragColor->pc_fragColor). Built-in uniforms and
// attributes are declared automatically, but only when the user source does
// not already declare them (defensive against redefinition errors). Sources
// that begin with '#version' are treated as fully raw (no prefix at all).
// ---------------------------------------------------------------------------

const BUILTIN_VERTEX_UNIFORMS = [
  ['modelMatrix', 'uniform mat4 modelMatrix;'],
  ['modelViewMatrix', 'uniform mat4 modelViewMatrix;'],
  ['projectionMatrix', 'uniform mat4 projectionMatrix;'],
  ['viewMatrix', 'uniform mat4 viewMatrix;'],
  ['normalMatrix', 'uniform mat3 normalMatrix;'],
  ['cameraPosition', 'uniform vec3 cameraPosition;'],
];

const BUILTIN_VERTEX_ATTRIBUTES = [
  ['position', 'in vec3 position;'],
  ['normal', 'in vec3 normal;'],
  ['uv', 'in vec2 uv;'],
];

const BUILTIN_FRAGMENT_UNIFORMS = [
  ['viewMatrix', 'uniform mat4 viewMatrix;'],
  ['cameraPosition', 'uniform vec3 cameraPosition;'],
];

function declares(source, name) {
  // Matches "uniform <type> name", "in vecN name", or "attribute vecN name".
  const re = new RegExp('\\b(?:uniform|in|attribute|out)\\s+[A-Za-z0-9_]+\\s+' + name + '\\b');
  return re.test(source);
}

function isRawSource(source) {
  return typeof source === 'string' && source.trimStart().startsWith('#version');
}

export function buildShaderMaterialSources(vertexSource, fragmentSource, defineLines = []) {
  const defines = defineLines.length > 0 ? defineLines.join('\n') + '\n' : '';

  let vs;
  if (isRawSource(vertexSource)) {
    vs = vertexSource;
  } else {
    const prefix = [
      '#version 300 es',
      'precision highp float;',
      'precision highp int;',
      'precision highp sampler2D;',
      '#define attribute in',
      '#define varying out',
      '#define texture2D texture',
      '#define textureCube texture',
    ];
    if (defines) prefix.push(defines);
    for (const [name, decl] of BUILTIN_VERTEX_UNIFORMS) {
      if (!declares(vertexSource, name)) prefix.push(decl);
    }
    for (const [name, decl] of BUILTIN_VERTEX_ATTRIBUTES) {
      if (!declares(vertexSource, name)) prefix.push(decl);
    }
    vs = prefix.join('\n') + '\n' + vertexSource;
  }

  let fs;
  if (isRawSource(fragmentSource)) {
    fs = fragmentSource;
  } else {
    const prefix = [
      '#version 300 es',
      'precision highp float;',
      'precision highp int;',
      'precision highp sampler2D;',
      '#define varying in',
      '#define texture2D texture',
      '#define textureCube texture',
      '#define texture2DProj textureProj',
      'out highp vec4 pc_fragColor;',
      '#define gl_FragColor pc_fragColor',
      '#define gl_FragDepthEXT gl_FragDepth',
    ];
    if (defines) prefix.push(defines);
    for (const [name, decl] of BUILTIN_FRAGMENT_UNIFORMS) {
      if (!declares(fragmentSource, name)) prefix.push(decl);
    }
    fs = prefix.join('\n') + '\n' + fragmentSource;
  }

  return { vertexSource: vs, fragmentSource: fs };
}