# TURBO KART — Architecture Contract (v1)

A Mario Kart–style arcade racer built on Three.js. **Read this entire file before writing code.**
It defines module APIs, file ownership, and conventions. Sub-agents build in parallel against
this contract — **conform to it exactly. Do not modify files you do not own. Do not ask questions.**

## 0. Ground rules (apply to everyone)

- **Offline sandbox.** No network access. No npm installs. No external assets (no images, no audio files, no fonts). Everything procedural: geometry, canvas textures, WebAudio synthesis.
- **Three.js is vendored.** This environment cannot download `three`. A parallel team is writing
  `vendor/three/` — a Three.js-**compatible** module implementing exactly the API subset in §2.
  Game code imports it with the standard bare specifier: `import * as THREE from 'three';`
  (resolved in-browser by the import map in `index.html`, and in Node via `node_modules/three` → `vendor/three`).
  **Use ONLY the API listed in §2.** If you need something not listed, emulate it in your own module.
- **ES modules everywhere.** `"type": "module"`. No CommonJS, no bundler-only syntax.
- **No top-level DOM/WebGL access.** Modules must be importable in Node (for headless tests).
  Only create DOM/canvas/WebGL inside factory functions called at runtime.
- **Units & conventions.** Y is up. 1 unit = 1 meter. Right-handed. Kart ~1.6 m long, ~1 m wide.
  Speeds in m/s (top speed ~24–34). `dt` in seconds (clamped ≤ 0.05 by main loop). Angles in radians.
  Closed track loop direction = curve parameter order. Lateral: `+` is to the RIGHT of the curve tangent
  (right = tangent × up, normalized).
- **Colors are NOT color-managed.** Author colors exactly as they should appear on screen.
  Renderer does no tone mapping / no sRGB conversion by default.
- **File ownership is strict.** Only write files listed under your ownership in §1.
  If you believe another file must change, note it in your final report instead of editing it.
- **Quality bar ("AAA feel"):** polished visuals (gradients, emissive accents, shadows, fog, particles),
  snappy arcade feel (tuning numbers matter), juicy feedback (screen shake, sfx hooks, particle bursts),
  zero console errors, 60 fps target with a few hundred draw calls max. Prefer merged geometry for
  static world props. No stubs, no TODOs, no placeholder code — ship complete, working implementations.
- **Verification:** `node --check` every file you write. Write the tests assigned to you (§7).
  If a dependency module you need does not exist yet (parallel team), still write your code to the
  contract and verify with `node --check`; the orchestrator runs integration tests later.
- **Never** create/modify `index.html`, `src/main.js`, `src/core/events.js`, `src/core/input.js`,
  `package.json`, or `CONTRACT.md` — those are owned by the orchestrator and already exist.

## 1. File ownership map

| Owner | Files |
|---|---|
| **Orchestrator (done)** | `index.html`, `package.json`, `src/main.js`, `src/core/events.js`, `src/core/input.js`, `vendor/three/package.json`, `tests/` integration harness |
| **Agent A1 — engine math/geometry** | `vendor/three/three.module.js` (entry re-exports), `vendor/three/constants.js`, `vendor/three/math/**`, `vendor/three/curves/**`, `vendor/three/geometries/**`, `vendor/three/materials/**`, `vendor/three/textures/**`, `vendor/three/utils/**`, `tests/engine-math.test.mjs`, `tests/engine-geometry.test.mjs` |
| **Agent A2 — engine scene/renderer** | `vendor/three/core/**`, `vendor/three/renderer/**`, `tests/engine-renderer.test.mjs` |
| **Agent A3 — vehicles/race/AI** | `src/game/characters.js`, `src/game/kart.js`, `src/game/camera.js`, `src/game/race.js`, `src/game/ai.js`, `tests/race-sim.test.mjs` |
| **Agent A4 — world/tracks/items** | `src/game/track.js`, `src/game/tracks/sunset-speedway.js`, `src/game/tracks/coconut-lagoon.js`, `src/game/tracks/summit-peaks.js`, `src/game/tracks/index.js`, `src/game/environment.js`, `src/game/items.js`, `tests/track.test.mjs` |
| **Agent A5 — UI/audio/fx** | `src/fx/particles.js`, `src/ui/hud.js`, `src/ui/menus.js`, `src/ui/styles.css`, `src/audio/audio.js` |

`src/main.js` (orchestrator) already imports every module below with the exact APIs in §3–§6.
Your job: make the real implementations match.

## 2. The vendored Three.js API subset

Everything below must exist and behave like real Three.js. `import * as THREE from 'three'`.

### 2.1 Math (A1) — `vendor/three/math/*.js`

- **Vector2**: `set, copy, clone, add, sub, multiplyScalar, length, dot, lerp, equals, min, max`.
- **Vector3**: `set, setScalar, copy, clone, add, addScalar, addVectors, addScaledVector, sub, subVectors,
  multiply, multiplyScalar, negate, dot, cross, crossVectors, length, lengthSq, distanceTo, distanceToSquared,
  normalize, setLength, lerp, lerpVectors, equals, applyMatrix4, applyQuaternion, applyAxisAngle,
  setFromMatrixPosition, setFromSphericalCoords?, project(camera), unproject(camera), transformDirection,
  angleTo, min, max, clampLength, floor, ceil, round, isVector3`. All chainable where Three chains them.
  `project/unproject` use `camera.projectionMatrixInverse * camera.matrixWorldInverse` (renderer maintains them).
- **Color**: constructor accepts `0xRRGGBB`, `'#rrggbb'`, `'rgb(r,g,b)'`, or another Color.
  Methods: `set, setHex, setStyle, setHSL, getHSL, copy, clone, lerp, lerpHSL?, multiply, multiplyScalar,
  add, equals, getHex, r/g/b (0..1 floats), offsetHSL?`. Keep internal storage as plain r/g/b floats.
- **Euler**: `set(x,y,z,order='XYZ'), copy, clone, equals, setFromQuaternion(q, order), setFromRotationMatrix(m, order), fromArray?`. Default order `'XYZ'`; rotation of objects applies X then Y then Z in the standard Three way (for our use, mostly Y-then-X or Y-only — implement full XYZ and YXZ correctly; XYZ is what matters).
- **Quaternion**: `set, copy, clone, identity, setFromEuler, setFromAxisAngle, setFromRotationMatrix,
  setFromUnitVectors?, multiply, premultiply, multiplyQuaternions, slerp, slerpQuaternions?, invert, conjugate,
  normalize, angleTo?, equals, fromArray, toArray`.
- **Matrix3**: `set, identity, copy, getNormalMatrix(m4), invert, transpose`.
- **Matrix4**: `set, identity, copy, clone, identity?, makeRotationFromEuler, makeRotationFromAxisAngle?,
  makeRotationFromQuaternion, makeTranslation, makeScale, setPosition, multiply, multiplyMatrices, premultiply,
  compose(pos, quat, scale), decompose(pos, quat, scale), invert, makePerspective, makeOrthographic,
  lookAt(eye, target, up), extractRotation?, scale?, determinant?, elements (column-major Float32Array-like array of 16),
  transpose, fromArray, toArray, equals`. **Column-major**, exactly like Three (m[12..14] = translation).
- **MathUtils**: `clamp, lerp, degToRad, radToDeg, randFloat, randFloatSpread, euclideanModulo, smoothstep,
  smootherstep?, damp?(x, y, lambda, dt), generateUUID?`.
- **Sphere**: `{center: Vector3, radius, set, copy, clone, containsPoint?}`. **Box3**: `{min, max Vector3,
  set, copy, expandByPoint, getCenter, setFromObject?(optional), makeEmpty, isEmpty, union}`.
- **Spherical**: not required. **Frustum/Ray/Raycaster/Layers**: NOT required (do not implement).
- **Curve base + CatmullRomCurve3** (`vendor/three/curves/`): constructor
  `new THREE.CatmullRomCurve3(points, closed=false, curveType='centripetal', tension=0.5)`.
  Methods: `getPoint(t, target?)`, `getTangent(t, target?)`, `getLength()`, `getPointAt(u, target?)`
  (uniform arc-length), `getTangentAt(u, target?)`, `getTangentAt?`, `getPoints(n)`, `getLengths(divisions?)`,
  `updateArcLengths()`. Arc-length parameterization required (checkpoints/spawns placed by uniform u).
  Implement the standard Three arc-length mapping (200 divisions default).
- **Constants** (`vendor/three/constants.js`): `FrontSide=0, BackSide=1, DoubleSide=2`,
  `NearestFilter=1003, LinearFilter=1006, NearestMipmapLinearFilter=1005, LinearMipmapLinearFilter=1008`,
  `RepeatWrapping=1000, ClampToEdgeWrapping=1001, MirroredRepeatWrapping=1002`,
  `SRGBColorSpace='srgb', LinearSRGBColorSpace='srgb-linear', NoColorSpace=''`,
  `NoToneMapping=0, LinearToneMapping=1, ACESFilmicToneMapping=4`,
  `BasicShadowMap=0, PCFShadowMap=1, PCFSoftShadowMap=2, VSMShadowMap=3`,
  `NormalBlending=1, AdditiveBlending=2, MultiplyBlending=4, NoBlending=0`,
  `CullFaceBack=1? (internal)`, `UniformTypeFloat? (internal)`.

### 2.2 Geometries (A1) — `vendor/three/geometries/*.js`

- **BufferGeometry**: `setAttribute(name, attr)`, `getAttribute(name)`, `setIndex(array)`, `getIndex()`,
  `attributes`, `index`, `computeVertexNormals()`, `computeBoundingBox()`, `computeBoundingSphere()`,
  `boundingBox`, `boundingSphere`, `translate(x,y,z)`, `rotateX/rotateY/rotateZ(rad)`, `scale(x,y,z)`,
  `applyMatrix4(m)`, `dispose()`, `copy?`. Attributes are `{array: Float32Array, itemSize, count, needsUpdate}`.
  Standard attribute names: `'position'`(3), `'normal'`(3), `'uv'`(2), `'color'`(3).
- **BufferAttribute**: `new THREE.BufferAttribute(array, itemSize)` (+ `InterleavedBufferAttribute` not required).
- Built-ins (all extend BufferGeometry, positioned/normalized correctly, with UVs and normals):
  `BoxGeometry(w,h,d, ws?,hs?,ds?)`, `PlaneGeometry(w,h, ws?,hs?)` (faces +Z, centered),
  `SphereGeometry(radius, widthSeg=32, heightSeg=16, phiStart?, phiLength?, thetaStart?, thetaLength?)`,
  `CylinderGeometry(rTop, rBottom, height, radialSeg=32, heightSeg=1, openEnded=false)`,
  `ConeGeometry(radius, height, radialSeg, heightSeg?, openEnded?)`,
  `TorusGeometry(radius, tube, radialSeg=16, tubularSeg=48, arc=Math.PI*2)`,
  `RingGeometry(inner, outer, thetaSeg=32, phiSeg=1)`, `CircleGeometry(radius, segments=32)`,
  `TetrahedronGeometry(radius, detail=0)`, `OctahedronGeometry(radius, detail=0)`,
  `IcosahedronGeometry(radius, detail=0)`, `DodecahedronGeometry(radius, detail=0)`
  (polyhedra: project to radius, flat-ish normals ok; `detail` subdivides).
  `TubeGeometry(curve, tubularSegments=64, radius=1, radialSegments=8, closed=false)` — required
  (used for decor/arches). `LatheGeometry`/`ExtrudeGeometry`/`ShapeGeometry`: NOT required.
- **Utils**: `mergeGeometries(geometries, useGroups=false)` in `vendor/three/utils/BufferGeometryUtils.js`
  (also re-exported from entry). Must handle position/normal/uv/color attribute sets; merges index if all indexed.

### 2.3 Materials (A1) — `vendor/three/materials/*.js`

All extend a base `Material` with: `color` (Color), `transparent` (bool), `opacity` (1), `side`
(FrontSide default), `depthTest` (true), `depthWrite` (true), `visible` (true), `fog` (true),
`blending` (NormalBlending), `toneMapped` (true), `dispose()`, `clone()`, `needsUpdate`.

- **MeshBasicMaterial**: `{color, map, transparent, opacity, side, blending, depthWrite, fog, alphaTest?}` — unlit.
- **MeshLambertMaterial**: `{color, map, emissive (Color, default black), fog, side, transparent, opacity}` —
  diffuse Lambert + ambient/hemi + emissive.
- **MeshPhongMaterial**: `{color, map, emissive, specular (Color), shininess (30), flatShading (false),
  fog, side, transparent, opacity, emissiveIntensity? (1)}`.
- **MeshStandardMaterial**: `{color, map, roughness (1), metalness (0), emissive, emissiveIntensity,
  flatShading, fog, side, transparent, opacity}` — GGX PBR with the scene's lights (directional +
  ambient + hemisphere + point). May be implemented as an improved Lambert/Phong hybrid, but must
  respond to `roughness`/`metalness` plausibly (rough → matte, metal → dark tinted specular).
- **SpriteMaterial**: `{color, map, transparent, opacity, blending, depthWrite, fog, rotation? (0)}`.
- **ShaderMaterial**: `{vertexShader, fragmentShader, uniforms (plain object of
  `{value: ...}`), transparent, blending, depthWrite, depthTest, side, fog (default false),
  uniformsNeedUpdate?, vertexColors? (false), lights? (false — NOT supported; custom shaders get
  no light uniforms), defines?}`. Custom attributes (`color`, `uv`, `position`) bound automatically;
  custom uniforms via `uniforms` object (float, vec2/3/4, Color, Texture values).
- Textures: **Texture** `{image, wrapS, wrapT (ClampToEdgeWrapping), repeat (Vector2(1,1)), offset,
  center?, rotation?, flipY (true), minFilter (LinearMipmapLinearFilter), magFilter (LinearFilter),
  needsUpdate, colorSpace, anisotropy?, generateMipmaps (true), dispose()}`, **CanvasTexture**
  `(canvas)` (sets needsUpdate), **DataTexture** `(data, width, height)` (RGBA UnsignedByte).
  Filtering/wrapping: NEAREST/LINEAR only for mag; mipmaps optional (renderer may skip mipmap
  generation for non-power-of-2 — use ClampToEdge + Linear for safety).

### 2.4 Core scene graph (A2) — `vendor/three/core/*.js`

- **Object3D**: `position` (Vector3), `rotation` (Euler, synced with quaternion), `quaternion`,
  `scale` (Vector3(1,1,1)), `matrix`, `matrixWorld`, `matrixAutoUpdate` (true), `up` (Vector3(0,1,0)),
  `add(...objs)`, `remove(obj)`, `removeFromParent()`, `traverse(cb)`, `traverseVisible(cb)`,
  `visible` (true), `parent`, `children`, `name` (''), `userData` ({}), `renderOrder` (0),
  `castShadow` (false), `receiveShadow` (false), `lookAt(x,y,z | Vector3)`,
  `getWorldPosition(target)`, `getWorldQuaternion(target)`, `getWorldScale(target)`,
  `localToWorld(v)`, `worldToLocal(v)`, `updateMatrix()`, `updateMatrixWorld(force?)`,
  `rotateOnWorldAxis?` (optional). Rotation↔quaternion must stay in sync (setting `rotation.y`
  updates quaternion and vice versa).
- **Group** extends Object3D.
- **Mesh** extends Object3D: `new THREE.Mesh(geometry, material)` — `geometry`, `material` (or array — NOT supported; single material only).
- **Sprite** extends Object3D: `new THREE.Sprite(material)` — always faces camera; `center` (Vector2(0.5,0.5));
  scale determines size; rendered in transparent pass.
- **Scene** extends Object3D: `background` (Color | Texture | null), `fog` (Fog | FogExp2 | null),
  `overrideMaterial?` (not required).
- **Fog**: `new THREE.Fog(color, near, far)`; **FogExp2**: `new THREE.FogExp2(color, density)`.
- **PerspectiveCamera** extends Object3D: `new THREE.PerspectiveCamera(fovDeg, aspect, near, far)`,
  `updateProjectionMatrix()`, `projectionMatrix`, `projectionMatrixInverse`, `matrixWorldInverse`,
  `fov, aspect, near, far, zoom (1), filmGauge? (not required)`. Renderer maintains `matrixWorldInverse`.
- **OrthographicCamera**: not required.
- **Lights**: `AmbientLight(color, intensity=1)`, `HemisphereLight(skyColor, groundColor, intensity=1)`,
  `DirectionalLight(color, intensity=1)` with `.position`, `.target` (Object3D at origin — must be
  added to scene to move target; simpler: target defaults to a light-owned Object3D at origin and
  light direction = position→targetWorld), `.castShadow`, `.shadow` =
  `{mapSize: Vector2(512,512), camera: {left:-5,right:5,top:5,bottom:-5,near:0.5,far:500,
  updateProjectionMatrix()}, bias: 0, normalBias: 0, radius: 1, needsUpdate?}`.
  `PointLight(color, intensity=1, distance=0, decay=2)` — no shadows. `SpotLight`: not required.
  Light `intensity` semantics: multiplicative on contribution (physically-ish: directional ~π scaling
  is fine as long as intensity 1 + ambient 0.3 looks good; document your choice in code).
- **Clock**: `new THREE.Clock(autoStart=true)` — `start()`, `stop()`, `getDelta()`, `getElapsedTime()`,
  `running`, `autoStart`.
- **EventDispatcher**: not required (game has its own bus).

### 2.5 Renderer (A2) — `vendor/three/renderer/*.js`

- **WebGLRenderer**: `new THREE.WebGLRenderer({canvas, antialias=true, alpha=false, powerPreference='high-performance'})`.
  - `setSize(w, h)`, `setSize?`, `setPixelRatio(r)`, `getSize(target)`, `domElement` (the canvas),
    `render(scene, camera)`, `setClearColor?` (via scene.background), `clear?`,
    `shadowMap` = `{enabled:false, type:PCFShadowMap, needsUpdate?}`,
    `outputColorSpace` (default SRGBColorSpace, treated as pass-through per §0),
    `toneMapping` (default NoToneMapping), `toneMappingExposure` (1),
    `autoClear` (true), `sortObjects` (true), `info` = `{render: {calls, triangles}, memory?}`,
    `dispose()`, `getContext()`, `setAnimationLoop(fn|null)` (fn receives time ms; used by nobody — main
    runs its own rAF; but implement it anyway), ` xr?` not required.
  - Throws `Error('WebGL2 not supported')` if `canvas.getContext('webgl2')` fails.
  - **Pipeline**: WebGL2 + GLSL ES 3.00 (`#version 300 es`). Program cache keyed by
    (materialType, defines: fog, flatShading, map?, vertexColors?, shadows?, skinning n/a).
    Uniforms: modelMatrix, modelViewMatrix? (compute in shader or JS — your choice), normalMatrix (Matrix3),
    projectionMatrix, viewMatrix, cameraPosition, lights (up to 4 directional? support N: pack arrays —
    support up to 8 directional + 8 point + ambient + hemi; realistic scenes need ≤2 dir, ≤4 point),
    fogColor/fogNear/fogFar or fogDensity, map + repeat/offset, material params.
  - **Passes**: 1) shadow pass for each shadow-casting directional light (depth to shadow map texture,
    ortho from `shadow.camera`), 2) opaque pass (front-to-back optional), 3) transparent pass sorted
    back-to-front by view-space depth (sprites included, billboarded in vertex shader or CPU),
    4) background: if `scene.background` is Color → clear color; if Texture → skip (sky dome mesh used instead).
  - **Lighting models**: Basic (unlit), Lambert, Phong (Blinn-Phong), Standard (GGX). All support:
    ambient, hemisphere, directional (with optional PCF shadows — 3x3 taps using `shadow.radius`),
    point lights (no shadows). `flatShading` → derivatives-based normals (`dFdx/dFdy` in GLSL 300) or
    precomputed face normals — derivatives are fine.
  - **Shadows**: receiveShadow objects sample the directional light's depth map in world space with
    bias/normalBias; `PCFSoftShadowMap` = 3x3 PCF, `PCFShadowMap` = 1 tap + radius blur approx,
    `BasicShadowMap` = 1 tap. Shadow map size from `light.shadow.mapSize` (render targets created lazily,
    recreated if mapSize changes).
  - **Frustum culling**: optional (scene is small). `visible=false` objects and invisible parents skipped.
  - **Alpha**: `transparent` materials blend (NormalBlending or AdditiveBlending), `depthWrite` respected.
    `alphaTest` optional. Sprites: additive/normal blending, `sizeAttenuation` assumed true.
  - **Resize**: `setSize` resizes canvas drawing buffer (with pixel ratio) and viewport.
  - Mock-GL test (§7) must pass: renderer + scene + camera + meshes render without exceptions using a
    stubbed WebGL2 context.
- **WebGLRenderTarget**: not required. **AudioLoader/TextureLoader/FileLoader**: not required (no network).

### 2.6 Entry module

`vendor/three/three.module.js` (A1) re-exports everything from the submodules above, including A2's
files: `export * from './core/index.js'; export * from './renderer/index.js';`.
**A2 must provide `vendor/three/core/index.js` and `vendor/three/renderer/index.js`** re-exporting
their contents. A1 imports only those two index files (A2 builds in parallel — write the import even
if the files don't exist yet; A1's own tests must import submodule files DIRECTLY, never the entry).

### 2.7 Canonical file layout inside `vendor/three/` (one class per file, PascalCase)

A1 owns: `constants.js`, `three.module.js`, `math/Vector2.js`, `math/Vector3.js`, `math/Color.js`,
`math/Euler.js`, `math/Quaternion.js`, `math/Matrix3.js`, `math/Matrix4.js`, `math/MathUtils.js`,
`math/Sphere.js`, `math/Box3.js`, `curves/Curve.js`, `curves/CatmullRomCurve3.js`,
`geometries/BufferGeometry.js`, `geometries/BufferAttribute.js`,
`geometries/BoxGeometry.js`, `geometries/PlaneGeometry.js`, `geometries/SphereGeometry.js`,
`geometries/CylinderGeometry.js`, `geometries/ConeGeometry.js`, `geometries/TorusGeometry.js`,
`geometries/RingGeometry.js`, `geometries/CircleGeometry.js`, `geometries/PolyhedronGeometry.js`,
`geometries/TetrahedronGeometry.js`, `geometries/OctahedronGeometry.js`,
`geometries/IcosahedronGeometry.js`, `geometries/DodecahedronGeometry.js`, `geometries/TubeGeometry.js`,
`materials/Material.js`, `materials/MeshBasicMaterial.js`, `materials/MeshLambertMaterial.js`,
`materials/MeshPhongMaterial.js`, `materials/MeshStandardMaterial.js`, `materials/SpriteMaterial.js`,
`materials/ShaderMaterial.js`, `textures/Texture.js`, `textures/CanvasTexture.js`,
`textures/DataTexture.js`, `utils/BufferGeometryUtils.js`.
A2 owns: everything under `core/` (e.g. `core/Object3D.js`, `core/Group.js`, `core/Mesh.js`,
`core/Sprite.js`, `core/Scene.js`, `core/Fog.js`, `core/FogExp2.js`, `core/PerspectiveCamera.js`,
`core/AmbientLight.js`, `core/HemisphereLight.js`, `core/DirectionalLight.js`, `core/PointLight.js`,
`core/Light.js`, `core/LightShadow.js`, `core/Clock.js`, `core/index.js`) and everything under
`renderer/` (WebGLRenderer, shader sources, shadow pass, program cache, mock-GL helpers — A2's choice).
Cross-imports between A1 and A2 files use these exact paths (e.g. renderer imports
`../math/Matrix4.js`; core imports `../math/Euler.js`).

## 3. Orchestrator-provided modules (already written — import, don't modify)

### 3.1 `src/core/events.js`
```js
import { events } from '../core/events.js';
events.on(name, fn) // -> unsubscribe fn
events.emit(name, data)
```
All event names/payloads are in §8.

### 3.2 `src/core/input.js`
```js
import { Input } from './core/input.js';
const input = new Input();
input.update();               // once per frame, before reads
input.state;                  // {steer:-1..1, throttle:0..1, brake:0..1, drift:bool, item:bool}
input.pressed('confirm');     // edge-triggered: 'steerLeft'|'steerRight'|'throttle'|'brake'|
                              // 'drift'|'item'|'pause'|'confirm'|'back'|'reset'|'mute'
input.anyInputSeen;           // bool — first user gesture (for audio unlock)
```

## 4. Vehicles & race (Agent A3)

### 4.1 `src/game/characters.js`
```js
export const CHARACTERS = [ /* exactly 6 */ {
  id: 'ruby', name: 'Ruby', color: 0xe63946, accent: 0xffd166,
  stats: { speed: 7, accel: 6, handling: 6, weight: 5 }  // 1..10 integers
}, ... ];
export function characterById(id) { ... }
```
Archetypes: balanced, speedster, accelerato, handler, lightweight, cruiser. Fun original names
(no Nintendo trademarks). Colors vivid and distinct.

### 4.2 `src/game/kart.js`
```js
export function createKart({ character, isPlayer = false, name }) -> Kart
```
Kart public surface (main/race/ai/items rely on these EXACTLY):
```
.group: THREE.Group        // root; position/quaternion set by physics; visual child meshes inside
.position: Vector3         // getter -> group.position (live reference)
.quaternion: Quaternion    // getter -> group.quaternion
.velocity: Vector3         // world velocity (read-only view)
.speed: number             // signed forward speed m/s (negative = reversing; max reverse ~ -9)
.yaw: number               // radians, updated each frame
.airborne: boolean
.drifting: boolean
.driftCharge: number       // seconds of charge accumulated
.driftTier: 0..3           // mini-turbo tier from charge
.boosting: boolean
.boostTimer: number
.item: string|null         // held item id ('mushroom'|'shell-green'|'shell-red'|'banana'|'star'|'lightning')
.setCharacter? no — character is fixed at construction

update(dt, input, surface) // input: {steer, throttle, brake, drift}; surface: from track.surfaceAt()
respawn(position, quaternion)   // hard reset (zero velocity, keep lap state — race handles laps)
setItem(item)                    // set/clear held item (null clears)
spinOut(duration = 1.4)          // lose control, spin visually, cut speed ~60%
addBoost(speedMul, duration)     // multiplicative top-speed & accel boost (stacking: latest wins)
setInvincible(seconds)
isInvincible(): boolean
setShrunk(shrunk)                // scale 0.55 visual + reduced top speed (lightning victim)
isShrunk: boolean
```
Physics requirements (tune to feel; these are targets, not gospel):
- Top speed base ~26 m/s × character speed factor × surface.maxSpeedMul × boost × shrunk factor.
- Accel ~12–16 m/s², braking ~28, natural drag; reverse top ~-9 m/s.
- Steering: turn rate peaks mid-speed (~0.5 at low/mid, ~0.32 at top speed), zero when |speed|<0.5.
- **Hop & drift**: press `drift` while moving ≥ 8 m/s and steering → hop (0.25 s, small y bump,
  emit `kart:hop`), then while `drift` held: locked drift turn (±1 dir from steer at entry, adjustable
  inward), `driftCharge` accumulates ∝ |steer|·speed; tiers at charge ≥ 1.1 / 2.3 / 3.8 →
  emit `kart:drift-tier {tier}` each time (spark color changes: white→blue→orange).
  Release drift → if tier ≥ 1 emit `kart:mini-turbo {tier}` and addBoost(1.32/1.55/1.85, 0.7/1.1/1.5).
- Off-road (`surface.grip < 1`): reduced steering authority, maxSpeedMul applied, slight slide
  (velocity lags heading), dust particles requested via event `kart:offroad {speed}` (main wires FX).
- Water (`surface.type === 'water'`): strong drag, kart sinks visually (y -= dt), after 0.8 s submerged
  emit `kart:water {kart}` once (main respawns it). Do NOT respawn inside kart.js.
- Airborne: when groundY drops away > 0.35 m below wheels (ramps/crests) → airborne; gravity −26 m/s²;
  no steering authority while airborne (reduced yaw); on land emit `kart:land {impact}` (impact = fall speed).
- Boost pads / items call `addBoost` externally — kart just honors `boosting`.
- Spin-out: control locked, yaw spins ~3 revs over duration, speed ×0.4 immediately, emit `kart:spinout`.
- Visual: stylized kart built from primitives — rounded body (Box/cylinder mix), chassis, 4 wheels
  (cylinders, spin with speed, front wheels steer visually), driver (sphere head + capsule/box body +
  hat/helmet in character accent color), exhaust pipes. Cast shadows. Wheels/body parented to `.group`.
  Add subtle body roll on steering and pitch on accel/brake (juice!). Boost: flame sprites behind +
  FOV handled by camera module. Star/invincible: rapid hue-cycling tint on body material
  (keep material refs; `setTint`-style internal). Shrunk: scale group visual child to 0.55.
- Emit via the global events bus (`import { events } from '../core/events.js'`).

### 4.3 `src/game/camera.js`
```js
export function createChaseCamera(camera) -> {
  setMode(mode, kart)   // 'countdown' | 'race' | 'finish'
  update(dt, kart, opts = { speed01: 0..1, boosting: bool, airborne: bool })
  shake(magnitude, duration)   // additive screen shake
  snapTo(kart)                 // hard set behind kart (no lerp)
  dispose()
}
```
- `race` mode: chase cam ~6.5 m behind, ~2.8 m up, look-ahead toward velocity/steer, smooth damping
  (position lerp ~8/s, rotation slerp), FOV 68 base → up to +10 with boost (lerp), slight roll into
  corners, shake on land/hits (main triggers `shake()` on events or you may listen to bus directly —
  your choice, but `shake()` API must exist).
- `countdown` mode: cinematic slow orbit around the kart/grid, ~1 rev per 8 s at radius ~9 m.
- `finish` mode: slow orbit around player kart at radius ~7 m, gentle bob.
- Never clip below ground (clamp y ≥ 0.6).

### 4.4 `src/game/race.js`
```js
export function createRace({ track, karts, laps = 3 }) -> Race
```
```
.start()                    // begin: state 'grid' -> 'countdown' (3..2..1..GO over ~3.2 s)
.update(dt)                 // countdown timing, progress, places, laps, finishes
.state: 'grid'|'countdown'|'racing'|'finished'
.raceTime: number           // seconds since GO
.canDrive: boolean          // false until GO
.standings: Kart[]          // sorted 1st..Nth (current)
.lapOf(kart): number        // 1-based
.progress(kart): number     // lap + 0..1 fraction (monotonic-ish; for sorting/minimap/AI)
.placeOf(kart): number      // 1-based
.finishOrder: Array<{kart, time, bestLap, laps}>  // filled as karts finish (player included)
.playerFinished: boolean
.reset()                    // back to grid, clear times/laps
```
- Progress via `track.project(kart.position)` each frame; validate lap by crossing checkpoints in
  order (track.checkpoints, ~16 gates): kart must hit checkpoint i before i+1 (within lateral bounds
  of the road + margin, or just require monotonic t-advance through gate windows — your robust choice;
  anti-cheese: reversing over the line must not decrement lap).
- Places: sort by (finished? finishTime asc first) then lap desc, progress desc.
  Emit `race:place {kart, place, prevPlace}` on change.
- Lap complete: emit `race:lap {kart, lap}` (lap = new current lap, 1-based; record lap times,
  bestLap). Final lap completion → finish entry, emit `kart:finish {kart, place, time}`;
  when ALL karts finished OR (player finished AND 6 s elapsed) → state 'finished', emit
  `race:finish {order}` (full standings with times).
- Countdown: emit `race:countdown {n}` for n=3,2,1 then `race:go`; `canDrive` flips at GO.
- Wrong-way: if kart's velocity·tangent < −2 m/s for > 1.2 s → emit `race:wrongway {kart, on:true}`
  (and `{on:false}` when cleared). Only track the player for this event? Emit for all; HUD shows player's.
- AI karts are driven externally (ai.js produces inputs); race.js is input-agnostic.

### 4.5 `src/game/ai.js`
```js
export function createAI({ kart, track, race, skill = 0.7, lane = 0 }) -> {
  update(dt): {steer, throttle, brake, drift, useItem},  // useItem = edge bool
  setTargetLane?(lane), dispose?()
}
```
- Waypoint following: look ahead on `track.curve` at `u = currentT + lookahead`
  (lookahead ∝ speed, ~0.012–0.03), target point = curve point + lane offset (lateral ∈ [-0.6, 0.6]×width/2,
  per-AI constant + slow sine wander), steer via angle error (PD controller).
- Cornering: estimate curvature from upcoming tangents; brake if predicted speed > corner speed
  (skill-scaled); drift on sustained sharp corners (release → mini-turbo like a player).
- Skill 0..1 scales: top-speed factor (rubber-banding: karts far behind player get up to +12%,
  far ahead get −8% — read `race.placeOf`/`race.progress`), corner precision, mistake chance
  (rare small steer noise), item usage intelligence.
- Item use: if `kart.item`: mushroom → use on straight (|curvature| low) or when behind someone;
  shells → use when a target kart is within ~60 m ahead and roughly aligned (red shell prefers
  nearest kart ahead; green shell straight ahead); banana → drop when a chaser is within ~12 m behind;
  star/lightning → use immediately with small delay randomness. Report `useItem: true` on the frame
  it decides (main calls items.useItem).
- Stuck recovery: if |speed| < 1.5 and not airborne for > 2.5 s (or off-track > 4 s) → request
  respawn via event `ai:stuck {kart}` (main respawns using track.respawnPoint) — do NOT call
  kart.respawn directly... actually direct is fine too: `kart.respawn(track.respawnPoint(pos))`.
  Choose one and document; main must not double-handle. (Contract: ai.js respawns directly.)
- Difficulty presets exported: `export const DIFFICULTY = { easy: {skill:[0.35,0.55],...}, normal: {...}, hard: {...} }`
  used by menus → main creates 7 AI karts with skills sampled from the chosen band + lanes spread.

## 5. World (Agent A4)

### 5.1 `src/game/track.js`
```js
export function createTrack(def) -> Track   // def shape in §5.2
```
```
.group: THREE.Group          // all track meshes (road, curbs, gantry, pads visuals, scenery is separate)
.curve: THREE.CatmullRomCurve3   // closed, from def.points (centripetal)
.length: number              // curve length m
.width: number
.boundingRadius: number      // max distance from curve centroid (for shadow camera / fog)
.checkpoints: Array<{position: Vector3, tangent: Vector3, t: number}>   // 16, evenly spaced u
.spawnPoints: Array<{position: Vector3, quaternion: Quaternion}>        // 8, grid: 2 cols × 4 rows,
                                                                       // ~2.2 m apart, BEFORE start line
.itemBoxSpots: Array<{position: Vector3}>
.boostPads: Array<{position: Vector3, yaw: number, size: {w: number, l: number}}>
.project(pos): {t, lateral, groundY, dist}
   // t: 0..1 arc-length param of nearest point; lateral: signed m (+right); groundY: surface height;
   // dist: horizontal distance to centerline. Search must be fast: precompute sampled polyline
   // (e.g., 600 samples) + local refinement; O(samples/8) with spatial bucketing or coarse-to-fine.
.surfaceAt(pos): {type: 'road'|'grass'|'sand'|'snow'|'water', grip: 0..1, maxSpeedMul, groundY}
   // road: |lateral| <= width/2 (and not a water zone override) → grip 1, maxSpeedMul 1, groundY = curve y
   // shoulder: width/2 < |lateral| <= width/2 + 7 → theme ground (grass/sand/snow), grip ~0.55, mul ~0.62
   // beyond shoulder: still shoulder type (kart is effectively off-map only if |lateral| > 60 → main
   //    will respawn via 'kart:offtrack'? — no: keep shoulder everywhere; tracks are bounded by design)
   // water zones (def.waterZones): override to {type:'water', grip:0.2, maxSpeedMul:0.35, groundY: zoneY}
   //    where zoneY = def.waterLevel ?? (curve y at t0) − 0.35
.respawnPoint(pos): {position, quaternion}   // nearest curve point, pulled 1.5 m toward centerline,
                                             // yaw aligned with tangent, y = groundY + 0.05
.minimap: {points: Array<[x, z]>, bounds: {minX, maxX, minZ, maxZ}}   // ~120 downsampled centerline pts
.update(dt, elapsed)   // animate boost-pad glow, water shimmer (uv offset), flag sway etc.
.dispose()             // dispose geometries/materials/textures it created
```
Road mesh: ribbon built from curve samples (every ~2 m): vertices at ±width/2 with curve y + 0.02,
UVs (u across, v along for stripe textures), normals up-ish (compute from ribbon), dark asphalt canvas
texture with subtle noise + center dashes? (theme-specific: sunset=warm asphalt w/ orange curb stripes,
lagoon=sandy path w/ white curb, peaks=stone w/ red-white curbs on hairpins). Curb strips along both
edges (alternating colored quads, slightly raised). Start/finish: checkered line texture across road at
t=0 + gantry arch (torus/box) with banner canvas texture (track name). Boost pads: emissive chevron
planes (canvas texture, animated via update()). Item box spots: NO meshes here (items.js owns them) —
just positions. Also: subtle emissive edge lines for night-ish readability? Optional.
Performance: merge static ribbon/curb geometry; ≤ ~30 meshes for the whole track.

### 5.2 Track definitions — `src/game/tracks/*.js` + `index.js`
```js
export default {
  id: 'sunset-speedway', name: 'Sunset Speedway', tagline: 'Warm winds, fast laps',
  theme: 'sunset',            // 'sunset' | 'lagoon' | 'peaks'
  laps: 3, difficulty: 1,     // 1..3 (menus show stars)
  width: 14,                  // road width m (12..18)
  points: [[x,y,z], ...],     // 24..48 control points, CLOSED loop (no repeat of first),
                              // y = elevation (0..25), designed for flow: mix of fast sweepers,
                              // hairpins, chicanes; length target 900..1400 m; NO self-intersections,
                              // min corner radius sane for 30 m/s; gentle elevation changes.
  itemBoxRows: [ {t: 0.12, count: 5, spread: 9}, ... ],   // 3..5 rows; spread = total lateral m
  boostPads: [ {t: 0.3, lateral: 0}, ... ],               // 2..5 pads, lateral offset m
  waterZones: [ {t0: 0.4, t1: 0.46, side: 'right'|'left'|'both', depth?: number} ],  // lagoon only
  waterLevel?: number,
  killY?: number              // below this → treat as water/respawn (peaks: off-cliff) — default: none
}
```
`tracks/index.js`: `export { default as TRACKS } from './all'`? No — simplest:
```js
import sunset from './sunset-speedway.js'; import lagoon from './coconut-lagoon.js'; import peaks from './summit-peaks.js';
export const TRACKS = [sunset, lagoon, peaks];
```
Track design notes: **Sunset Speedway** — flowing oval-ish with 2 hairpins + long back straight,
rolling hills, warm. **Coconut Lagoon** — coastal, 1–2 water zones hugging the inside of corners
(falling in = splash + respawn), sand shoulders, elevation near sea level. **Summit Peaks** — narrow
(12 m), mountain switchbacks, big elevation (0..22 m), snow shoulders, optional `killY` on a cliff
section → respawn. Each must be fun: racing line matters, at least one drift-heavy section, at least
one jump-crest (fast over a rise → brief airborne).

### 5.3 `src/game/environment.js`
```js
export function buildEnvironment(scene, track) -> {
  group: THREE.Group,          // sky dome, clouds, decor, lights added to scene by THIS function
  sun: THREE.DirectionalLight, // shadow-casting; you configure shadow camera from track.boundingRadius
  hemi: THREE.HemisphereLight,
  update(dt, elapsed),
  dispose()
}
```
- Adds lights + sky + fog + decor DIRECTLY to `scene` (main calls it once per race; call dispose on teardown).
- Sky: large inverted sphere (radius ~900, BackSide) with vertical gradient (ShaderMaterial or
  vertex-colors): sunset = peach→violet→deep blue; lagoon = cyan→pale horizon; peaks = crisp blue→white.
  Sun disc sprite + a few cloud puffs (merged spheres, flat-shaded white, slow drift in update()).
- Fog: `scene.fog = new THREE.Fog(horizonColor, 120, 550)` themed; background handled by sky dome
  (scene.background = matching Color as fallback).
- Lights: hemisphere (sky/ground themed, ~0.55) + directional sun (~1.6 warm/cool themed),
  `castShadow`, `shadow.mapSize 2048`, ortho shadow camera sized to `track.boundingRadius + 20`,
  `bias -0.0005, normalBias 0.02`, position sun high-angle; keep sun fixed relative to track center
  (no infinite scrolling needed — tracks are ≤ 400 m across).
- Theme decor along/around track (merged geometry per material, ≤ ~40 meshes total):
  sunset: cacti/rock formations, colored canyon mesas in distance, string flags near start;
  lagoon: palm trees (cone/cylinder trunk + frond planes), beach umbrellas, starfish? rocks, dock planks;
  peaks: pine trees (cones), snow rocks, wooden fence posts along outer edges of some corners,
  distant white-capped mountains (large cones, flat-shaded).
  Place decor by sampling curve + lateral offsets (avoid road ±(width/2+2 .. width/2+30)), deterministic
  seeded random (implement a tiny mulberry32 — no Math.random for layout so tracks look the same each load).
- Water planes for lagoon zones (translucent blue, animated uv/normal shimmer in update()).

### 5.4 `src/game/items.js`
```js
export function createItemSystem({ track, karts, getPlace }) -> {
  group: THREE.Group,     // box meshes + projectile meshes
  update(dt),
  useItem(kart): boolean, // true if an item was consumed; handles effects/projectiles
  reset(),
  dispose()
}
```
- `getPlace(kart): number` (1-based) provided by main (from race).
- Item boxes: at `track.itemBoxSpots` — floating spinning octahedron (emissive, translucent rainbow
  hue cycle via `material.color.setHSL`), bob animation; pickup radius 1.7 m → kart enters 0.7 s
  "roulette" (spin icon in HUD via event) then receives item; box respawns after 4 s (shrink/grow).
  Emit `item:pickup {kart, item}`, `item:roulette {kart, start:true}` / `{kart, spin: n}` (n ticks —
  HUD animates), then `item:granted {kart, item}`.
- Item weights by place (1st→8th): banana & green shell dominate early; mushroom/star/lightning/red
  shell dominate late. Table-driven; last place should get star/lightning ~25% combined.
- Items: `mushroom` (addBoost(1.5, 1.6) + sfx hook event `item:used {kart, item}`),
  `shell-green` (projectile: straight ahead 55 m/s, lifetime 3 s, bounces off nothing — dies at
  45 m or on hit; hit radius 1.3 m), `shell-red` (homing: steers toward nearest kart AHEAD of owner
  within 90 m & ±40° cone, 48 m/s, turn rate 2.6 rad/s, lifetime 6 s, ignores owner 1 s),
  `banana` (dropped 2.5 m behind owner, stationary, lifetime 45 s, hit radius 1.1 m),
  `star` (kart.setInvincible(7) + addBoost(1.35, 7); invincible karts spin out shell/star carriers on
  contact: if a kart with active star touches another kart (radius 1.6 m) → victim.spinOut(1.6)),
  `lightning` (every OTHER kart: spinOut(1.2) + setShrunk(true) for 5 s (timer managed here: after 5 s
  setShrunk(false)); screen flash event `item:lightning-flash {}`).
- Projectile-kart collisions: `victim.spinOut(1.5)` unless `victim.isInvincible()`; emit
  `item:hit {victim, by, item}` (main → sfx/particles/shake). Projectiles removed on hit.
  Bananas/shells hit their owner after the ignore window. Shrunk karts are smaller hit radius (0.8).
- Projectile visuals: green shell = sphere-ish (flattened sphere, green emissive stripe), red shell =
  red with white stripe, banana = yellow curved (torus arc or custom), all spin; trails via event
  `item:trail {pos, color}` (main wires particles) or emit `fx:request` — choose: emit
  `item:trail {position: Vector3, color: number}` once per 0.05 s per projectile.
- `reset()` clears projectiles/boxes (used on race restart).

## 6. Presentation (Agent A5)

### 6.1 `src/fx/particles.js`
```js
export function createParticles(scene) -> {
  update(dt),
  dust(position, velocity?),        // off-road / landing brown puffs (soft quads, normal blending)
  sparks(position, color, count, spread?),  // drift mini-turbo sparks (additive, small, fast, gravity)
  boost(position, direction),       // boost flame burst (additive orange/blue)
  splash(position),                 // water splash (white/blue quads up + droplets)
  hit(position, color?),            // impact starburst (additive)
  confetti(position, count?),       // finish celebration (colored quads, gravity, flutter)
  setQuality(0|1|2),                // scales pool sizes / disable on 0
  dispose()
}
```
- Pooled: preallocate ~500 small PlaneGeometry quads (single shared geometry, per-particle Mesh with
  cloned?? NO — use one MeshBasicMaterial per color bucket? Simplest performant approach: one
  InstancedMesh? — NOT in the API subset. Use a pool of Meshes sharing 2–3 materials (additive white
  tinted per-emission via material clones limited to ~24, or per-particle material clones with a free
  list). Your call, but must stay ≤ ~600 meshes total and avoid per-frame allocations.
  Billboard: quads face camera (set quaternion from camera each frame — particles.update needs camera;
  signature is update(dt) only → store camera ref via optional second arg? Contract FIX:
  `update(dt, camera)` — main passes camera. (Updated signature — use this.)
- Emissions are instant bursts (no continuous emitters needed except none). Each particle: pos, vel,
  life, size curve, color, blending, gravity flag, fade (opacity via material per-particle clone OR
  scale-to-zero — scale-to-zero avoids material clones; prefer scale+color via vertexColors? Keep it
  simple: per-particle material clones from a small pool, opacity fade).
- Quality 2 = full (500), 1 = half, 0 = off (no-ops).

### 6.2 `src/ui/hud.js`
```js
export function createHUD() -> {
  element: HTMLElement,     // appended to #ui-root by main; position:fixed full-screen, pointer-events none
  update(frame),            // called every frame while racing (shape in §6.2.1) — DOM updates must be
                            // cheap: cache nodes, only touch textContent/style when values change
  setMinimapTrack(track),   // store track.minimap for drawing
  showCountdown(n),         // big 3/2/1 with punch animation
  hideCountdown(),
  showGo(),                 // "GO!" flash
  showWrongWay(on),
  showItemFlash(color?),    // lightning white flash overlay
  showFinishBanner(text),   // e.g. "FINISH!" / "1st Place!"
  hide(),                   // hide everything (menus)
  dispose()
}
```
#### 6.2.1 `frame` object (main builds it each frame)
```js
{
  speed, maxSpeed,            // m/s and display max (~40)
  lap, laps,                  // 1-based current lap, total
  place, racers,              // player place, total karts
  time,                       // race seconds
  item,                       // held item id or null
  roulette,                   // null | {spin: n} while rolling
  driftCharge, driftTier,     // 0..3
  boosting, airborne,
  standings: Array<{name, color, isPlayer, place, lap, progress, finished, time}>,  // sorted
  karts: Array<{x, z, color, isPlayer, place}>,   // world x/z for minimap
  wrongWay: boolean
}
```
- Layout (Mario Kart–inspired, original styling): bottom-right circular/arc speedometer (canvas or
  SVG arc — needle + digital km/h? show m/s×3.6 as "km/h"), bottom-left item slot (rounded square,
  emoji icon per item: mushroom 🍄, green shell 🐢, red shell 🔴, banana 🍌, star ⭐, lightning ⚡;
  roulette = spinning ❓), top-left lap counter "LAP 2/3" + race time, top-right place "3rd/8" with
  color flash on change, top-center wrong-way warning, minimap top-center-right? — place minimap
  BOTTOM-LEFT above item? MK places minimap top-right area; choose: minimap top-right (canvas 190×190,
  track outline polyline from minimap.points scaled to bounds, kart dots, player dot bigger + white
  ring), standings list: compact 8-row strip on the left edge (place, color chip, name) — only when
  space allows (always show; small). Drift charge indicator: subtle arc around speedometer filling
  with tier color (white/blue/orange) + mini-turbo flash on release (listen to bus event
  `kart:mini-turbo`). Boost: speedometer glows. All styling in `src/ui/styles.css` (you own it),
  system font stack, glassmorphism (backdrop-filter blur, translucent dark panels, rounded, bold
  italic numerals), responsive-ish (works 1280×720+; scale with vmin where easy).
- Countdown/GO/wrong-way/finish overlays: centered, big, animated (CSS keyframes in styles.css).

### 6.3 `src/ui/menus.js`
```js
export function createMenus({ audio, callbacks }) -> {
  element,                    // full-screen overlay div appended to #ui-root
  show(screen, data?),        // 'title' | 'trackSelect' | 'charSelect' | 'pause' | 'results' | 'loading'
  hide(),
  current: string|null
}
```
`callbacks`: `{ onStartRace(config), onResume(), onRestart(), onQuitToTitle() }`,
`config = { trackId, characterId, laps, difficulty }` (difficulty: 'easy'|'normal'|'hard').
`audio`: the audio module instance (§6.4) — call `audio.sfx('menu-move'|'menu-select'|'menu-back')`.
- **title**: game logo "TURBO KART" (big styled text w/ gradient + shadow, animated shine), subtitle
  "a Three.js Mario Kart clone", animated CSS background (gradient + floating shapes), "Press Enter
  or Click to Start" pulsing; version tag. Enter/click → trackSelect.
- **trackSelect**: 3 cards (name, tagline, difficulty stars ★, theme-colored gradient art via CSS,
  small SVG/CSS track shape hint?), laps selector (3/5/8), difficulty selector (Easy/Normal/Hard),
  keyboard (←→ Enter) + mouse; selected card glow. Continue → charSelect.
- **charSelect**: 6 character cards (color swatch kart icon, name, stat bars speed/accel/handling/
  weight 1..10), ←→/mouse, Enter → callbacks.onStartRace({trackId, characterId, laps, difficulty}).
  Backspace/X → trackSelect.
- **pause**: "PAUSED", Resume / Restart / Quit to Title buttons (↑↓ + Enter, mouse), controls hint
  list (WASD/arrows drive, Space drift/hop, Shift/E item, R reset, M mute, Esc pause).
- **results**: data = `{ order: Array<{name, color, isPlayer, place, time, bestLap, laps, finished}>,
  playerPlace, trackName }` — podium top-3 (styled), full standings table (place, name, total time,
  best lap), "Place: Nth" headline w/ color (gold/silver/bronze/normal), buttons: Race Again
  (→ onStartRace with same config), Change Track (→ trackSelect), Title. Confetti handled by main
  via particles; menus just show UI. Win/lose sfx played by main.
- **loading**: spinner + "Building world…" (shown briefly during world construction).
- All screens: full-screen opaque-ish (menus hide the 3D behind them — use solid/gradient backgrounds,
  not transparent, EXCEPT pause which is translucent dark over the frozen game (rgba(8,10,20,0.72))).
- Menus own keyboard nav ONLY while visible; main disables game input reads while menus are up
  (main checks `menus.current !== null` → skips gameplay input). Menus must call
  `e.preventDefault()`/`stopPropagation()`? — main uses its own Input; to avoid double-handling,
  menus should listen on `window` keydown and main ignores input.pressed() while a menu screen is
  active (main's logic). Keep menus self-contained: they add/remove their own listeners per screen.
- Import styles: `import './styles.css'`? — CSS import in JS requires build support; browsers DON'T
  support bare `import './styles.css'` without a loader... Actually modern browsers DO support CSS
  imports inside modules? NO — not reliably. **Contract FIX:** main.js (orchestrator) adds
  `<link rel="stylesheet" href="./src/ui/styles.css">` — wait, main.js is already written and I
  (orchestrator) will add the link dynamically: main.js creates the link tag at boot. So A5 just
  writes styles.css; main injects it. (Orchestrator handles; A5 do nothing.)

### 6.4 `src/audio/audio.js`
```js
export function createAudio() -> {
  unlock(),                 // call on first user gesture; creates/resumes AudioContext (must be safe to call repeatedly)
  sfx(name, opts?),         // opts: {volume?, pitch?, rate?} — fire & forget; never throw if context not ready
  engine: {
    start(id),              // id = kart index or 'player'
    update(id, {speed01, drifting, boosting, offroad}),   // continuous: osc pitch/gain mapped
    stop(id), stopAll()
  },
  music(theme),             // 'menu' | 'sunset' | 'lagoon' | 'peaks' — procedural loop; crossfade-ish
                            // (just stop+start is fine); null/'' stops
  stopMusic(),
  setMasterVolume(v),       // 0..1
  setMuted(b), muted: boolean,
  dispose()
}
```
- **All synthesis** (WebAudio): no assets. Master gain → compressor → destination.
- SFX names (implement ALL): `menu-move, menu-select, menu-back, countdown (beep 660Hz), go (chord
  880+1320), pickup (rising arp), roulette (tick), mushroom (whoosh+sweep), shell (zip), banana (drop
  pop), hit (thud+noise burst), spinout (descending wobble), boost (rising saw whoosh), star (sparkle
  arp), lightning (deep boom + noise), lap (two-note chime), finish (fanfare arpeggio), splash (noise
  burst + lowpass sweep), thud (low sine drop), hop (short blip), win (major fanfare), lose (sad
  trombone-ish slide), tick? (no)`.
- Engine: per-id: sawtooth osc ~70–220 Hz mapped from speed01 + lowpass + slight vibrato; drifting
  adds noise band (skid); boosting raises pitch + adds square layer; offroad adds rumble noise.
  Keep ≤ 1 engine active for player + mute AI engines (main only starts player engine).
- Music: tiny sequencer (setInterval-free — schedule ahead with AudioContext time, lookahead ~0.2 s,
  16th notes at 132 BPM): themed chord progression (menu: I–vi–IV–V bright; sunset: warm major w/
  sax-ish triangle lead; lagoon: breezy minor 7ths + steel-drum-ish FM blips; peaks: driving minor
  w/ octave bass), layers: bass (triangle/square), lead (square/triangle w/ delay-ish via second
  voice), percussion (noise hats + kick sine drop). Volume modest (music gain ~0.22). Must not drift
  or leak nodes (clean scheduled nodes with stop()).
- Autoplay policy: everything no-ops until `unlock()` succeeds; `unlock()` also called on any
  keydown/click (main does this via `input.anyInputSeen`).

## 7. Tests (node --test, ESM, no DOM/WebGL except where stated)

- **A1** `tests/engine-math.test.mjs`: Vector3 ops, Quaternion↔Euler round-trips, Matrix4 compose/
  decompose/invert, column-major elements check, CatmullRomCurve3: closed loop continuity,
  getPointAt arc-length uniformity (equal u-steps ≈ equal arc length ±2%), tangent ⊥? sanity,
  Color parsing, MathUtils.
  `tests/engine-geometry.test.mjs`: BufferGeometry setAttribute/computeVertexNormals (normals unit
  length, upward for PlaneGeometry), BoxGeometry vertex count/bounds, mergeGeometries (merged count,
  attribute presence), TorusGeometry bounds, polyhedra radius.
- **A2** `tests/engine-renderer.test.mjs`: mock WebGL2 context (Proxy: every method returns
  sensible stubs — createShader→object, getShaderParameter→true, getProgramParameter→true (LINK_STATUS),
  createTexture/Framebuffer/Renderbuffer/Buffer/VertexArray→objects, getUniformLocation→object,
  checkFramebufferStatus→FRAMEBUFFER_COMPLETE, getParameter→varies, constants via Proxy returning
  unique numbers for unknown props EXCEPT a whitelist of real constants used in code). Test:
  construct renderer with fake canvas ({getContext:()=>mockGL, width/height, style:{}}), build a
  scene (meshes basic/lambert/phong/standard/sprite, dir light w/ shadow, point light, fog, group
  transforms), camera; call render() — assert no throw, assert draw calls recorded for opaque +
  transparent + shadow passes, assert matrixWorld updates, setSize/setPixelRatio resize the mock.
  ALSO unit-test Object3D hierarchy: add/remove, lookAt, world matrix composition (nested groups),
  quaternion↔euler sync, Scene traverse.
- **A3** `tests/race-sim.test.mjs`: headless race simulation. Build a FAKE track inline matching the
  Track API (circular: CatmullRomCurve3 through 16 points radius 120, flat y=0, width 14, 16
  checkpoints via getPointAt, project/surfaceAt/respawnPoint implemented simply over the curve —
  ~60 lines; do NOT import A4's track.js). Create 4 karts (createKart with CHARACTERS[0..3]),
  3 AI (createAI, skill 0.8), fake items (no items system — karts never hold items), race laps=3.
  Step at dt=1/60 for up to 240 s sim time (or until race.state==='finished'): feed AI inputs,
  player kart gets a scripted input (throttle 1, steer via same PD as AI? simplest: give the player
  kart an AI controller too — 4 AI karts). Assert: all karts finish 3 laps within sim time,
  no NaN in any kart position/speed, finishOrder.length === 4, standings sorted correctly,
  progress monotonic non-decreasing per kart (allow small regressions? assert final lap == 3 for all),
  checkpoints validated (no kart skips a lap: lapOf increments by exactly 1 per lap).
  Also assert countdown: canDrive false before 'race:go' event; karts don't move during countdown.
- **A4** `tests/track.test.mjs`: for EACH of the 3 track defs: createTrack succeeds in Node (no DOM —
  CanvasTexture with a fake? PROBLEM: canvas textures need document.createElement('canvas').
  **Contract FIX:** track.js must guard canvas texture creation: `if (typeof document !== 'undefined')`
  → use CanvasTexture; else → plain Texture with null image (materials still work headless; visuals
  only matter in browser). Same rule for ANY module creating canvases (HUD/menus are DOM — they're
  never imported by node tests). Assert: curve closed & length 800..1600, 16 checkpoints evenly
  spaced, 8 spawnPoints behind start line with sane yaws, project() at curve points returns t≈that t
  & lateral≈0, surfaceAt on-road → 'road', 3 m outside → shoulder type, water zone (lagoon) → 'water',
  respawnPoint near curve, boostPads on road (|lateral|+size/2 < width/2+1), itemBoxSpots on road,
  minimap points within bounds, no NaN anywhere, dispose() runs.

## 8. Event bus catalog (names → payload)

Emitted by:
- kart.js: `kart:hop {}`, `kart:drift-start {dir:-1|1}`, `kart:drift-tier {tier:1..3}`,
  `kart:mini-turbo {tier:1..3}`, `kart:boost {source:'pad'|'mushroom'|'star'|'mini-turbo', mul}`,
  `kart:land {impact:number}`, `kart:water {kart}`, `kart:spinout {kart}`, `kart:offroad {speed}`,
  `kart:finish {kart, place, time}`
- race.js: `race:countdown {n:3|2|1}`, `race:go {}`, `race:lap {kart, lap}`,
  `race:place {kart, place, prevPlace}`, `race:wrongway {kart, on:bool}`, `race:finish {order}`
- items.js: `item:pickup {kart, item}`, `item:roulette {kart, spin:number}`, `item:granted {kart, item}`,
  `item:used {kart, item}`, `item:hit {victim, by, item}`, `item:trail {position, color}`,
  `item:lightning-flash {}`
- ai.js: (respawns directly; no events required)

Consumed by main.js (orchestrator) for wiring sfx/particles/shake/responsive HUD — e.g. on
`kart:mini-turbo` → particles.sparks + audio.sfx('boost'); on `item:hit` → particles.hit + shake.
**You do not need to consume events unless your module's contract says so** (HUD listens to
`kart:mini-turbo` for the flash; that's it — everything else main handles).

## 9. Main loop order (main.js — orchestrator, for context)

Per frame: `input.update()` → if racing/countdown/finished: `race.update(dt)` → player input (or
zero if !canDrive) → AI inputs → `kart.update(dt, input, track.surfaceAt(kart.position))` for all →
boost-pad checks → `items.update(dt)` → `particles.update(dt, camera)` → `track.update(dt, elapsed)`
→ `environment.update(dt, elapsed)` → `camera.update(dt, playerKart, opts)` → HUD `update(frame)` →
`audio.engine.update('player', …)` → `renderer.render(scene, camera)`.
State machine: title → trackSelect → charSelect → (build world) → countdown → racing ⇄ paused →
finished → results. Menus visible ⇒ gameplay input ignored.

## 10. Definition of done (per agent)

1. Every file you own exists, complete, no stubs/TODOs/placeholder art.
2. `node --check` passes on all your files.
3. Your assigned tests pass (or, if blocked on a parallel module not yet written, they are written
   to contract and syntax-checked — orchestrator will run them at integration).
4. No file outside your ownership touched. No network. No external assets.
5. Final report (≤ 300 words): files created, key decisions, tuning numbers you chose, any contract
   deviations (should be none), anything the orchestrator must know for integration.