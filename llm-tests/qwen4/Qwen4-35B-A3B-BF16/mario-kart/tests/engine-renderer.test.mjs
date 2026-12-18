// tests/engine-renderer.test.mjs — A2 test suite (CONTRACT §7).
//
// Covers:
//   * Core scene graph: Object3D hierarchy, world-matrix composition,
//     quaternion<->euler sync, lookAt conventions, PerspectiveCamera,
//     Clock, light/fog/scene defaults.
//   * Renderer: a Proxy-based mock WebGL2 context (no real GL, no DOM),
//     a full-scene smoke render exercising basic/lambert/phong/standard/
//     sprite/shader materials, shadow pass, transparency sorting, fog,
//     setSize/setPixelRatio and dispose.
//
// Renderer tests import the renderer + material modules dynamically so the
// core unit tests still run before A1's materials/** land; if the material
// modules are missing the renderer test fails loudly with a clear message.

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  Object3D, Group, Mesh, Sprite, Scene, Fog, FogExp2, PerspectiveCamera,
  AmbientLight, HemisphereLight, DirectionalLight, PointLight, Clock,
} from '../vendor/three/core/index.js';
import { Vector3 } from '../vendor/three/math/Vector3.js';
import { Vector2 } from '../vendor/three/math/Vector2.js';
import { Color } from '../vendor/three/math/Color.js';
import { Matrix4 } from '../vendor/three/math/Matrix4.js';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const EPS = 1e-9;

function assertClose(actual, expected, msg, eps = EPS) {
  assert.ok(
    Math.abs(actual - expected) <= eps,
    (msg || 'value') + ': expected ' + expected + ', got ' + actual
  );
}

function assertVec3Close(v, x, y, z, msg, eps = EPS) {
  assertClose(v.x, x, (msg || 'x') + '.x', eps);
  assertClose(v.y, y, (msg || 'y') + '.y', eps);
  assertClose(v.z, z, (msg || 'z') + '.z', eps);
}

function assertApproxIdentity(m4, msg, eps = 1e-6) {
  const e = m4.elements;
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  for (let i = 0; i < 16; i++) {
    assertClose(e[i], identity[i], (msg || 'matrix') + '[' + i + ']', eps);
  }
}

// Minimal contract-shaped geometry (§2.2): attributes map + index, accessed
// through the same duck-typed surface the renderer uses.
function makeQuadGeometry() {
  const position = new Float32Array([
    -0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0,
  ]);
  const normal = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const uv = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
  const index = { array: new Uint16Array([0, 1, 2, 0, 2, 3]) };
  const geometry = {
    attributes: {
      position: { array: position, itemSize: 3, count: 4, needsUpdate: false },
      normal: { array: normal, itemSize: 3, count: 4, needsUpdate: false },
      uv: { array: uv, itemSize: 2, count: 4, needsUpdate: false },
    },
    index,
    getAttribute(name) { return this.attributes[name] || null; },
    getIndex() { return this.index; },
    dispose() {},
  };
  return geometry;
}

// ---------------------------------------------------------------------------
// Mock WebGL2 context (Proxy) per CONTRACT §7
// ---------------------------------------------------------------------------

function createMockGL() {
  const constants = new Map();
  const attribs = new Map();
  const calls = [];
  let nextConstant = 0x1000;
  let nextId = 1;

  const constant = (name) => {
    if (!constants.has(name)) constants.set(name, nextConstant++);
    return constants.get(name);
  };
  const tag = (name) => ({ __mockObject: name, id: nextId++ });

  const special = {
    createShader: () => tag('shader'),
    createProgram: () => tag('program'),
    createTexture: () => tag('texture'),
    createFramebuffer: () => tag('framebuffer'),
    createRenderbuffer: () => tag('renderbuffer'),
    createBuffer: () => tag('buffer'),
    createVertexArray: () => tag('vertexArray'),
    getShaderParameter: () => true,
    getProgramParameter: () => true,
    getShaderInfoLog: () => '',
    getProgramInfoLog: () => '',
    getError: () => 0,
    getUniformLocation: (program, name) => tag('uniform:' + String(name)),
    getAttribLocation: (program, name) => {
      if (!attribs.has(name)) attribs.set(name, attribs.size);
      return attribs.get(name);
    },
    getParameter: () => 4096,
    checkFramebufferStatus: () => constant('FRAMEBUFFER_COMPLETE'),
    getExtension: () => null,
    getSupportedExtensions: () => [],
  };

  const target = {};
  return new Proxy(target, {
    get(t, prop) {
      if (typeof prop !== 'string') return undefined;
      if (prop === '__calls') return calls;
      if (prop === '__constant') return constant;
      if (Object.prototype.hasOwnProperty.call(special, prop)) {
        if (!(prop in t)) {
          const fn = special[prop];
          t[prop] = (...args) => {
            calls.push({ name: prop, args });
            return fn(...args);
          };
        }
        return t[prop];
      }
      // SCREAMING_CASE properties behave as GL enum constants with stable,
      // unique values per name (so equality comparisons inside the renderer
      // — e.g. framebuffer status — always agree with the mock).
      if (/^[A-Z][A-Z0-9_]*$/.test(prop)) return constant(prop);
      // Any other property is treated as a GL method: a recording no-op stub
      // (CONTRACT §7: "every method returns sensible stubs").
      if (!(prop in t)) {
        t[prop] = (...args) => {
          calls.push({ name: prop, args });
          return undefined;
        };
      }
      return t[prop];
    },
  });
}

function createMockCanvas(gl) {
  return {
    width: 800,
    height: 600,
    clientWidth: 800,
    clientHeight: 600,
    style: {},
    getContext(type) { return type === 'webgl2' ? gl : null; },
    addEventListener() {},
    removeEventListener() {},
  };
}

function callsOf(gl, name) {
  return gl.__calls.filter((c) => c.name === name);
}

// ---------------------------------------------------------------------------
// Core: Object3D hierarchy
// ---------------------------------------------------------------------------

test('Object3D: add / remove / reparent / traverse', () => {
  const parent = new Object3D();
  const a = new Object3D();
  const b = new Object3D();
  a.name = 'a';
  b.name = 'b';

  parent.add(a, b);
  assert.equal(parent.children.length, 2);
  assert.equal(a.parent, parent);
  assert.equal(b.parent, parent);

  // Re-adding to another parent removes from the old one.
  const other = new Object3D();
  other.add(a);
  assert.equal(parent.children.length, 1);
  assert.equal(parent.children[0], b);
  assert.equal(a.parent, other);

  a.removeFromParent();
  assert.equal(a.parent, null);
  assert.equal(other.children.length, 0);

  // Removing a non-child is a harmless no-op.
  parent.remove(a);
  assert.equal(parent.children.length, 1);

  // add(this) is ignored.
  parent.add(parent);
  assert.equal(parent.children.length, 1);

  const root = new Group();
  root.name = 'root';
  const child = new Group();
  child.name = 'child';
  const leaf = new Object3D();
  leaf.name = 'leaf';
  root.add(child);
  child.add(leaf);

  const seen = [];
  root.traverse((o) => seen.push(o.name));
  assert.deepEqual(seen, ['root', 'child', 'leaf']);
});

test('Object3D: traverseVisible skips hidden subtrees', () => {
  const root = new Group();
  const hidden = new Group();
  const shown = new Group();
  const deep = new Object3D();
  hidden.add(deep);
  root.add(hidden, shown);

  hidden.visible = false;
  let count = 0;
  root.traverseVisible(() => count++);
  assert.equal(count, 2); // root + shown only

  root.visible = false;
  count = 0;
  root.traverseVisible(() => count++);
  assert.equal(count, 0);
});

test('Object3D: defaults match the contract', () => {
  const o = new Object3D();
  assertVec3Close(o.position, 0, 0, 0, 'position');
  assertVec3Close(o.scale, 1, 1, 1, 'scale');
  assertVec3Close(o.up, 0, 1, 0, 'up');
  assert.equal(o.visible, true);
  assert.equal(o.renderOrder, 0);
  assert.equal(o.name, '');
  assert.equal(o.parent, null);
  assert.equal(o.matrixAutoUpdate, true);
  assert.deepEqual(Object.keys(o.userData), []);
  assert.equal(o.children.length, 0);
});

test('Object3D: nested group world matrix composition', () => {
  // Independent expected values computed with plain trigonometry (not with
  // the engine's own composition code).
  const root = new Group();
  root.position.set(0, 1, -2);
  root.rotation.y = 0.4;

  const inner = new Group();
  inner.position.set(2, 0, 0);
  root.add(inner);

  const leaf = new Mesh();
  leaf.position.set(0, 1, 0);
  inner.add(leaf);

  root.updateMatrixWorld(true);

  // R_y(0.4) * (2,0,0) = (2cos0.4, 0, -2sin0.4)  (right-handed, Y-up).
  const cx = 2 * Math.cos(0.4);
  const cz = -2 * Math.sin(0.4);
  assertClose(inner.matrixWorld.elements[12], 0 + cx, 'inner.x');
  assertClose(inner.matrixWorld.elements[13], 1, 'inner.y');
  assertClose(inner.matrixWorld.elements[14], -2 + cz, 'inner.z');

  assertClose(leaf.matrixWorld.elements[12], cx, 'leaf.x');
  assertClose(leaf.matrixWorld.elements[13], 2, 'leaf.y');
  assertClose(leaf.matrixWorld.elements[14], -2 + cz, 'leaf.z');

  // matrixWorld must equal parent.matrixWorld * matrix (A1's multiply).
  const product = new Matrix4().multiplyMatrices(inner.parent.matrixWorld, inner.matrix);
  for (let i = 0; i < 16; i++) {
    assertClose(inner.matrixWorld.elements[i], product.elements[i], 'mwm[' + i + ']', 1e-12);
  }

  // matrixAutoUpdate=false freezes local matrix updates.
  const frozen = new Group();
  frozen.matrixAutoUpdate = false;
  frozen.position.set(5, 0, 0);
  const holder = new Group();
  holder.add(frozen);
  holder.updateMatrixWorld(true);
  assertClose(frozen.matrixWorld.elements[12], 0, 'frozen frozen-translation', 1e-12);
});

test('Object3D: getWorldPosition / worldToLocal round trip', () => {
  const root = new Group();
  root.position.set(1, 2, 3);
  root.rotation.y = 0.5;
  const child = new Object3D();
  child.position.set(2, 0, 0);
  root.add(child);
  root.updateMatrixWorld(true);

  const world = child.getWorldPosition(new Vector3());
  assertClose(world.x, 1 + 2 * Math.cos(0.5), 'world.x');
  assertClose(world.y, 2, 'world.y');
  assertClose(world.z, 3 - 2 * Math.sin(0.5), 'world.z');

  const back = root.worldToLocal(world.clone());
  assertVec3Close(back, 2, 0, 0, 'roundtrip', 1e-9);
});

test('Object3D: quaternion and euler stay in sync (both directions)', () => {
  // Euler -> quaternion (pure Y rotation has an exact closed form).
  const a = new Object3D();
  a.rotation.set(0, Math.PI / 2, 0);
  assertClose(a.quaternion.x, 0, 'e2q.x');
  assertClose(a.quaternion.y, Math.SQRT1_2, 'e2q.y');
  assertClose(a.quaternion.z, 0, 'e2q.z');
  assertClose(a.quaternion.w, Math.SQRT1_2, 'e2q.w');

  // Quaternion -> euler (non-degenerate axis-angle).
  const b = new Object3D();
  b.quaternion.setFromAxisAngle(new Vector3(0, 1, 0), 1.0);
  assertClose(b.rotation.x, 0, 'q2e.x', 1e-9);
  assertClose(b.rotation.y, 1.0, 'q2e.y', 1e-9);
  assertClose(b.rotation.z, 0, 'q2e.z', 1e-9);

  // A pure-Y quaternion at the extraction boundary may land on an equivalent
  // Euler branch (e.g. x/z = pi); the invariant that matters is that the
  // resulting rotation is identical.
  const qy = new Object3D();
  qy.quaternion.set(0, Math.SQRT1_2, 0, Math.SQRT1_2);
  const ref = new Object3D();
  ref.rotation.set(0, Math.PI / 2, 0);
  qy.updateMatrix();
  ref.updateMatrix();
  for (let i = 0; i < 16; i++) {
    assertClose(qy.matrix.elements[i], ref.matrix.elements[i], 'pure-Y equivalence[' + i + ']', 1e-9);
  }
  assertClose(qy.rotation.y, Math.PI / 2, 'pure-Y y component', 1e-9);

  // Compound round trip through quaternion components.
  const c = new Object3D();
  c.rotation.set(0.3, -0.7, 0.2);
  const { x: qx, y: qy2, z: qz, w: qw } = c.quaternion;
  const d = new Object3D();
  d.quaternion.set(qx, qy2, qz, qw);
  assertClose(d.rotation.x, 0.3, 'roundtrip.x', 1e-9);
  assertClose(d.rotation.y, -0.7, 'roundtrip.y', 1e-9);
  assertClose(d.rotation.z, 0.2, 'roundtrip.z', 1e-9);

  // Quaternion normalization keeps sync coherent.
  const f = new Object3D();
  f.rotation.set(0.2, 0.4, -0.6);
  f.quaternion.normalize();
  const g = new Object3D();
  g.quaternion.set(f.quaternion.x, f.quaternion.y, f.quaternion.z, f.quaternion.w);
  assertClose(g.rotation.x, 0.2, 'normalized.x', 1e-9);
  assertClose(g.rotation.y, 0.4, 'normalized.y', 1e-9);
  assertClose(g.rotation.z, -0.6, 'normalized.z', 1e-9);
});

test('Object3D.lookAt: camera looks down -Z, meshes down +Z', () => {
  const target = new Vector3(0, 0, 0);
  const eye = new Vector3(0, 5, 10);
  const expected = target.clone().sub(eye).normalize();

  const cam = new PerspectiveCamera(50, 1, 0.1, 100);
  cam.position.copy(eye);
  cam.lookAt(target);
  cam.updateMatrixWorld(true);
  const ce = cam.matrixWorld.elements;
  // Column 2 of the world matrix is the local +Z axis; cameras face -Z.
  const camFwd = new Vector3(-ce[8], -ce[9], -ce[10]).normalize();
  assertVec3Close(camFwd, expected.x, expected.y, expected.z, 'camera forward', 1e-9);

  const mesh = new Mesh();
  mesh.position.copy(eye);
  mesh.lookAt(target);
  mesh.updateMatrixWorld(true);
  const me = mesh.matrixWorld.elements;
  const meshFwd = new Vector3(me[8], me[9], me[10]).normalize();
  assertVec3Close(meshFwd, expected.x, expected.y, expected.z, 'mesh forward', 1e-9);

  // lookAt through a rotated parent still aims in world space.
  const parent = new Group();
  parent.rotation.y = 0.9;
  const childCam = new PerspectiveCamera(50, 1, 0.1, 100);
  childCam.position.set(2, 0, 4);
  parent.add(childCam);
  childCam.lookAt(0, 0, 0);
  parent.updateMatrixWorld(true);
  const p = childCam.getWorldPosition(new Vector3());
  const ce2 = childCam.matrixWorld.elements;
  const fwd2 = new Vector3(-ce2[8], -ce2[9], -ce2[10]).normalize();
  const want2 = new Vector3(0, 0, 0).sub(p).normalize();
  assertVec3Close(fwd2, want2.x, want2.y, want2.z, 'parented camera forward', 1e-9);
});

test('PerspectiveCamera: projection matrix sanity and inverse', () => {
  const cam = new PerspectiveCamera(60, 2, 0.5, 100);
  const e = cam.projectionMatrix.elements;
  assert.equal(e[11], -1, 'column-major w-row');
  assert.equal(e[15], 0, 'last element');
  assert.ok(e[10] < 0, 'depth term negative');
  assertApproxIdentity(
    new Matrix4().multiplyMatrices(cam.projectionMatrixInverse, cam.projectionMatrix),
    'projection * inverse'
  );

  const before = e[5];
  cam.fov = 90;
  cam.updateProjectionMatrix();
  assert.notEqual(cam.projectionMatrix.elements[5], before, 'fov change alters projection');
  assertApproxIdentity(
    new Matrix4().multiplyMatrices(cam.projectionMatrixInverse, cam.projectionMatrix),
    'projection * inverse after fov change'
  );
});

test('Clock: getDelta / getElapsedTime are monotonic and finite', () => {
  const clock = new Clock();
  const d0 = clock.getDelta(); // autoStart: starts the clock, returns 0
  assert.equal(d0, 0);
  assert.equal(clock.running, true);

  const spinEnd = Date.now() + 3;
  while (Date.now() < spinEnd) { /* burn a few ms */ }

  const d1 = clock.getDelta();
  assert.ok(d1 > 0, 'delta grows with wall time');
  const elapsed1 = clock.getElapsedTime();
  assert.ok(elapsed1 >= d1, 'elapsed accumulates');

  clock.stop();
  assert.equal(clock.running, false);
  assert.equal(clock.getDelta(), 0, 'stopped clock with autoStart restarts at 0');
  assert.ok(Number.isFinite(elapsed1));
});

test('Lights and fog defaults match the contract', () => {
  const dir = new DirectionalLight(0xffffff, 1.5);
  assert.equal(dir.intensity, 1.5);
  assert.equal(dir.color.isColor, true);
  assertClose(dir.position.x, 0, 'dir.position.x');
  assertClose(dir.position.y, 1, 'dir.position.y');
  assertClose(dir.position.z, 0, 'dir.position.z');
  assert.equal(dir.castShadow, false);
  assert.equal(dir.target.isObject3D, true);
  assert.equal(dir.shadow.mapSize.x, 512);
  assert.equal(dir.shadow.mapSize.y, 512);
  assert.equal(dir.shadow.camera.left, -5);
  assert.equal(dir.shadow.camera.right, 5);
  assert.equal(dir.shadow.camera.top, 5);
  assert.equal(dir.shadow.camera.bottom, -5);
  assert.equal(dir.shadow.camera.near, 0.5);
  assert.equal(dir.shadow.camera.far, 500);
  assert.equal(dir.shadow.bias, 0);
  assert.equal(dir.shadow.normalBias, 0);
  assert.equal(dir.shadow.radius, 1);

  const point = new PointLight(0xff0000, 2, 30, 1.5);
  assert.equal(point.distance, 30);
  assert.equal(point.decay, 1.5);

  const hemi = new HemisphereLight(0x87ceeb, 0x3d2817, 0.6);
  assert.equal(hemi.color.isColor, true);
  assert.equal(hemi.groundColor.isColor, true);
  assert.equal(hemi.intensity, 0.6);

  const amb = new AmbientLight(0x404040, 0.25);
  assert.equal(amb.intensity, 0.25);
  assert.ok(amb.color.r > 0 && amb.color.r <= 1, 'ambient color normalized');

  const fog = new Fog(0x88aacc, 10, 120);
  assert.equal(fog.isFog, true);
  assert.equal(fog.near, 10);
  assert.equal(fog.far, 120);
  assert.equal(fog.color.isColor, true);

  const fogExp2 = new FogExp2(0x88aacc, 0.03);
  assert.equal(fogExp2.isFogExp2, true);
  assert.equal(fogExp2.density, 0.03);
});

test('Scene / Group / Mesh / Sprite identity and defaults', () => {
  const scene = new Scene();
  assert.equal(scene.isScene, true);
  assert.equal(scene.background, null);
  assert.equal(scene.fog, null);

  const group = new Group();
  assert.equal(group.isGroup, true);

  const geometry = makeQuadGeometry();
  const material = { color: new Color(0xff0000) };
  const mesh = new Mesh(geometry, material);
  assert.equal(mesh.isMesh, true);
  assert.equal(mesh.geometry, geometry);
  assert.equal(mesh.material, material);
  assert.equal(mesh.castShadow, false);
  assert.equal(mesh.receiveShadow, false);

  const sprite = new Sprite({ color: new Color(0xffffff) });
  assert.equal(sprite.isSprite, true);
  assert.equal(sprite.center instanceof Vector2, true);
  assertClose(sprite.center.x, 0.5, 'sprite.center.x');
  assertClose(sprite.center.y, 0.5, 'sprite.center.y');
});

// ---------------------------------------------------------------------------
// Renderer tests (dynamic import — fail loudly if A1's modules are missing)
// ---------------------------------------------------------------------------

async function importRendererDeps() {
  try {
    const [rendererMod, basic, lambert, phong, standard, spriteMat, shaderMat] =
      await Promise.all([
        import('../vendor/three/renderer/WebGLRenderer.js'),
        import('../vendor/three/materials/MeshBasicMaterial.js'),
        import('../vendor/three/materials/MeshLambertMaterial.js'),
        import('../vendor/three/materials/MeshPhongMaterial.js'),
        import('../vendor/three/materials/MeshStandardMaterial.js'),
        import('../vendor/three/materials/SpriteMaterial.js'),
        import('../vendor/three/materials/ShaderMaterial.js'),
      ]);
    return {
      WebGLRenderer: rendererMod.WebGLRenderer,
      MeshBasicMaterial: basic.MeshBasicMaterial,
      MeshLambertMaterial: lambert.MeshLambertMaterial,
      MeshPhongMaterial: phong.MeshPhongMaterial,
      MeshStandardMaterial: standard.MeshStandardMaterial,
      SpriteMaterial: spriteMat.SpriteMaterial,
      ShaderMaterial: shaderMat.ShaderMaterial,
    };
  } catch (err) {
    assert.fail(
      'renderer integration pending: vendor/three/renderer or vendor/three/materials ' +
      'modules not importable yet (' + err.message + ')'
    );
  }
}

// Builds the full contract scene: nested groups, five lit/unlit mesh models,
// a sprite, two transparent meshes, shadow-casting directional light, point
// light, ambient + hemisphere light and linear fog.
function buildTestScene(deps) {
  const {
    MeshBasicMaterial, MeshLambertMaterial, MeshPhongMaterial,
    MeshStandardMaterial, SpriteMaterial, ShaderMaterial,
  } = deps;

  const scene = new Scene();
  scene.background = new Color(0x223344);
  scene.fog = new Fog(0x88aacc, 10, 120);

  const root = new Group();
  root.name = 'root';
  root.position.set(0, 1, -2);
  root.rotation.y = 0.4;
  scene.add(root);

  const geometry = makeQuadGeometry();

  const box = new Mesh(geometry, new MeshBasicMaterial({ color: 0xff4444 }));
  box.name = 'box';
  box.castShadow = true;
  box.receiveShadow = true;
  root.add(box);

  const planeMaterial = new MeshLambertMaterial({ color: 0x44ff44 });
  // Contract-shaped texture with DataTexture-style raw image (2x2, POT).
  planeMaterial.map = {
    image: { data: new Uint8Array([255, 128, 64, 255, 0, 0, 0, 0, 255, 255, 0, 0, 9, 9, 9, 255]), width: 2, height: 2 },
    wrapS: 1000, // RepeatWrapping
    wrapT: 1000,
    repeat: new Vector2(1, 1),
    offset: new Vector2(0, 0),
    flipY: true,
    minFilter: 1008, // LinearMipmapLinearFilter
    magFilter: 1006, // LinearFilter
    generateMipmaps: true,
    needsUpdate: false,
  };
  const plane = new Mesh(geometry, planeMaterial);
  plane.name = 'plane';
  plane.position.set(-2, 0, 0);
  plane.castShadow = true;
  root.add(plane);

  const inner = new Group();
  inner.name = 'inner';
  inner.position.set(2, 0, 0);
  root.add(inner);

  const sphere = new Mesh(geometry, new MeshPhongMaterial({ color: 0x4488ff, shininess: 64 }));
  sphere.name = 'sphere';
  inner.add(sphere);

  const torus = new Mesh(
    geometry,
    new MeshStandardMaterial({ color: 0xffaa00, roughness: 0.35, metalness: 0.8 })
  );
  torus.name = 'torus';
  torus.position.set(0, 1, 0);
  inner.add(torus);

  const shaderMesh = new Mesh(geometry, new ShaderMaterial({
    vertexShader: [
      'varying vec2 vUv;',
      'void main() {',
      '  vUv = uv;',
      '  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);',
      '}',
    ].join('\n'),
    fragmentShader: [
      'uniform float uTime;',
      'uniform vec3 uTint;',
      'varying vec2 vUv;',
      'void main() {',
      '  gl_FragColor = vec4(uTint * (0.5 + 0.5 * sin(uTime + vUv.x)), 1.0);',
      '}',
    ].join('\n'),
    uniforms: {
      uTime: { value: 0.5 },
      uTint: { value: new Color(0xff00ff) },
    },
  }));
  shaderMesh.name = 'shaderMesh';
  shaderMesh.position.set(0, -1, 0);
  root.add(shaderMesh);

  const sprite = new Sprite(new SpriteMaterial({ color: 0xffffff, opacity: 0.9 }));
  sprite.name = 'sprite';
  sprite.position.set(0, 2, 1);
  sprite.scale.set(2, 2, 2);
  scene.add(sprite);

  const glassFar = new Mesh(
    geometry,
    new MeshBasicMaterial({ color: 0x88ccff, transparent: true, opacity: 0.4 })
  );
  glassFar.name = 'glassFar';
  glassFar.position.set(0, 0, -6);
  scene.add(glassFar);

  const glassNear = new Mesh(
    geometry,
    new MeshBasicMaterial({ color: 0x88ccff, transparent: true, opacity: 0.4 })
  );
  glassNear.name = 'glassNear';
  glassNear.position.set(0, 0, 2);
  scene.add(glassNear);

  const ambient = new AmbientLight(0x404040, 0.3);
  const hemi = new HemisphereLight(0x87ceeb, 0x3d2817, 0.5);
  scene.add(ambient, hemi);

  const dir = new DirectionalLight(0xffffff, 1.6);
  dir.position.set(5, 10, 5);
  dir.castShadow = true;
  dir.shadow.mapSize.set(1024, 1024);
  dir.shadow.camera.left = -20;
  dir.shadow.camera.right = 20;
  dir.shadow.camera.top = 20;
  dir.shadow.camera.bottom = -20;
  dir.shadow.camera.near = 0.5;
  dir.shadow.camera.far = 100;
  dir.shadow.camera.updateProjectionMatrix();
  scene.add(dir);

  const point = new PointLight(0xff8800, 1.2, 20, 2);
  point.position.set(-3, 2, 4);
  scene.add(point);

  const camera = new PerspectiveCamera(60, 800 / 600, 0.1, 500);
  camera.position.set(0, 3, 12);
  camera.lookAt(0, 1, 0);

  return { scene, camera, root, inner, dir, point };
}

test('WebGLRenderer: constructor requires a webgl2 context', async () => {
  const deps = await importRendererDeps();
  assert.throws(() => new deps.WebGLRenderer({}), /WebGL2/);

  const gl = createMockGL();
  const canvas = createMockCanvas(gl);
  const renderer = new deps.WebGLRenderer({ canvas, antialias: true });
  assert.equal(renderer.getContext(), gl);
  assert.equal(renderer.domElement, canvas);
  assert.equal(renderer.info.render.frame, 0);

  // A canvas whose context is unavailable must throw, not half-construct.
  assert.throws(
    () => new deps.WebGLRenderer({ canvas: { getContext: () => null } }),
    /WebGL2/
  );
});

test('WebGLRenderer: full scene smoke render (opaque + transparent + shadow)', async () => {
  const deps = await importRendererDeps();
  const gl = createMockGL();
  const canvas = createMockCanvas(gl);
  const renderer = new deps.WebGLRenderer({ canvas });
  const { scene, camera, root, inner, dir } = buildTestScene(deps);

  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = 2; // PCFSoftShadowMap

  renderer.render(scene, camera);
  const programsAfterFirstFrame = callsOf(gl, 'createProgram').length;

  renderer.render(scene, camera);
  renderer.render(scene, camera);

  // --- No throw, counters sane -------------------------------------------
  assert.equal(renderer.info.render.frame, 3);
  assert.equal(renderer.info.render.calls, 10, '2 shadow + 5 opaque + 3 transparent');
  assert.equal(renderer.info.render.triangles, 20, '10 quads x 2 triangles');
  assert.equal(
    callsOf(gl, 'createProgram').length,
    programsAfterFirstFrame,
    'programs are cached across frames (no per-frame recompile)'
  );
  assert.ok(programsAfterFirstFrame >= 7, 'depth + basic/lambert/phong/standard/sprite/shader');

  // --- Draw order: opaque in graph order, then transparent far -> near ---
  assert.deepEqual(renderer._drawOrder, [
    'box', 'plane', 'sphere', 'torus', 'shaderMesh',
    'glassFar', 'sprite', 'glassNear',
  ]);

  // --- Shadow pass evidence ------------------------------------------------
  const fboBinds = callsOf(gl, 'bindFramebuffer')
    .filter((c) => c.args[0] === gl.FRAMEBUFFER && c.args[1] !== null);
  assert.ok(fboBinds.length >= 1, 'shadow FBO bound at least once');

  const depthAlloc = callsOf(gl, 'texImage2D').some(
    (c) => c.args[2] === gl.DEPTH_COMPONENT24 && c.args[3] === 1024 && c.args[4] === 1024
  );
  assert.ok(depthAlloc, 'shadow map allocated as DEPTH_COMPONENT24 1024x1024');

  assert.ok(
    callsOf(gl, 'clear').some((c) => c.args[0] === gl.DEPTH_BUFFER_BIT),
    'shadow pass clears depth'
  );
  assert.ok(
    callsOf(gl, 'viewport').some((c) => c.args[3] === 1024),
    'viewport switched to shadow map size'
  );

  // --- Light collection ----------------------------------------------------
  assert.equal(renderer._dirCount, 1);
  assert.equal(renderer._pointCount, 1);
  assert.ok(renderer._ambient[0] > 0, 'ambient accumulated');
  assert.ok(renderer._hemiSky[1] > 0, 'hemisphere sky accumulated');
  const invLen = 1 / Math.sqrt(150); // |(5,10,5)| = sqrt(150)
  assertClose(renderer._dirDirections[0], 5 * invLen, 'dir.x', 1e-6);
  assertClose(renderer._dirDirections[1], 10 * invLen, 'dir.y', 1e-6);
  assertClose(renderer._dirDirections[2], 5 * invLen, 'dir.z', 1e-6);

  // --- World matrices updated through the scene graph ----------------------
  assertVec3Close(
    new Vector3().fromArray(root.matrixWorld.elements, 12),
    0, 1, -2, 'root world position'
  );
  const cx = 2 * Math.cos(0.4);
  const cz = -2 * Math.sin(0.4);
  assertVec3Close(
    new Vector3().fromArray(inner.matrixWorld.elements, 12),
    cx, 1, -2 + cz, 'inner world position'
  );
  assertApproxIdentity(
    new Matrix4().multiplyMatrices(camera.matrixWorldInverse, camera.matrixWorld),
    'camera view * world'
  );

  // --- Texture + uniform upload evidence -----------------------------------
  assert.ok(
    callsOf(gl, 'texImage2D').some((c) => c.args[8] instanceof Uint8Array),
    'material texture data uploaded'
  );
  assert.ok(callsOf(gl, 'generateMipmap').length >= 1, 'POT mipmap chain generated');
  assert.ok(callsOf(gl, 'uniformMatrix4fv').length > 0, 'matrices uploaded');
  assert.ok(callsOf(gl, 'useProgram').length > 0, 'programs bound');
  assert.equal(callsOf(gl, 'drawElements').length, 30, '3 frames x 10 indexed draws');

  // --- Shadow pass can be disabled ----------------------------------------
  const nonNullBindsBefore = callsOf(gl, 'bindFramebuffer')
    .filter((c) => c.args[1] !== null).length;
  renderer.shadowMap.enabled = false;
  renderer.render(scene, camera);
  const nonNullBindsAfter = callsOf(gl, 'bindFramebuffer')
    .filter((c) => c.args[1] !== null).length;
  assert.equal(nonNullBindsAfter, nonNullBindsBefore, 'no FBO binds with shadows off');
  assert.equal(renderer.info.render.calls, 8, 'shadow draws skipped');

  // --- FogExp2 swap forces new program variants -----------------------------
  renderer.shadowMap.enabled = true;
  scene.fog = new FogExp2(0x88aacc, 0.02);
  const programsBeforeExp2 = callsOf(gl, 'createProgram').length;
  renderer.render(scene, camera);
  assert.ok(
    callsOf(gl, 'createProgram').length > programsBeforeExp2,
    'exponential fog compiles new program variants'
  );
  const programsAfterExp2 = callsOf(gl, 'createProgram').length;
  renderer.render(scene, camera);
  assert.equal(
    callsOf(gl, 'createProgram').length,
    programsAfterExp2,
    'exp2 variants are cached on subsequent frames'
  );

  // --- setSize / setPixelRatio ---------------------------------------------
  renderer.setSize(1024, 768);
  assert.equal(canvas.width, 1024);
  assert.equal(canvas.height, 768);
  assert.equal(canvas.style.width, '1024px');
  assert.equal(canvas.style.height, '768px');

  renderer.setPixelRatio(2);
  assert.equal(canvas.width, 2048);
  assert.equal(canvas.height, 1536);
  assert.equal(canvas.style.width, '1024px', 'pixel-ratio resize keeps CSS size');

  renderer.setSize(800, 600);
  assert.equal(canvas.width, 1600);
  assert.equal(canvas.height, 1200);

  // --- Animation loop is inert (but harmless) under Node -------------------
  renderer.setAnimationLoop(() => {});
  renderer.setAnimationLoop(null);

  // --- dispose --------------------------------------------------------------
  renderer.dispose();
  assert.ok(
    callsOf(gl, 'deleteProgram').length >= programsAfterFirstFrame,
    'all cached programs deleted on dispose'
  );
  assert.equal(renderer.info.programs, 0);
  renderer.dispose(); // idempotent
  renderer.render(scene, camera); // no-op after dispose
});

test('WebGLRenderer: shader material and sprite render without lights', async () => {
  const deps = await importRendererDeps();
  const gl = createMockGL();
  const canvas = createMockCanvas(gl);
  const renderer = new deps.WebGLRenderer({ canvas });

  const scene = new Scene();
  const camera = new PerspectiveCamera(50, 1, 0.1, 100);
  camera.position.set(0, 0, 5);
  camera.lookAt(0, 0, 0);

  const shaderMesh = new Mesh(makeQuadGeometry(), new deps.ShaderMaterial({
    vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'void main() { gl_FragColor = vec4(1.0); }',
    uniforms: { uScale: { value: 2.5 } },
  }));
  shaderMesh.name = 'shaderMesh';
  scene.add(shaderMesh);

  const sprite = new Sprite(new deps.SpriteMaterial({ color: 0x00ff00, rotation: 0.5 }));
  sprite.name = 'billboard';
  scene.add(sprite);

  renderer.render(scene, camera);

  assert.equal(renderer.info.render.calls, 2);
  assert.deepEqual(renderer._drawOrder, ['shaderMesh', 'billboard']);
  // ShaderMaterial gets only its user uniforms (uScale -> uniform1f).
  assert.ok(
    callsOf(gl, 'uniform1f').some((c) => c.args[1] === 2.5),
    'user uniform uploaded'
  );
  // No light uniforms are collected for a lightless scene.
  assert.equal(renderer._dirCount, 0);
  assert.equal(renderer._pointCount, 0);
});

test('WebGLRenderer: degenerate inputs never throw', async () => {
  const deps = await importRendererDeps();
  const gl = createMockGL();
  const canvas = createMockCanvas(gl);
  const renderer = new deps.WebGLRenderer({ canvas });

  const scene = new Scene();
  const camera = new PerspectiveCamera(60, 1, 0.1, 100);

  // Empty scene renders cleanly.
  renderer.render(scene, camera);
  assert.equal(renderer.info.render.calls, 0);

  // Mesh without geometry / material, sprite without scale, light at the
  // origin pointing at its own target (degenerate direction).
  const brokenMesh = new Mesh();
  scene.add(brokenMesh);
  const emptyMesh = new Mesh(makeQuadGeometry());
  scene.add(emptyMesh);

  const dirAtOrigin = new DirectionalLight(0xffffff, 1);
  dirAtOrigin.position.set(0, 0, 0); // direction falls back to (0,1,0)
  dirAtOrigin.castShadow = true;
  scene.add(dirAtOrigin);

  renderer.shadowMap.enabled = true;
  renderer.render(scene, camera); // must not throw
  assert.ok(renderer.info.render.frame >= 2);

  // render() with missing arguments is a no-op, not a crash.
  renderer.render(null, camera);
  renderer.render(scene, null);
});