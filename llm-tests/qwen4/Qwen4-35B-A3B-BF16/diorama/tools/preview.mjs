// Offline preview renderer: builds the diorama scene in Node, software-rasterizes
// it with the default three-quarter overhead camera, and writes a PNG so the
// composition / scale / cutaway / motion can be inspected without a browser.
//
// Usage: node tools/preview.mjs [--t 0] [--out out/preview.png] [--w 900 --h 560]
//        [--ss 2] [--fov 42] [--cam x,y,z] [--target x,y,z]

import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { buildScene } from '../src/scene.js';
import { Rasterizer } from './raster.js';
import { encodePNG } from './png.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function arg(name, def) {
  const i = process.argv.indexOf('--' + name);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : def;
}
const num = (name, def) => Number(arg(name, def));

const T = num('t', 0);
const OUT = path.resolve(ROOT, arg('out', 'out/preview.png'));
const W = num('w', 900), H = num('h', 560), SS = num('ss', 2);
const FOV = (num('fov', 42) * Math.PI) / 180;
const camPos = arg('cam', '72,54,72').split(',').map(Number);
const target = arg('target', '0,-11,0').split(',').map(Number);

// --- build scene & animate to time T ---------------------------------------
const { scene, parts } = buildScene();
if (typeof parts.update === 'function') parts.update(T);
scene.updateMatrixWorld(true);

// --- camera ------------------------------------------------------------------
const camera = new THREE.PerspectiveCamera(FOV, W / H, 0.5, 600);
camera.position.set(...camPos);
camera.up.set(0, 1, 0);
camera.lookAt(...target);
camera.updateMatrixWorld(true);
const view = camera.matrixWorldInverse.copy(camera.matrixWorld).invert();

// --- lighting (world space) --------------------------------------------------
const norm = (v) => { const l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; };
const LIGHTS = [
  { dir: norm([0.45, 1.0, 0.35]), col: [1.0, 0.80, 0.58], int: 1.25 }, // warm key (street/sodium)
  { dir: norm([-0.55, 0.55, -0.5]), col: [0.42, 0.60, 1.0], int: 0.55 }, // cool fill (station)
];
const AMBIENT = [0.10, 0.12, 0.17];
const SKY = [0.05, 0.07, 0.11];
const GROUND = [0.07, 0.05, 0.03];

function shade(nx, ny, nz, albedo, emissive, isBasic) {
  if (isBasic) return [albedo[0], albedo[1], albedo[2]];
  let r = AMBIENT[0], g = AMBIENT[1], b = AMBIENT[2];
  // hemispheric
  const up = Math.max(0, ny), dn = Math.max(0, -ny);
  r += SKY[0] * up + GROUND[0] * dn; g += SKY[1] * up + GROUND[1] * dn; b += SKY[2] * up + GROUND[2] * dn;
  for (const L of LIGHTS) {
    const d = Math.max(0, nx * L.dir[0] + ny * L.dir[1] + nz * L.dir[2]) * L.int;
    r += albedo[0] * L.col[0] * d; g += albedo[1] * L.col[1] * d; b += albedo[2] * L.col[2] * d;
  }
  return [r + emissive[0], g + emissive[1], b + emissive[2]];
}

// --- gather triangles --------------------------------------------------------
const tris = [];
const v = new THREE.Vector3(), n = new THREE.Vector3();
const nm = new THREE.Matrix3();
const iMat = new THREE.Matrix4();
const world = new THREE.Matrix4();

function emitTriangle(p, nn, colArr, isBasic, albedo, emissive) {
  // p: [local positions x3], transform to view; shade per-vertex
  const vp = [];
  for (let k = 0; k < 3; k++) {
    v.set(p[k * 3], p[k * 3 + 1], p[k * 3 + 2]).applyMatrix4(world);
    n.set(nn[k * 3], nn[k * 3 + 1], nn[k * 3 + 2]).applyMatrix3(nm).normalize();
    const c = shade(n.x, n.y, n.z, albedo, emissive, isBasic);
    const view_p = v.clone().applyMatrix4(view);
    vp.push([view_p.x, view_p.y, view_p.z], c);
  }
  // reorganize: vp currently [pos,col] pairs -> split
  const V = [], C = [];
  for (let k = 0; k < 3; k++) { V.push(vp[k * 2]); C.push(vp[k * 2 + 1]); }
  tris.push({ v: V, c: C });
}

function materialInfo(mat) {
  const isBasic = !!mat.isMeshBasicMaterial;
  const col = mat.color ? mat.color : { r: 1, g: 1, b: 1 };
  const albedo = [col.r, col.g, col.b];
  let emissive = [0, 0, 0];
  if (isBasic) emissive = [0, 0, 0];
  else if (mat.emissive) {
    const ei = mat.emissiveIntensity != null ? mat.emissiveIntensity : 1;
    emissive = [mat.emissive.r * ei, mat.emissive.g * ei, mat.emissive.b * ei];
  }
  return { isBasic, albedo, emissive };
}

function drawMesh(mesh) {
  const geo = mesh.geometry;
  if (!geo || !geo.getAttribute || !geo.getAttribute('position')) return;
  const pos = geo.getAttribute('position');
  const nrmAttr = geo.getAttribute('normal');
  const index = geo.getIndex();
  const mat = mesh.material;
  const mats = Array.isArray(mat) ? mat : [mat];
  const groups = (geo.groups && geo.groups.length) ? geo.groups : [{ start: 0, count: index ? index.count : pos.count, materialIndex: 0 }];

  world.copy(mesh.matrixWorld);
  nm.getNormalMatrix(world);

  const drawTri = (start, count, m) => {
    const { isBasic, albedo, emissive } = materialInfo(m);
    const P = new Float32Array(9), Nn = new Float32Array(9);
    for (let t = 0; t < count; t += 3) {
      for (let k = 0; k < 3; k++) {
        const vi = index ? index.getX(start + t + k) : start + t + k;
        P[k * 3] = pos.getX(vi); P[k * 3 + 1] = pos.getY(vi); P[k * 3 + 2] = pos.getZ(vi);
        if (nrmAttr) { Nn[k * 3] = nrmAttr.getX(vi); Nn[k * 3 + 1] = nrmAttr.getY(vi); Nn[k * 3 + 2] = nrmAttr.getZ(vi); }
        else { Nn[k * 3 + 1] = 1; }
      }
      emitTriangle(P, Nn, null, isBasic, albedo, emissive);
    }
  };

  for (const gr of groups) {
    const m = mats[gr.materialIndex] || mats[0];
    drawTri(gr.start, gr.count, m);
  }
}

function drawInstanced(mesh) {
  const geo = mesh.geometry;
  const pos = geo.getAttribute('position');
  const nrmAttr = geo.getAttribute('normal');
  const index = geo.getIndex();
  const mat = mesh.material;
  const { isBasic, albedo, emissive } = materialInfo(mat);
  const count = mesh.count;
  const P = new Float32Array(9), Nn = new Float32Array(9);
  for (let inst = 0; inst < count; inst++) {
    mesh.getMatrixAt(inst, iMat);
    world.multiplyMatrices(mesh.matrixWorld, iMat);
    nm.getNormalMatrix(world);
    const idxCount = index ? index.count : pos.count;
    for (let t = 0; t < idxCount; t += 3) {
      for (let k = 0; k < 3; k++) {
        const vi = index ? index.getX(t + k) : t + k;
        P[k * 3] = pos.getX(vi); P[k * 3 + 1] = pos.getY(vi); P[k * 3 + 2] = pos.getZ(vi);
        if (nrmAttr) { Nn[k * 3] = nrmAttr.getX(vi); Nn[k * 3 + 1] = nrmAttr.getY(vi); Nn[k * 3 + 2] = nrmAttr.getZ(vi); }
        else { Nn[k * 3 + 1] = 1; }
      }
      emitTriangle(P, Nn, null, isBasic, albedo, emissive);
    }
  }
}

const t0 = Date.now();
scene.traverse((o) => {
  if (o.isInstancedMesh) drawInstanced(o);
  else if (o.isMesh) drawMesh(o);
});
const buildMs = Date.now() - t0;

// --- rasterize ---------------------------------------------------------------
const rast = new Rasterizer(W, H, { near: 0.5, fovY: FOV, ss: SS });
rast.clear([0.015, 0.022, 0.04], [0.006, 0.008, 0.016]);
rast.drawTriangles(tris);
const rgba = rast.toRGBA(2.2);

mkdirSync(path.dirname(OUT), { recursive: true });
const { writeFileSync } = await import('node:fs');
writeFileSync(OUT, encodePNG(W, H, rgba));
console.log(`preview: ${W}x${H} ss${SS}  t=${T}s  tris=${tris.length}  sceneBuild=${buildMs}ms  -> ${path.relative(ROOT, OUT)}`);