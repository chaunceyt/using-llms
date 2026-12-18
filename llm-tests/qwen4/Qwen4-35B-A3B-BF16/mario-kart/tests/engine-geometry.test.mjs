// engine-geometry.test.mjs — tests for vendor/three geometries, textures,
// materials, and BufferGeometryUtils (A1, §7).
// Imports submodule files DIRECTLY (never the entry module).

import test from 'node:test';
import assert from 'node:assert/strict';

import { BufferAttribute } from '../vendor/three/geometries/BufferAttribute.js';
import { BufferGeometry } from '../vendor/three/geometries/BufferGeometry.js';
import { BoxGeometry } from '../vendor/three/geometries/BoxGeometry.js';
import { PlaneGeometry } from '../vendor/three/geometries/PlaneGeometry.js';
import { SphereGeometry } from '../vendor/three/geometries/SphereGeometry.js';
import { CylinderGeometry } from '../vendor/three/geometries/CylinderGeometry.js';
import { ConeGeometry } from '../vendor/three/geometries/ConeGeometry.js';
import { TorusGeometry } from '../vendor/three/geometries/TorusGeometry.js';
import { RingGeometry } from '../vendor/three/geometries/RingGeometry.js';
import { CircleGeometry } from '../vendor/three/geometries/CircleGeometry.js';
import { PolyhedronGeometry } from '../vendor/three/geometries/PolyhedronGeometry.js';
import { TetrahedronGeometry } from '../vendor/three/geometries/TetrahedronGeometry.js';
import { OctahedronGeometry } from '../vendor/three/geometries/OctahedronGeometry.js';
import { IcosahedronGeometry } from '../vendor/three/geometries/IcosahedronGeometry.js';
import { DodecahedronGeometry } from '../vendor/three/geometries/DodecahedronGeometry.js';
import { TubeGeometry } from '../vendor/three/geometries/TubeGeometry.js';
import { CatmullRomCurve3 } from '../vendor/three/curves/CatmullRomCurve3.js';
import { Vector3 } from '../vendor/three/math/Vector3.js';
import { Color } from '../vendor/three/math/Color.js';
import { Matrix4 } from '../vendor/three/math/Matrix4.js';
import { mergeGeometries } from '../vendor/three/utils/BufferGeometryUtils.js';
import { Material } from '../vendor/three/materials/Material.js';
import { MeshBasicMaterial } from '../vendor/three/materials/MeshBasicMaterial.js';
import { MeshPhongMaterial } from '../vendor/three/materials/MeshPhongMaterial.js';
import { MeshStandardMaterial } from '../vendor/three/materials/MeshStandardMaterial.js';
import { ShaderMaterial } from '../vendor/three/materials/ShaderMaterial.js';
import { SpriteMaterial } from '../vendor/three/materials/SpriteMaterial.js';
import { Texture } from '../vendor/three/textures/Texture.js';
import { CanvasTexture } from '../vendor/three/textures/CanvasTexture.js';
import { DataTexture } from '../vendor/three/textures/DataTexture.js';
import {
  FrontSide, ClampToEdgeWrapping, LinearFilter, LinearMipmapLinearFilter,
  NearestFilter, NormalBlending,
} from '../vendor/three/constants.js';

const FTOL = 1e-5; // Float32Array storage tolerance for unit-scale values

function almost(a, b, eps = 1e-9) {
  return Math.abs(a - b) <= eps;
}

// ---------------------------------------------------------------------------
// BufferAttribute
// ---------------------------------------------------------------------------

test('BufferAttribute wraps plain arrays as Float32Array', () => {
  const attr = new BufferAttribute([1, 2, 3, 4, 5, 6], 3);
  assert.ok(attr.array instanceof Float32Array);
  assert.equal(attr.itemSize, 3);
  assert.equal(attr.count, 2);
  assert.equal(attr.getX(1), 4);
  attr.setX(0, 9);
  assert.equal(attr.getX(0), 9);
  attr.setXYZ(0, 7, 8, 9);
  assert.equal(attr.getX(0), 7);
  assert.equal(attr.getY(0), 8);
  assert.equal(attr.getZ(0), 9);
  const c = attr.clone();
  c.setX(0, 0);
  assert.equal(attr.getX(0), 7); // independent
});

// ---------------------------------------------------------------------------
// BufferGeometry — attributes, index, normals, transforms
// ---------------------------------------------------------------------------

test('BufferGeometry setAttribute/getAttribute/deleteAttribute', () => {
  const g = new BufferGeometry();
  assert.equal(g.getAttribute('position'), undefined);
  assert.equal(g.hasAttribute('position'), false);

  const attr = new BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3);
  g.setAttribute('position', attr);
  assert.equal(g.getAttribute('position'), attr);
  assert.equal(g.attributes.position, attr);
  assert.equal(g.hasAttribute('position'), true);

  g.deleteAttribute('position');
  assert.equal(g.hasAttribute('position'), false);
});

test('BufferGeometry setIndex wraps in BufferAttribute with promotion', () => {
  const g = new BufferGeometry();
  g.setIndex([0, 1, 2]);
  assert.ok(g.index.isBufferAttribute);
  assert.equal(g.index.itemSize, 1);
  assert.equal(g.index.count, 3);
  assert.ok(g.index.array instanceof Uint16Array);
  assert.equal(g.getIndex(), g.index);

  // Uint32 promotion past 65535.
  const big = new BufferGeometry();
  const arr = [];
  for (let i = 0; i <= 70000; i++) arr.push(i);
  big.setIndex(arr);
  assert.ok(big.index.array instanceof Uint32Array);
  assert.equal(big.index.count, 70001);

  // null clears.
  g.setIndex(null);
  assert.equal(g.index, null);
});

test('BufferGeometry.computeVertexNormals: indexed plane → unit +Z normals', () => {
  const g = new PlaneGeometry(2, 2, 1, 1);
  // Zero out existing normals, recompute.
  g.getAttribute('normal').array.fill(0);
  g.computeVertexNormals();
  const n = g.getAttribute('normal');
  for (let i = 0; i < n.count; i++) {
    assert.ok(almost(n.getX(i), 0, FTOL), `x ${i}`);
    assert.ok(almost(n.getY(i), 0, FTOL), `y ${i}`);
    assert.ok(almost(n.getZ(i), 1, FTOL), `z ${i}`);
  }
});

test('BufferGeometry.computeVertexNormals: non-indexed triangle → unit face normal', () => {
  const g = new BufferGeometry();
  // Triangle in the XZ plane, CCW seen from +Y → normal +Y.
  // (B-A)×(C-A) with A=(0,0,0), B=(0,0,1), C=(1,0,0) is (0,0,1)×(1,0,0)=(0,1,0).
  g.setAttribute('position', new BufferAttribute([
    0, 0, 0,
    0, 0, 1,
    1, 0, 0,
  ], 3));
  g.computeVertexNormals();
  const n = g.getAttribute('normal');
  for (let i = 0; i < n.count; i++) {
    assert.ok(almost(n.getX(i), 0, FTOL));
    assert.ok(almost(n.getY(i), 1, FTOL));
    assert.ok(almost(n.getZ(i), 0, FTOL));
  }
});

test('BufferGeometry.translate / rotateZ / scale / applyMatrix4 / center', () => {
  function tri() {
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute([
      1, 0, 0,
      0, 1, 0,
      -1, 0, 0,
    ], 3));
    return g;
  }

  // translate
  let g = tri();
  g.translate(5, -2, 3);
  let p = g.getAttribute('position');
  assert.ok(almost(p.getX(0), 6) && almost(p.getY(0), -2) && almost(p.getZ(0), 3));

  // rotateZ(π/2): (1,0) → (0,1); (0,1) → (-1,0)
  g = tri();
  g.rotateZ(Math.PI / 2);
  p = g.getAttribute('position');
  assert.ok(almost(p.getX(0), 0, FTOL) && almost(p.getY(0), 1, FTOL));
  assert.ok(almost(p.getX(1), -1, FTOL) && almost(p.getY(1), 0, FTOL));

  // scale(x, y, z)
  g = tri();
  g.scale(2, 3, 4);
  p = g.getAttribute('position');
  assert.ok(almost(p.getX(0), 2) && almost(p.getY(1), 3));

  // scale(vector)
  g = tri();
  g.scale(new Vector3(-1, 1, 1));
  p = g.getAttribute('position');
  assert.ok(almost(p.getX(0), -1) && almost(p.getX(2), 1));

  // applyMatrix4 with translation + scale
  g = tri();
  const m = new Matrix4().makeTranslation(10, 0, 0)
    .multiply(new Matrix4().makeScale(0.5, 0.5, 0.5));
  g.applyMatrix4(m);
  p = g.getAttribute('position');
  assert.ok(almost(p.getX(0), 10.5) && almost(p.getX(2), 9.5));

  // center(): bounds midpoint → origin
  g = tri();
  g.translate(4, 6, 8);
  g.center();
  g.computeBoundingBox();
  assert.ok(almost(g.boundingBox.min.x + g.boundingBox.max.x, 0, FTOL));
  assert.ok(almost(g.boundingBox.min.y + g.boundingBox.max.y, 0, FTOL));
  assert.ok(almost(g.boundingBox.min.z + g.boundingBox.max.z, 0, FTOL));
});

test('BufferGeometry transforms normals too (applyMatrix4)', () => {
  const g = new PlaneGeometry(2, 2);
  // Rotate +90° about Y: +Z normal → +X.
  g.rotateY(Math.PI / 2);
  const n = g.getAttribute('normal');
  for (let i = 0; i < n.count; i++) {
    assert.ok(almost(n.getX(i), 1, FTOL), `x ${i}`);
    assert.ok(almost(n.getY(i), 0, FTOL), `y ${i}`);
    assert.ok(almost(n.getZ(i), 0, FTOL), `z ${i}`);
  }
});

test('BufferGeometry bounding volumes and dispose/clone', () => {
  const g = new BoxGeometry(2, 4, 6);
  const bb = g.computeBoundingBox();
  assert.ok(almost(bb.min.x, -1) && almost(bb.max.x, 1));
  assert.ok(almost(bb.min.y, -2) && almost(bb.max.y, 2));
  assert.ok(almost(bb.min.z, -3) && almost(bb.max.z, 3));

  const bs = g.computeBoundingSphere();
  assert.ok(almost(bs.radius, Math.sqrt(1 + 4 + 9), 1e-4));

  g.dispose();
  assert.equal(g.disposed, true);

  const c = g.clone();
  assert.notEqual(c, g);
  assert.equal(c.getAttribute('position').count, g.getAttribute('position').count);
  c.getAttribute('position').setX(0, 999);
  assert.notEqual(g.getAttribute('position').getX(0), 999); // independent arrays
  assert.equal(c.index.count, g.index.count);
});

test('BufferGeometry groups and drawRange', () => {
  const g = new BufferGeometry();
  g.addGroup(0, 10, 0);
  g.addGroup(10, 5, 1);
  assert.equal(g.groups.length, 2);
  assert.equal(g.groups[1].materialIndex, 1);
  g.clearGroups();
  assert.equal(g.groups.length, 0);
  g.setDrawRange(2, 8);
  assert.equal(g.drawRange.start, 2);
  assert.equal(g.drawRange.count, 8);
});

// ---------------------------------------------------------------------------
// PlaneGeometry / BoxGeometry
// ---------------------------------------------------------------------------

test('PlaneGeometry(2,2): bounds, normals +Z, UVs, indices', () => {
  const g = new PlaneGeometry(2, 2);
  const p = g.getAttribute('position');
  assert.equal(p.count, 4);
  g.computeBoundingBox();
  assert.ok(almost(g.boundingBox.min.x, -1) && almost(g.boundingBox.max.x, 1));
  assert.ok(almost(g.boundingBox.min.y, -1) && almost(g.boundingBox.max.y, 1));
  assert.ok(almost(g.boundingBox.min.z, 0) && almost(g.boundingBox.max.z, 0));

  const n = g.getAttribute('normal');
  for (let i = 0; i < n.count; i++) {
    assert.ok(almost(n.getZ(i), 1, FTOL));
  }

  const uv = g.getAttribute('uv');
  let uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity;
  for (let i = 0; i < uv.count; i++) {
    uMin = Math.min(uMin, uv.getX(i)); uMax = Math.max(uMax, uv.getX(i));
    vMin = Math.min(vMin, uv.getY(i)); vMax = Math.max(vMax, uv.getY(i));
  }
  assert.ok(almost(uMin, 0) && almost(uMax, 1) && almost(vMin, 0) && almost(vMax, 1));

  assert.equal(g.index.count, 6);
  // All indices in range.
  for (let i = 0; i < g.index.count; i++) {
    assert.ok(g.index.array[i] >= 0 && g.index.array[i] < p.count);
  }
});

test('BoxGeometry(2,1,0.5): bounds, vertex layout, per-face outward normals, groups', () => {
  const g = new BoxGeometry(2, 1, 0.5);
  const p = g.getAttribute('position');
  assert.equal(p.count, 24); // 4 per face × 6 faces (1 segment each)
  g.computeBoundingBox();
  assert.ok(almost(g.boundingBox.min.x, -1) && almost(g.boundingBox.max.x, 1));
  assert.ok(almost(g.boundingBox.min.y, -0.5) && almost(g.boundingBox.max.y, 0.5));
  assert.ok(almost(g.boundingBox.min.z, -0.25) && almost(g.boundingBox.max.z, 0.25));

  assert.equal(g.index.count, 36);
  assert.equal(g.groups.length, 6);

  // Every vertex lies on the box surface, and its normal points outward
  // (normal · vertex-component-sign agrees with the dominant axis).
  const n = g.getAttribute('normal');
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
    const nx = n.getX(i), ny = n.getY(i), nz = n.getZ(i);
    // Unit normal.
    assert.ok(almost(nx * nx + ny * ny + nz * nz, 1, FTOL), `normal ${i} unit`);
    // Exactly one normal component is ±1.
    const abs = [Math.abs(nx), Math.abs(ny), Math.abs(nz)];
    const big = abs.indexOf(Math.max(...abs));
    assert.ok(almost(abs[big], 1, FTOL), `normal ${i} axis-aligned`);
    // Outward: normal component sign matches the vertex's dominant coordinate.
    const comp = [x, y, z];
    assert.ok(comp[big] * (big === 0 ? nx : big === 1 ? ny : nz) > 0, `normal ${i} outward`);
    // Vertex on surface: dominant coordinate at ±half-extent.
    const half = [1, 0.5, 0.25];
    assert.ok(almost(Math.abs(comp[big]), half[big], FTOL), `vertex ${i} on surface`);
  }
});

// ---------------------------------------------------------------------------
// Sphere / Cylinder / Cone / Torus / Ring / Circle
// ---------------------------------------------------------------------------

test('SphereGeometry(1,16,12): all vertices on unit sphere, index count, normals radial', () => {
  const g = new SphereGeometry(1, 16, 12);
  const p = g.getAttribute('position');
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
    assert.ok(almost(Math.sqrt(x * x + y * y + z * z), 1, FTOL), `vertex ${i} on sphere`);
  }
  // 16×12 grid; each pole row loses one triangle per column (2 × 16 × 3 indices).
  assert.equal(g.index.count, 16 * 12 * 6 - 2 * 16 * 3);

  const n = g.getAttribute('normal');
  for (let i = 0; i < n.count; i++) {
    const dot = n.getX(i) * p.getX(i) + n.getY(i) * p.getY(i) + n.getZ(i) * p.getZ(i);
    assert.ok(almost(dot, 1, FTOL), `normal ${i} radial outward`);
  }

  g.computeBoundingBox();
  assert.ok(almost(g.boundingBox.min.y, -1, FTOL) && almost(g.boundingBox.max.y, 1, FTOL));

  // Scaled sphere: radius 2.5.
  const g2 = new SphereGeometry(2.5, 8, 6);
  const p2 = g2.getAttribute('position');
  for (let i = 0; i < p2.count; i++) {
    const x = p2.getX(i), y = p2.getY(i), z = p2.getZ(i);
    assert.ok(almost(Math.sqrt(x * x + y * y + z * z), 2.5, FTOL));
  }
});

test('CylinderGeometry(1,1,2,16,1,false): bounds, caps, index count, groups', () => {
  const g = new CylinderGeometry(1, 1, 2, 16, 1, false);
  g.computeBoundingBox();
  assert.ok(almost(g.boundingBox.min.y, -1) && almost(g.boundingBox.max.y, 1));
  assert.ok(almost(g.boundingBox.min.x, -1, FTOL) && almost(g.boundingBox.max.x, 1, FTOL));
  assert.ok(almost(g.boundingBox.min.z, -1, FTOL) && almost(g.boundingBox.max.z, 1, FTOL));

  // Torso 16×6 + two cap fans 16×3 each.
  assert.equal(g.index.count, 16 * 6 + 2 * 16 * 3);
  assert.equal(g.groups.length, 3);

  // Cap centers exist at y = ±1 with normal ±Y.
  const p = g.getAttribute('position');
  const n = g.getAttribute('normal');
  let topCenter = -1;
  let bottomCenter = -1;
  for (let i = 0; i < p.count; i++) {
    if (almost(p.getX(i), 0, FTOL) && almost(p.getZ(i), 0, FTOL)) {
      if (almost(p.getY(i), 1, FTOL)) topCenter = i;
      if (almost(p.getY(i), -1, FTOL)) bottomCenter = i;
    }
  }
  assert.ok(topCenter >= 0 && bottomCenter >= 0, 'cap centers present');
  assert.ok(almost(n.getY(topCenter), 1, FTOL));
  assert.ok(almost(n.getY(bottomCenter), -1, FTOL));
});

test('CylinderGeometry radiusTop taper + openEnded', () => {
  const g = new CylinderGeometry(0.5, 1, 2, 8, 1, true); // cone-ish frustum, no caps
  const p = g.getAttribute('position');
  // No cap-center vertices (radius check: no vertex at x=z=0 except none).
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), z = p.getZ(i);
    assert.ok(!(almost(x, 0, FTOL) && almost(z, 0, FTOL)), 'openEnded has no axis vertices');
  }
  assert.equal(g.index.count, 8 * 6); // torso only
  assert.equal(g.groups.length, 1);
});

test('ConeGeometry is a CylinderGeometry with radiusTop = 0', () => {
  const cone = new ConeGeometry(1, 2, 12);
  const cyl = new CylinderGeometry(0, 1, 2, 12);
  assert.equal(cone.getAttribute('position').count, cyl.getAttribute('position').count);
  assert.equal(cone.index.count, cyl.index.count);
  cone.computeBoundingBox();
  assert.ok(almost(cone.boundingBox.min.y, -1) && almost(cone.boundingBox.max.y, 1));
  assert.equal(cone.type, 'ConeGeometry');
});

test('TorusGeometry(1,0.4,12,24): ring distance, bounds, index count, outward normals', () => {
  const R = 1, r = 0.4;
  const g = new TorusGeometry(R, r, 12, 24);
  const p = g.getAttribute('position');
  assert.equal(g.index.count, 24 * 12 * 6);

  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
    // Distance from the ring centerline circle (radius R in XY plane) = r.
    const d = Math.sqrt((Math.sqrt(x * x + y * y) - R) ** 2 + z * z);
    assert.ok(almost(d, r, 1e-4), `vertex ${i} torus distance ${d}`);
  }

  g.computeBoundingBox();
  assert.ok(almost(g.boundingBox.min.x, -(R + r), 1e-4) && almost(g.boundingBox.max.x, R + r, 1e-4));
  assert.ok(almost(g.boundingBox.min.y, -(R + r), 1e-4) && almost(g.boundingBox.max.y, R + r, 1e-4));
  assert.ok(almost(g.boundingBox.min.z, -r, 1e-4) && almost(g.boundingBox.max.z, r, 1e-4));

  // Normals point away from the centerline.
  const n = g.getAttribute('normal');
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
    const ringLen = Math.sqrt(x * x + y * y) || 1;
    const cx = (x / ringLen) * R, cy = (y / ringLen) * R, cz = 0;
    const dx = x - cx, dy = y - cy, dz = z - cz;
    const len = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
    const dot = (n.getX(i) * dx + n.getY(i) * dy + n.getZ(i) * dz) / len;
    assert.ok(dot > 0.999, `normal ${i} outward (dot ${dot})`);
  }
});

test('RingGeometry(0.5,1,16,4): annulus bounds, +Z normals, inner radius, index count', () => {
  const g = new RingGeometry(0.5, 1, 16, 4);
  const p = g.getAttribute('position');
  assert.equal(g.index.count, 16 * 4 * 6);

  let minR = Infinity;
  let maxR = 0;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
    assert.ok(almost(z, 0, FTOL), 'flat in Z');
    const r = Math.sqrt(x * x + y * y);
    minR = Math.min(minR, r);
    maxR = Math.max(maxR, r);
  }
  assert.ok(almost(minR, 0.5, FTOL), `inner radius ${minR}`);
  assert.ok(almost(maxR, 1, FTOL), `outer radius ${maxR}`);

  const n = g.getAttribute('normal');
  for (let i = 0; i < n.count; i++) {
    assert.ok(almost(n.getZ(i), 1, FTOL), `normal ${i} +Z`);
  }
});

test('CircleGeometry(1,16): center + rim layout, fan indices, +Z normals', () => {
  const g = new CircleGeometry(1, 16);
  const p = g.getAttribute('position');
  assert.equal(p.count, 1 + (16 + 1)); // center + rim (rim duplicated at seam)
  assert.equal(g.index.count, 16 * 3);

  // Vertex 0 is the center.
  assert.ok(almost(p.getX(0), 0, FTOL) && almost(p.getY(0), 0, FTOL));

  const n = g.getAttribute('normal');
  for (let i = 0; i < n.count; i++) {
    assert.ok(almost(n.getZ(i), 1, FTOL));
  }

  g.computeBoundingBox();
  assert.ok(almost(g.boundingBox.max.x, 1, FTOL) && almost(g.boundingBox.min.x, -1, FTOL));
});

// ---------------------------------------------------------------------------
// Polyhedra — radius, face counts, outward normals
// ---------------------------------------------------------------------------

const POLYHEDRA = [
  ['TetrahedronGeometry', TetrahedronGeometry, 4, 16],
  ['OctahedronGeometry', OctahedronGeometry, 8, 32],
  ['IcosahedronGeometry', IcosahedronGeometry, 20, 80],
  ['DodecahedronGeometry', DodecahedronGeometry, 36, 144],
];

for (const [name, Cls, trisDetail0, trisDetail1] of POLYHEDRA) {
  test(`${name}: vertices on sphere, face counts, outward flat normals`, () => {
    const radius = 1.7;

    const g0 = new Cls(radius, 0);
    const p0 = g0.getAttribute('position');
    assert.equal(g0.index, null, 'detail 0 is non-indexed');
    assert.equal(p0.count, trisDetail0 * 3);
    for (let i = 0; i < p0.count; i++) {
      const x = p0.getX(i), y = p0.getY(i), z = p0.getZ(i);
      assert.ok(almost(Math.sqrt(x * x + y * y + z * z), radius, FTOL), `vertex ${i} at radius`);
    }

    // Flat normals: constant per triangle, unit length, outward (dot with
    // the face centroid > 0 — the solid is origin-centered).
    const n0 = g0.getAttribute('normal');
    for (let t = 0; t < trisDetail0; t++) {
      const cx = (p0.getX(t * 3) + p0.getX(t * 3 + 1) + p0.getX(t * 3 + 2)) / 3;
      const cy = (p0.getY(t * 3) + p0.getY(t * 3 + 1) + p0.getY(t * 3 + 2)) / 3;
      const cz = (p0.getZ(t * 3) + p0.getZ(t * 3 + 1) + p0.getZ(t * 3 + 2)) / 3;
      for (let k = 0; k < 3; k++) {
        const i = t * 3 + k;
        const nx = n0.getX(i), ny = n0.getY(i), nz = n0.getZ(i);
        assert.ok(almost(Math.sqrt(nx * nx + ny * ny + nz * nz), 1, FTOL), 'unit normal');
        assert.ok(nx * cx + ny * cy + nz * cz > 0, `triangle ${t} normal outward`);
      }
    }

    // Detail 1 subdivides: 4× triangles, still on the sphere, smooth normals.
    const g1 = new Cls(radius, 1);
    const p1 = g1.getAttribute('position');
    assert.equal(p1.count, trisDetail1 * 3);
    for (let i = 0; i < p1.count; i += 7) { // sparse check
      const x = p1.getX(i), y = p1.getY(i), z = p1.getZ(i);
      assert.ok(almost(Math.sqrt(x * x + y * y + z * z), radius, FTOL), `detail-1 vertex ${i}`);
    }
  });
}

test('PolyhedronGeometry base class: custom vertices/indices', () => {
  // A single triangle face at unit radius scale... use a tiny tetra-like set:
  // vertices + one triangle index → 1 face.
  const g = new PolyhedronGeometry(
    [1, 1, 1, -1, -1, 1, -1, 1, -1], // 3 vertices → 1 triangle
    [0, 1, 2],
    2, 0,
  );
  const p = g.getAttribute('position');
  assert.equal(p.count, 3);
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
    assert.ok(almost(Math.sqrt(x * x + y * y + z * z), 2, FTOL));
  }
});

// ---------------------------------------------------------------------------
// TubeGeometry
// ---------------------------------------------------------------------------

function straightCurve() {
  return new CatmullRomCurve3([
    new Vector3(0, 0, 0),
    new Vector3(10, 0, 0),
  ], false, 'centripetal');
}

function circleCurve(radius = 4) {
  const pts = [];
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    pts.push(new Vector3(Math.cos(a) * radius, 0, Math.sin(a) * radius));
  }
  return new CatmullRomCurve3(pts, true, 'centripetal');
}

test('TubeGeometry along a straight line: exact radial geometry, bounds, counts', () => {
  const g = new TubeGeometry(straightCurve(), 32, 0.3, 8, false);
  const p = g.getAttribute('position');

  // (tubularSegments+1) × (radialSegments+1) vertices.
  assert.equal(p.count, 33 * 9);
  assert.equal(g.index.count, 32 * 8 * 6);

  // Every vertex lies exactly `radius` from the X axis.
  for (let i = 0; i < p.count; i++) {
    const y = p.getY(i), z = p.getZ(i);
    assert.ok(almost(Math.sqrt(y * y + z * z), 0.3, 1e-4), `vertex ${i} radial dist`);
  }

  // Normals are radial (no X component).
  const n = g.getAttribute('normal');
  for (let i = 0; i < n.count; i++) {
    assert.ok(almost(n.getX(i), 0, 1e-4), `normal ${i} perpendicular to axis`);
    const y = n.getY(i), z = n.getZ(i);
    assert.ok(almost(Math.sqrt(y * y + z * z), 1, 1e-4), 'unit normal');
  }

  g.computeBoundingBox();
  assert.ok(almost(g.boundingBox.min.x, 0, 1e-3) && almost(g.boundingBox.max.x, 10, 1e-3));
  assert.ok(almost(g.boundingBox.min.y, -0.3, 1e-3) && almost(g.boundingBox.max.y, 0.3, 1e-3));

  // Normals point outward: normal · (vertex - axis point) > 0.99. The axis
  // point nearest vertex (x, y, z) on the X-aligned centerline is (x, 0, 0),
  // so the radial vector is (0, y, z).
  for (let i = 0; i < p.count; i++) {
    const dy = p.getY(i), dz = p.getZ(i);
    const len = Math.sqrt(dy * dy + dz * dz) || 1;
    const dot = (n.getY(i) * dy + n.getZ(i) * dz) / len;
    assert.ok(dot > 0.99, `normal ${i} outward (dot ${dot})`);
  }
});

test('TubeGeometry closed curve: seamless (last ring == first ring)', () => {
  const tubular = 48;
  const radial = 10;
  const g = new TubeGeometry(circleCurve(4), tubular, 0.5, radial, true);
  const p = g.getAttribute('position');
  const n = g.getAttribute('normal');

  const rowSize = radial + 1;
  let maxPosDiff = 0;
  let maxNormalDiff = 0;
  for (let j = 0; j <= radial; j++) {
    const a = j; // ring 0
    const b = tubular * rowSize + j; // last ring
    const dx = p.getX(a) - p.getX(b);
    const dy = p.getY(a) - p.getY(b);
    const dz = p.getZ(a) - p.getZ(b);
    maxPosDiff = Math.max(maxPosDiff, Math.sqrt(dx * dx + dy * dy + dz * dz));
    const nx = n.getX(a) - n.getX(b);
    const ny = n.getY(a) - n.getY(b);
    const nz = n.getZ(a) - n.getZ(b);
    maxNormalDiff = Math.max(maxNormalDiff, Math.sqrt(nx * nx + ny * ny + nz * nz));
  }
  assert.ok(maxPosDiff < 1e-4, `seam position gap ${maxPosDiff}`);
  assert.ok(maxNormalDiff < 1e-4, `seam normal gap ${maxNormalDiff}`);
});

test('TubeGeometry on a curve: vertices stay `radius` from the centerline', () => {
  const curve = circleCurve(4);
  const g = new TubeGeometry(curve, 64, 0.25, 6, true);
  const p = g.getAttribute('position');

  // Dense centerline samples for nearest-point distance.
  const M = 2000;
  const samples = [];
  for (let i = 0; i < M; i++) samples.push(curve.getPoint(i / M));

  let worstErr = 0;
  for (let i = 0; i < p.count; i += 3) { // sparse
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
    let best = Infinity;
    for (const s of samples) {
      const dx = x - s.x, dy = y - s.y, dz = z - s.z;
      const d = dx * dx + dy * dy + dz * dz;
      if (d < best) best = d;
    }
    worstErr = Math.max(worstErr, Math.abs(Math.sqrt(best) - 0.25));
  }
  assert.ok(worstErr < 5e-3, `centerline distance error ${worstErr}`);
});

test('TubeGeometry.clone preserves path and data', () => {
  const g = new TubeGeometry(straightCurve(), 8, 0.3, 6, false);
  const c = g.clone();
  assert.equal(c.getAttribute('position').count, g.getAttribute('position').count);
  assert.equal(c.index.count, g.index.count);
  assert.ok(c.path instanceof CatmullRomCurve3);
});

// ---------------------------------------------------------------------------
// mergeGeometries
// ---------------------------------------------------------------------------

test('mergeGeometries: counts, attributes, index offsets, groups', () => {
  const box = new BoxGeometry(1, 1, 1); // 24 verts, 36 indices
  const sphere = new SphereGeometry(0.5, 8, 6); // 63 verts, 240 indices

  const merged = mergeGeometries([box, sphere], true);

  assert.equal(merged.getAttribute('position').count, 24 + 63);
  assert.equal(merged.getAttribute('normal').count, 24 + 63);
  assert.equal(merged.getAttribute('uv').count, 24 + 63);
  assert.ok(merged.index.isBufferAttribute);
  assert.equal(merged.index.count, 36 + 240);

  // Index offset: sphere's first index (0) must be shifted by box's 24 verts.
  assert.equal(merged.index.array[36], 24);

  // Groups: one per input, spanning its index range.
  assert.equal(merged.groups.length, 2);
  assert.deepEqual(
    [merged.groups[0].start, merged.groups[0].count, merged.groups[0].materialIndex],
    [0, 36, 0],
  );
  assert.deepEqual(
    [merged.groups[1].start, merged.groups[1].count, merged.groups[1].materialIndex],
    [36, 240, 1],
  );

  // First 24 vertices identical to box's.
  const bp = box.getAttribute('position');
  const mp = merged.getAttribute('position');
  for (let i = 0; i < 24; i++) {
    assert.equal(mp.getX(i), bp.getX(i));
    assert.equal(mp.getY(i), bp.getY(i));
    assert.equal(mp.getZ(i), bp.getZ(i));
  }

  // Without useGroups: no groups.
  const plain = mergeGeometries([box, sphere]);
  assert.equal(plain.groups.length, 0);
});

test('mergeGeometries: non-indexed inputs merge non-indexed', () => {
  function rawTri(offset) {
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute([
      offset, 0, 0,
      offset + 1, 0, 0,
      offset, 1, 0,
    ], 3));
    g.setAttribute('normal', new BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
    g.setAttribute('uv', new BufferAttribute([0, 0, 1, 0, 0, 1], 2));
    return g;
  }
  const merged = mergeGeometries([rawTri(0), rawTri(5)]);
  assert.equal(merged.index, null);
  assert.equal(merged.getAttribute('position').count, 6);
  // Vertex 4 is the first vertex of the second triangle: its u = 1.
  assert.equal(merged.getAttribute('uv').getX(4), 1);
  assert.equal(merged.getAttribute('position').getX(3), 5);
});

test('mergeGeometries: mixed indexed/non-indexed auto-generates indices', () => {
  const box = new BoxGeometry(1, 1, 1); // indexed
  const g = new BufferGeometry(); // non-indexed, same attribute set
  g.setAttribute('position', new BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
  g.setAttribute('normal', new BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  g.setAttribute('uv', new BufferAttribute([0, 0, 1, 0, 0, 1], 2));

  const merged = mergeGeometries([box, g]);
  assert.ok(merged.index !== null);
  assert.equal(merged.index.count, 36 + 3);
  assert.equal(merged.getAttribute('position').count, 24 + 3);
  // Auto-generated tail indices are sequential from the offset.
  assert.equal(merged.index.array[36], 24);
  assert.equal(merged.index.array[37], 25);
  assert.equal(merged.index.array[38], 26);
});

test('mergeGeometries: attribute mismatch throws descriptively', () => {
  const box = new BoxGeometry(1, 1, 1);
  const bare = new BufferGeometry();
  bare.setAttribute('position', new BufferAttribute([0, 0, 0], 3));

  assert.throws(() => mergeGeometries([box, bare]), /attributes differ/);
  assert.throws(() => mergeGeometries([]), /non-empty/);
});

test('mergeGeometries: color attribute merges when present', () => {
  function coloredQuad(r, gCoord, b) {
    const g = new PlaneGeometry(1, 1);
    const colors = new Float32Array(g.getAttribute('position').count * 3);
    for (let i = 0; i < colors.length; i += 3) {
      colors[i] = r; colors[i + 1] = gCoord; colors[i + 2] = b;
    }
    g.setAttribute('color', new BufferAttribute(colors, 3));
    return g;
  }
  const merged = mergeGeometries([coloredQuad(1, 0, 0), coloredQuad(0, 1, 0)]);
  const c = merged.getAttribute('color');
  assert.ok(c !== undefined);
  assert.equal(c.getX(0), 1);
  assert.equal(c.getX(4), 0);
  assert.equal(c.getY(4), 1);
});

// ---------------------------------------------------------------------------
// Materials — defaults per §2.3, clone deep-copies
// ---------------------------------------------------------------------------

test('Material base defaults', () => {
  const m = new Material();
  assert.equal(m.color.r, 1);
  assert.equal(m.opacity, 1);
  assert.equal(m.transparent, false);
  assert.equal(m.side, FrontSide);
  assert.equal(m.depthTest, true);
  assert.equal(m.depthWrite, true);
  assert.equal(m.visible, true);
  assert.equal(m.fog, true);
  assert.equal(m.blending, NormalBlending);
  assert.equal(m.toneMapped, true);
  assert.equal(typeof m.dispose, 'function');
});

test('MeshBasicMaterial defaults + setValues', () => {
  const m = new MeshBasicMaterial();
  assert.equal(m.type, 'MeshBasicMaterial');
  assert.equal(m.map, null);
  assert.equal(m.color.getHex(), 0xffffff);

  const m2 = new MeshBasicMaterial({ color: 0xff8800, transparent: true, opacity: 0.5 });
  assert.equal(m2.color.getHex(), 0xff8800);
  assert.equal(m2.transparent, true);
  assert.equal(m2.opacity, 0.5);
});

test('MeshPhongMaterial / MeshStandardMaterial defaults', () => {
  const p = new MeshPhongMaterial();
  assert.equal(p.shininess, 30);
  assert.equal(p.flatShading, false);
  assert.equal(p.emissive.getHex(), 0x000000);
  assert.equal(p.specular.getHex(), 0x111111);
  assert.equal(p.emissiveIntensity, 1);

  const s = new MeshStandardMaterial();
  assert.equal(s.roughness, 1);
  assert.equal(s.metalness, 0);
  assert.equal(s.emissive.getHex(), 0x000000);

  const s2 = new MeshStandardMaterial({ roughness: 0.2, metalness: 0.9, color: '#00ff00' });
  assert.equal(s2.roughness, 0.2);
  assert.equal(s2.metalness, 0.9);
  assert.equal(s2.color.getHex(), 0x00ff00);
});

test('SpriteMaterial and ShaderMaterial specifics', () => {
  const sp = new SpriteMaterial();
  assert.equal(sp.rotation, 0);
  assert.equal(sp.map, null);

  const sm = new ShaderMaterial();
  assert.equal(sm.fog, false, 'ShaderMaterial fog defaults to false');
  assert.deepEqual(sm.uniforms, {});
  assert.equal(sm.lights, false);
  assert.equal(sm.vertexShader, null);
  assert.equal(sm.fragmentShader, null);

  const sm2 = new ShaderMaterial({
    uniforms: { uTime: { value: 2.5 }, uColor: { value: new Color(1, 0, 0) } },
    vertexShader: 'void main(){}',
    fragmentShader: 'void main(){}',
  });
  assert.equal(sm2.uniforms.uTime.value, 2.5);
  assert.equal(sm2.fog, false);

  // Clone deep-copies uniform values with .clone().
  const sm3 = sm2.clone();
  assert.equal(sm3.uniforms.uTime.value, 2.5);
  assert.notEqual(sm3.uniforms.uColor.value, sm2.uniforms.uColor.value);
  assert.equal(sm3.uniforms.uColor.value.getHexString(), 'ff0000');
  assert.equal(sm3.vertexShader, 'void main(){}');
});

test('Material.clone deep-copies colors', () => {
  const m = new MeshPhongMaterial({ color: 0x123456, emissive: 0x654321 });
  const c = m.clone();
  assert.equal(c.color.getHex(), 0x123456);
  assert.equal(c.emissive.getHex(), 0x654321);
  c.color.set(0xffffff);
  c.emissive.set(0xffffff);
  assert.equal(m.color.getHex(), 0x123456);
  assert.equal(m.emissive.getHex(), 0x654321);
  assert.equal(c.shininess, m.shininess);
});

// ---------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------

test('Texture defaults per §2.3', () => {
  const t = new Texture();
  assert.equal(t.isTexture, true);
  assert.equal(t.image, null);
  assert.equal(t.wrapS, ClampToEdgeWrapping);
  assert.equal(t.wrapT, ClampToEdgeWrapping);
  assert.equal(t.repeat.x, 1);
  assert.equal(t.repeat.y, 1);
  assert.equal(t.offset.x, 0);
  assert.equal(t.offset.y, 0);
  assert.equal(t.flipY, true);
  assert.equal(t.minFilter, LinearMipmapLinearFilter);
  assert.equal(t.magFilter, LinearFilter);
  assert.equal(t.generateMipmaps, true);
  assert.equal(t.anisotropy, 1);
  assert.equal(typeof t.dispose, 'function');

  const c = t.clone();
  c.repeat.set(3, 4);
  assert.equal(t.repeat.x, 1, 'clone is independent');
  assert.equal(c.repeat.x, 3);
});

test('CanvasTexture works headless (Node) without DOM', () => {
  // No document in Node — must not throw; image stays null (renderer
  // substitutes a placeholder).
  const t = new CanvasTexture();
  assert.equal(t.image, null);
  assert.equal(t.needsUpdate, true);
  assert.equal(t.isCanvasTexture, true);

  // Explicit fake "canvas" object passes through.
  const fake = { width: 2, height: 2 };
  const t2 = new CanvasTexture(fake);
  assert.equal(t2.image, fake);
});

test('DataTexture: {data,width,height} image, nearest filtering, no mips', () => {
  const data = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255]);
  const t = new DataTexture(data, 2, 1);
  assert.equal(t.isDataTexture, true);
  assert.equal(t.image.data, data);
  assert.equal(t.image.width, 2);
  assert.equal(t.image.height, 1);
  assert.equal(t.magFilter, NearestFilter);
  assert.equal(t.minFilter, NearestFilter);
  assert.equal(t.generateMipmaps, false);
  assert.equal(t.flipY, false);
  assert.equal(t.needsUpdate, true);
});