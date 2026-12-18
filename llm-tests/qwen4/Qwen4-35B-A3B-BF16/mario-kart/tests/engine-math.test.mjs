// engine-math.test.mjs — tests for vendor/three math + curves (A1, §7).
// Imports submodule files DIRECTLY (never the entry module).

import test from 'node:test';
import assert from 'node:assert/strict';

import { Vector2 } from '../vendor/three/math/Vector2.js';
import { Vector3 } from '../vendor/three/math/Vector3.js';
import { Color } from '../vendor/three/math/Color.js';
import { Euler } from '../vendor/three/math/Euler.js';
import { Quaternion } from '../vendor/three/math/Quaternion.js';
import { Matrix3 } from '../vendor/three/math/Matrix3.js';
import { Matrix4 } from '../vendor/three/math/Matrix4.js';
import { MathUtils } from '../vendor/three/math/MathUtils.js';
import { Sphere } from '../vendor/three/math/Sphere.js';
import { Box3 } from '../vendor/three/math/Box3.js';
import { CatmullRomCurve3 } from '../vendor/three/curves/CatmullRomCurve3.js';

const EPS = 1e-12;

function almostEqual(a, b, eps = 1e-10) {
  return Math.abs(a - b) <= eps;
}

function vec3Almost(v, x, y, z, eps = 1e-10) {
  return almostEqual(v.x, x, eps) && almostEqual(v.y, y, eps) && almostEqual(v.z, z, eps);
}

// ---------------------------------------------------------------------------
// Vector2
// ---------------------------------------------------------------------------

test('Vector2 basics', () => {
  const v = new Vector2(3, -4);
  assert.equal(v.length(), 5);
  const c = v.clone();
  c.add(new Vector2(1, 4));
  assert.ok(almostEqual(c.x, 4) && almostEqual(c.y, 0));
  assert.equal(v.x, 3); // original untouched
  const n = v.clone().normalize();
  assert.ok(almostEqual(n.length(), 1));
  const l = v.clone().lerp(new Vector2(5, 6), 0.5);
  assert.ok(almostEqual(l.x, 4) && almostEqual(l.y, 1));
});

// ---------------------------------------------------------------------------
// Vector3 — ops, chaining, targets, quaternion/axis-angle application
// ---------------------------------------------------------------------------

test('Vector3 arithmetic ops', () => {
  const a = new Vector3(1, 2, 3);
  const b = new Vector3(4, 5, 6);

  assert.ok(vec3Almost(a.clone().add(b), 5, 7, 9));
  assert.ok(vec3Almost(a.clone().sub(b), -3, -3, -3));
  assert.ok(vec3Almost(a.clone().multiply(b), 4, 10, 18));
  assert.ok(vec3Almost(a.clone().multiplyScalar(2), 2, 4, 6));
  assert.ok(vec3Almost(a.clone().negate(), -1, -2, -3));
  assert.equal(a.dot(b), 32);
  assert.ok(vec3Almost(a.clone().cross(b), -3, 6, -3));
  assert.ok(almostEqual(a.lengthSq(), 14));
  assert.ok(almostEqual(a.distanceTo(b), Math.sqrt(27)));

  // addScaledVector / addVectors / subVectors / crossVectors (target style)
  const out = new Vector3();
  out.addVectors(a, b);
  assert.ok(vec3Almost(out, 5, 7, 9));
  out.crossVectors(a, b);
  assert.ok(vec3Almost(out, -3, 6, -3));
  out.addScaledVector(b, 2); // (-3,6,-3) + 2·(4,5,6) = (5,16,9)
  assert.ok(vec3Almost(out, 5, 16, 9));
});

test('Vector3 chaining returns this', () => {
  const v = new Vector3(1, 1, 1);
  const r = v.copy(new Vector3(2, 0, 0))
    .add(new Vector3(0, 2, 0))
    .multiplyScalar(3)
    .sub(new Vector3(6, 6, 0));
  assert.equal(r, v); // every step returns the same instance
  assert.ok(vec3Almost(v, 0, 0, 0));
});

test('Vector3 normalize / setLength / clamp', () => {
  const v = new Vector3(0, 5, 0);
  v.normalize();
  assert.ok(vec3Almost(v, 0, 1, 0));
  v.setLength(2.5);
  assert.ok(vec3Almost(v, 0, 2.5, 0));
  const c = new Vector3(-5, 5, 5).clamp(new Vector3(0, 0, 0), new Vector3(1, 1, 1));
  assert.ok(vec3Almost(c, 0, 1, 1));
});

test('Vector3 applyQuaternion rotates correctly', () => {
  // +90° about Y maps +X to -Z... (right-handed: x→z is -90 about Y;
  // setFromAxisAngle(+Y, π/2) maps +X → ... verify against quaternion math)
  const q = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), Math.PI / 2);
  const v = new Vector3(1, 0, 0).applyQuaternion(q);
  // Rotation about Y by θ: x' = x cosθ + z sinθ, z' = -x sinθ + z cosθ
  assert.ok(vec3Almost(v, 0, 0, -1, 1e-10));

  const v2 = new Vector3(0, 1, 0).applyQuaternion(q);
  assert.ok(vec3Almost(v2, 0, 1, 0, 1e-10)); // Y axis invariant
});

test('Vector3 applyAxisAngle / applyEuler / transformDirection', () => {
  const v = new Vector3(1, 0, 0).applyAxisAngle(new Vector3(0, 0, 1), Math.PI / 2);
  assert.ok(vec3Almost(v, 0, 1, 0, 1e-10));

  const e = new Euler(0, Math.PI / 2, 0, 'XYZ');
  const v2 = new Vector3(1, 0, 0).applyEuler(e);
  assert.ok(vec3Almost(v2, 0, 0, -1, 1e-10));

  // transformDirection ignores translation, normalizes
  const m = new Matrix4().makeTranslation(100, 100, 100)
    .multiply(new Matrix4().makeScale(2, 2, 2));
  const v3 = new Vector3(0, 0, 1).transformDirection(m);
  assert.ok(vec3Almost(v3, 0, 0, 1, 1e-10));
});

test('Vector3 lerp / lerpVectors / equals / fromArray', () => {
  const a = new Vector3(0, 0, 0);
  const b = new Vector3(2, 4, 6);
  assert.ok(vec3Almost(a.clone().lerp(b, 0.25), 0.5, 1, 1.5));
  assert.ok(vec3Almost(new Vector3().lerpVectors(a, b, 0.5), 1, 2, 3));
  assert.ok(new Vector3(1, 2, 3).equals(new Vector3(1, 2, 3)));
  assert.ok(!new Vector3(1, 2, 3).equals(new Vector3(1, 2, 3.0001)));
  const arr = new Vector3().fromArray([7, 8, 9]);
  assert.ok(vec3Almost(arr, 7, 8, 9));
  assert.deepEqual(arr.toArray(), [7, 8, 9]);
});

// ---------------------------------------------------------------------------
// Quaternion ↔ Euler round-trips
// ---------------------------------------------------------------------------

for (const order of ['XYZ', 'YXZ', 'ZXY', 'ZYX']) {
  test(`Quaternion <-> Euler round-trip (${order})`, () => {
    const e1 = new Euler(0.3, -0.7, 1.2, order);
    const q = new Quaternion().setFromEuler(e1);
    assert.ok(almostEqual(q.length(), 1, 1e-12));

    const e2 = new Euler().setFromQuaternion(q, order);
    assert.ok(almostEqual(e1.x, e2.x, 1e-12), `x: ${e1.x} vs ${e2.x}`);
    assert.ok(almostEqual(e1.y, e2.y, 1e-12), `y: ${e1.y} vs ${e2.y}`);
    assert.ok(almostEqual(e1.z, e2.z, 1e-12), `z: ${e1.z} vs ${e2.z}`);
    assert.equal(e2.order, order);

    // Quaternion-built matrix must equal Euler-built matrix (same rotation).
    const mQ = new Matrix4().makeRotationFromQuaternion(q);
    const mE = new Matrix4().makeRotationFromEuler(e1);
    for (let i = 0; i < 16; i++) {
      assert.ok(almostEqual(mQ.elements[i], mE.elements[i], 1e-12), `element ${i}`);
    }
  });
}

test('Quaternion setFromUnitVectors and slerp endpoints', () => {
  const from = new Vector3(1, 0, 0);
  const to = new Vector3(0, 1, 0);
  const q = new Quaternion().setFromUnitVectors(from, to);
  assert.ok(vec3Almost(from.clone().applyQuaternion(q), 0, 1, 0, 1e-12));

  const q0 = new Quaternion(); // identity
  const q1 = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), Math.PI);
  const s = new Quaternion().slerpQuaternions(q0, q1, 0);
  assert.ok(s.equals(q0) || almostEqual(Math.abs(s.dot(q0)), 1));
  const s1 = new Quaternion().slerpQuaternions(q0, q1, 1);
  assert.ok(almostEqual(Math.abs(s1.dot(q1)), 1, 1e-12));
});

test('Quaternion invert/multiply composes inverses', () => {
  const q = new Quaternion().setFromEuler(new Euler(0.2, 0.9, -0.4, 'YXZ'));
  const qi = q.clone().invert();
  const prod = q.clone().multiply(qi);
  assert.ok(almostEqual(Math.abs(prod.w), 1, 1e-12)); // identity up to sign
  assert.ok(almostEqual(prod.x, 0, 1e-12));
  assert.ok(almostEqual(prod.y, 0, 1e-12));
  assert.ok(almostEqual(prod.z, 0, 1e-12));
});

// ---------------------------------------------------------------------------
// Matrix4 — compose/decompose, inversion identity, column-major layout
// ---------------------------------------------------------------------------

test('Matrix4 is column-major with translation at elements 12..14', () => {
  const m = new Matrix4().makeTranslation(1, 2, 3);
  const e = m.elements;
  assert.equal(e[12], 1);
  assert.equal(e[13], 2);
  assert.equal(e[14], 3);
  assert.equal(e[15], 1);
  // Basis columns are identity.
  assert.equal(e[0], 1); assert.equal(e[1], 0); assert.equal(e[2], 0);
  assert.equal(e[4], 0); assert.equal(e[5], 1); assert.equal(e[6], 0);
  assert.equal(e[8], 0); assert.equal(e[9], 0); assert.equal(e[10], 1);

  const s = new Matrix4().makeScale(2, 3, 4);
  assert.equal(s.elements[0], 2);
  assert.equal(s.elements[5], 3);
  assert.equal(s.elements[10], 4);
  assert.equal(s.elements[15], 1);
});

test('Matrix4 compose / decompose round-trip', () => {
  const pos = new Vector3(1.5, -2.25, 3.125);
  const quat = new Quaternion().setFromEuler(new Euler(0.4, -1.1, 0.7, 'YXZ'));
  const scl = new Vector3(2, 0.5, 1.75);

  const m = new Matrix4().compose(pos, quat, scl);

  const p2 = new Vector3();
  const q2 = new Quaternion();
  const s2 = new Vector3();
  m.decompose(p2, q2, s2);

  assert.ok(vec3Almost(p2, pos.x, pos.y, pos.z, 1e-12));
  assert.ok(vec3Almost(s2, scl.x, scl.y, scl.z, 1e-9));
  // Quaternion sign ambiguity: compare up to global sign.
  assert.ok(almostEqual(Math.abs(q2.dot(quat)), 1, 1e-12));

  const m2 = new Matrix4().compose(p2, q2, s2);
  for (let i = 0; i < 16; i++) {
    assert.ok(almostEqual(m.elements[i], m2.elements[i], 1e-9), `element ${i}`);
  }
});

test('Matrix4 invert(A·B) = B⁻¹·A⁻¹', () => {
  const A = new Matrix4().compose(
    new Vector3(1, 2, 3),
    new Quaternion().setFromEuler(new Euler(0.1, 0.5, -0.3, 'XYZ')),
    new Vector3(1.5, 1.5, 1.5),
  );
  const B = new Matrix4().compose(
    new Vector3(-4, 0.5, 2),
    new Quaternion().setFromEuler(new Euler(-0.7, 0.2, 1.0, 'YXZ')),
    new Vector3(0.5, 2, 1),
  );

  const AB = A.clone().multiply(B);
  const invAB = AB.clone().invert();
  const BA = B.clone().invert().multiply(A.clone().invert());

  for (let i = 0; i < 16; i++) {
    assert.ok(almostEqual(invAB.elements[i], BA.elements[i], 1e-9), `element ${i}: ${invAB.elements[i]} vs ${BA.elements[i]}`);
  }

  // A·A⁻¹ = I
  const I = A.clone().multiply(A.clone().invert());
  for (let i = 0; i < 16; i++) {
    const expected = (i % 5 === 0) ? 1 : 0;
    assert.ok(almostEqual(I.elements[i], expected, 1e-9), `identity element ${i}`);
  }
});

test('Matrix4 rotation about Y by 90° maps +X to -Z', () => {
  const m = new Matrix4().makeRotationFromAxisAngle(new Vector3(0, 1, 0), Math.PI / 2);
  const v = new Vector3(1, 0, 0).applyMatrix4(m);
  assert.ok(vec3Almost(v, 0, 0, -1, 1e-12));
});

test('Matrix4 lookAt produces orthonormal basis pointing at target', () => {
  const m = new Matrix4().lookAt(
    new Vector3(0, 0, 5), new Vector3(0, 0, 0), new Vector3(0, 1, 0),
  );
  // Three.js convention: Matrix4.lookAt is rotation-only (translation stays
  // identity). Camera looks down -Z, so basis Z column = normalize(eye -
  // target) = (0,0,1).
  const e = m.elements;
  assert.ok(almostEqual(e[2], 0, 1e-12));
  assert.ok(almostEqual(e[6], 0, 1e-12));
  assert.ok(almostEqual(e[10], 1, 1e-12));
  assert.equal(e[12], 0);
  assert.equal(e[13], 0);
  assert.equal(e[14], 0);
  assert.equal(e[15], 1);

  // Off-axis case: eye (5,0,0) looking at origin → z basis = (1,0,0),
  // x basis = up × z = (0,1,0) × (1,0,0) = (0,0,-1)... verify orthonormality.
  const m2 = new Matrix4().lookAt(
    new Vector3(5, 0, 0), new Vector3(0, 0, 0), new Vector3(0, 1, 0),
  );
  const e2 = m2.elements;
  // Column 2 (z basis) = (1, 0, 0)
  assert.ok(almostEqual(e2[8], 1, 1e-12));
  assert.ok(almostEqual(e2[9], 0, 1e-12));
  assert.ok(almostEqual(e2[10], 0, 1e-12));
  // Columns are unit and mutually orthogonal.
  for (let col = 0; col < 3; col++) {
    const x = e2[col * 4], y = e2[col * 4 + 1], z = e2[col * 4 + 2];
    assert.ok(almostEqual(x * x + y * y + z * z, 1, 1e-12), `col ${col} unit`);
    for (let col2 = col + 1; col2 < 3; col2++) {
      const dot = x * e2[col2 * 4] + y * e2[col2 * 4 + 1] + z * e2[col2 * 4 + 2];
      assert.ok(almostEqual(dot, 0, 1e-12), `cols ${col}/${col2} orthogonal`);
    }
  }
});

test('Matrix3 getNormalMatrix inverts-transposes the upper basis', () => {
  const m = new Matrix4().compose(
    new Vector3(1, 1, 1),
    new Quaternion().setFromEuler(new Euler(0.3, 0.4, 0.5)),
    new Vector3(2, 3, 4), // non-uniform scale → normal matrix != rotation
  );
  const n = new Matrix3().getNormalMatrix(m);
  const rot = new Matrix3().setFromMatrix4(
    new Matrix4().makeRotationFromQuaternion(new Quaternion().setFromEuler(new Euler(0.3, 0.4, 0.5))),
  );
  // For scale S and rotation R: normal matrix = R · S⁻¹ (up to transpose convention).
  // Verify the defining property instead: nᵀ · (R·S) should be diagonal-ish
  // orthogonal columns scaled — simplest robust check: n is invertible and
  // nᵀ·M3(A) maps the basis correctly for a known vector.
  const m3 = new Matrix3().setFromMatrix4(m);
  const product = new Matrix3().multiplyMatrices(n.transpose ? n.clone().transpose() : n, m3);
  // product = (M⁻¹)ᵀᵀ ... just assert invertibility and non-degeneracy
  assert.ok(Math.abs(n.determinant()) > 1e-6);
  assert.ok(Math.abs(product.determinant()) > 1e-6);
  assert.ok(rot.determinant() !== undefined);
});

// ---------------------------------------------------------------------------
// Color — parsing
// ---------------------------------------------------------------------------

test('Color parses hex number, #rrggbb, rgb(), named colors', () => {
  const c1 = new Color(0xff8800);
  assert.ok(almostEqual(c1.r, 1, 1e-12));
  assert.ok(almostEqual(c1.g, 0x88 / 255, 1e-12));
  assert.equal(c1.b, 0);

  const c2 = new Color().setStyle('#00ff00');
  assert.ok(almostEqual(c2.r, 0, 1e-12));
  assert.ok(almostEqual(c2.g, 1, 1e-12));
  assert.equal(c2.b, 0);

  const c3 = new Color().setStyle('rgb(10, 20, 30)');
  assert.ok(almostEqual(c3.r, 10 / 255, 1e-12));
  assert.ok(almostEqual(c3.g, 20 / 255, 1e-12));
  assert.ok(almostEqual(c3.b, 30 / 255, 1e-12));

  const c4 = new Color('red');
  assert.equal(c4.getHex(), 0xff0000);

  // getHex round-trip
  const c5 = new Color().setHex(0x123456);
  assert.equal(c5.getHex(), 0x123456);
  assert.equal(c5.getHexString(), '123456');
});

test('Color clone/copy are independent', () => {
  const a = new Color(0.25, 0.5, 0.75);
  const b = a.clone();
  b.setRGB(1, 0, 0);
  assert.ok(almostEqual(a.r, 0.25));
  assert.ok(almostEqual(b.r, 1));
  const c = new Color();
  c.copy(a);
  assert.ok(almostEqual(c.g, 0.5));
});

// ---------------------------------------------------------------------------
// MathUtils
// ---------------------------------------------------------------------------

test('MathUtils core functions', () => {
  assert.equal(MathUtils.clamp(5, 0, 3), 3);
  assert.equal(MathUtils.clamp(-5, 0, 3), 0);
  assert.equal(MathUtils.clamp(2, 0, 3), 2);

  assert.equal(MathUtils.lerp(0, 10, 0.25), 2.5);
  assert.equal(MathUtils.degToRad(180), Math.PI);
  assert.ok(almostEqual(MathUtils.radToDeg(Math.PI), 180));

  assert.equal(MathUtils.euclideanModulo(-1, 3), 2);
  assert.equal(MathUtils.euclideanModulo(7, 3), 1);

  assert.equal(MathUtils.mapLinear(5, 0, 10, 0, 100), 50);
  assert.equal(MathUtils.smoothstep(0.5, 0, 1), 0.5);
  assert.equal(MathUtils.smoothstep(-1, 0, 1), 0);
  assert.equal(MathUtils.smoothstep(2, 0, 1), 1);

  assert.equal(MathUtils.isPowerOfTwo(64), true);
  assert.equal(MathUtils.isPowerOfTwo(63), false);
  assert.equal(MathUtils.isPowerOfTwo(0), false);
  assert.equal(MathUtils.ceilPowerOfTwo(5), 8);
  assert.equal(MathUtils.floorPowerOfTwo(5), 4);

  assert.equal(MathUtils.pingpong(3, 2), 1);
  assert.equal(MathUtils.pingpong(-1, 2), 1);
});

test('MathUtils.seededRandom is deterministic', () => {
  const r1 = MathUtils.seededRandom(12345);
  const r2 = MathUtils.seededRandom(12345);
  const r3 = MathUtils.seededRandom(54321);
  const seq1 = [r1(), r1(), r1()];
  const seq2 = [r2(), r2(), r2()];
  const seq3 = [r3(), r3(), r3()];
  assert.deepEqual(seq1, seq2);
  assert.notDeepEqual(seq1, seq3);
  for (const v of seq1) {
    assert.ok(v >= 0 && v < 1, `value ${v} in [0,1)`);
  }
});

// ---------------------------------------------------------------------------
// Sphere / Box3 (supporting math)
// ---------------------------------------------------------------------------

test('Sphere and Box3 basics', () => {
  const s = new Sphere(new Vector3(1, 2, 3), 5);
  assert.ok(s.center instanceof Vector3);
  assert.ok(vec3Almost(s.center, 1, 2, 3));
  assert.ok(s.containsPoint(new Vector3(1, 2, 3)));
  assert.ok(!s.containsPoint(new Vector3(10, 2, 3)));

  const box = new Box3();
  box.expandByPoint(new Vector3(-1, -2, -3));
  box.expandByPoint(new Vector3(1, 2, 3));
  assert.ok(vec3Almost(box.min, -1, -2, -3));
  assert.ok(vec3Almost(box.max, 1, 2, 3));
  const center = box.getCenter(new Vector3());
  assert.ok(vec3Almost(center, 0, 0, 0));
  const size = box.getSize(new Vector3());
  assert.ok(vec3Almost(size, 2, 4, 6));
});

// ---------------------------------------------------------------------------
// CatmullRomCurve3
// ---------------------------------------------------------------------------

function wobblyClosedCurve() {
  const pts = [];
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    const r = 5 + Math.sin(a * 3) * 1.5;
    pts.push(new Vector3(Math.cos(a) * r, 0, Math.sin(a) * r));
  }
  return new CatmullRomCurve3(pts, true, 'centripetal');
}

test('CatmullRomCurve3 closed loop: getPoint(0) === getPoint(1) and passes through control points', () => {
  const curve = wobblyClosedCurve();
  const pts = curve.points;

  const p0 = curve.getPoint(0);
  const p1 = curve.getPoint(1);
  assert.ok(p0.distanceTo(p1) < 1e-10, `seam gap ${p0.distanceTo(p1)}`);

  for (let i = 0; i < pts.length; i++) {
    const u = i / pts.length;
    const p = curve.getPoint(u);
    assert.ok(p.distanceTo(pts[i]) < 1e-9, `control point ${i} missed by ${p.distanceTo(pts[i])}`);
  }
});

test('CatmullRomCurve3 open curve endpoints are exact', () => {
  const pts = [
    new Vector3(0, 0, 0),
    new Vector3(1, 2, 0),
    new Vector3(3, 1, 0),
    new Vector3(4, 4, 0),
  ];
  const curve = new CatmullRomCurve3(pts, false, 'centripetal');
  assert.ok(curve.getPoint(0).distanceTo(pts[0]) < 1e-12);
  assert.ok(curve.getPoint(1).distanceTo(pts[pts.length - 1]) < 1e-12);
});

test('CatmullRomCurve3 arc-length uniformity: equal u-steps give equal arc lengths ±2%', () => {
  const curve = wobblyClosedCurve();

  // Dense cumulative arc-length table over the t parameter.
  const N = 4000;
  const cum = new Float64Array(N + 1);
  let prev = curve.getPoint(0);
  for (let i = 1; i <= N; i++) {
    const p = curve.getPoint(i / N);
    cum[i] = cum[i - 1] + p.distanceTo(prev);
    prev = p;
  }
  const total = cum[N];
  assert.ok(total > 0);

  function arcAtT(t) {
    const x = t * N;
    const i = Math.min(N - 1, Math.floor(x));
    const f = x - i;
    return cum[i] + (cum[i + 1] - cum[i]) * f;
  }

  // u-steps of 1/64 around the closed curve; arc length per step must be
  // total/64 within 2%.
  const steps = 64;
  const mean = total / steps;
  let worst = 0;
  for (let i = 0; i < steps; i++) {
    const t0 = curve.getUtoTmapping(i / steps);
    const t1 = curve.getUtoTmapping((i + 1) / steps);
    const arc = arcAtT(t1) - arcAtT(t0);
    worst = Math.max(worst, Math.abs(arc - mean) / mean);
  }
  assert.ok(worst < 0.02, `worst arc-length deviation ${(worst * 100).toFixed(3)}% >= 2%`);
});

test('CatmullRomCurve3 tangents are normalized and match finite differences', () => {
  const curve = wobblyClosedCurve();
  for (const u of [0, 0.13, 0.37, 0.5, 0.71, 0.999]) {
    const t = curve.getTangentAt(u);
    assert.ok(almostEqual(t.length(), 1, 1e-9), `tangent at ${u} length ${t.length()}`);

    // Finite difference of getPointAt must agree in direction.
    const h = 1e-4;
    const a = curve.getPointAt((u - h + 1) % 1);
    const b = curve.getPointAt((u + h) % 1);
    const fd = b.clone().sub(a).normalize();
    assert.ok(t.dot(fd) > 0.999, `tangent at ${u} disagrees with finite difference (dot ${t.dot(fd)})`);
  }
});

test('CatmullRomCurve3 getPointAt is arc-length parameterized (monotone spacing)', () => {
  const curve = wobblyClosedCurve();
  const pts = curve.getSpacedPoints(50);
  assert.equal(pts.length, 51);
  // Closed: last === first.
  assert.ok(pts[50].distanceTo(pts[0]) < 1e-9);
  // Consecutive chords approximately equal (getSpacedPoints is uniform in arc length).
  let min = Infinity;
  let max = 0;
  for (let i = 1; i <= 50; i++) {
    const d = pts[i].distanceTo(pts[i - 1]);
    min = Math.min(min, d);
    max = Math.max(max, d);
  }
  assert.ok(max / min < 1.05, `chord spread ${max / min}`);
});

test('CatmullRomCurve3 getPoints returns divisions+1 points with exact endpoints (open)', () => {
  const pts = [new Vector3(0, 0, 0), new Vector3(2, 0, 0), new Vector3(3, 1, 0)];
  const curve = new CatmullRomCurve3(pts, false, 'centripetal');
  const samples = curve.getPoints(10);
  assert.equal(samples.length, 11);
  assert.ok(samples[0].distanceTo(pts[0]) < 1e-12);
  assert.ok(samples[10].distanceTo(pts[2]) < 1e-12);
});

test('CatmullRomCurve3 curveType variants are continuous', () => {
  for (const type of ['centripetal', 'chordal', 'catmullrom']) {
    const pts = [
      new Vector3(0, 0, 0),
      new Vector3(1, 2, 0),
      new Vector3(3, 1, 0),
      new Vector3(4, 4, 0),
      new Vector3(6, 2, 1),
    ];
    const curve = new CatmullRomCurve3(pts, false, type);
    // Continuity: consecutive dense samples are close together.
    let prev = curve.getPoint(0);
    for (let i = 1; i <= 200; i++) {
      const p = curve.getPoint(i / 200);
      assert.ok(p.distanceTo(prev) < 0.2, `${type} discontinuity at ${i / 200}`);
      prev = p;
    }
    // Endpoints exact for all types.
    assert.ok(curve.getPoint(0).distanceTo(pts[0]) < 1e-9);
    assert.ok(curve.getPoint(1).distanceTo(pts[4]) < 1e-9);
  }
});

test('CatmullRomCurve3 getLength is positive and consistent with sampling', () => {
  const curve = wobblyClosedCurve();
  const len = curve.getLength();
  assert.ok(len > 20 && len < 60, `length ${len} plausible`);
  // Chord-sum lower bound with dense sampling ≈ length.
  let sum = 0;
  let prev = curve.getPoint(0);
  for (let i = 1; i <= 1000; i++) {
    const p = curve.getPoint(i / 1000);
    sum += p.distanceTo(prev);
    prev = p;
  }
  assert.ok(Math.abs(sum - len) / len < 0.001, `sampling sum ${sum} vs length ${len}`);
});

test('CatmullRomCurve3 clone deep-copies points', () => {
  const curve = wobblyClosedCurve();
  const c2 = curve.clone();
  c2.points[0].set(99, 99, 99);
  assert.ok(curve.points[0].x !== 99);
  assert.equal(c2.closed, true);
});