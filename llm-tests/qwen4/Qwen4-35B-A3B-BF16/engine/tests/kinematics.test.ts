// Automated verification of the mandatory kinematic conditions (spec §5).
// Run with: npm test   (Node's built-in test runner + native TS stripping)

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  crankPinAtCylinderZ,
  crankPinPosition,
  cross,
  dot,
  length,
  normalize,
  pistonPinPosition,
  pistonPinSAt,
  pistonState,
  pistonVelocityMs,
  strokeOf,
  valveLiftFractions,
  camAngleDeg,
  cycleAngle,
} from '../src/core/kinematics.ts';
import { CYLINDERS, SPEC, mod360, mod720, buildCylinderLayout, displacementCc } from '../src/core/spec.ts';

const r = SPEC.crankRadius;
const L = SPEC.rodLength;

const SAMPLE_DEG = 0.5; // fine sampling across the full 720° cycle
const EPS = 1e-9;

test('layout: 8 cylinders, correct banks and numbering', () => {
  assert.equal(CYLINDERS.length, 8);
  const left = CYLINDERS.filter((c) => c.bank === 'L').map((c) => c.id).sort((a, b) => a - b);
  const right = CYLINDERS.filter((c) => c.bank === 'R').map((c) => c.id).sort((a, b) => a - b);
  assert.deepEqual(left, [1, 3, 5, 7]);
  assert.deepEqual(right, [2, 4, 6, 8]);
  // front→rear ordering within each bank
  for (const bank of ['L', 'R'] as const) {
    const ids = CYLINDERS.filter((c) => c.bank === bank)
      .sort((a, b) => a.z - b.z)
      .map((c) => c.id);
    assert.deepEqual(ids, bank === 'L' ? [1, 3, 5, 7] : [2, 4, 6, 8]);
  }
});

test('layout: 90° V configuration (banks at ±45° from vertical)', () => {
  for (const c of CYLINDERS) {
    // axis must be unit length and 45° from +Y
    assert.ok(Math.abs(length(c.axis) - 1) < EPS, `cyl ${c.id} axis not unit`);
    const angleFromVertical = (Math.acos(c.axis.y) * 180) / Math.PI;
    assert.ok(Math.abs(angleFromVertical - 45) < 1e-9, `cyl ${c.id} bank tilt ${angleFromVertical}`);
    // banks on opposite sides
    assert.ok(c.bank === 'L' ? c.axis.x < 0 : c.axis.x > 0);
  }
  // included angle between banks is exactly 90°
  const uL = CYLINDERS.find((c) => c.bank === 'L')!.axis;
  const uR = CYLINDERS.find((c) => c.bank === 'R')!.axis;
  const included = (Math.acos(dot(uL, uR)) * 180) / Math.PI;
  assert.ok(Math.abs(included - 90) < 1e-9, `included angle ${included}`);
});

test('condition 1: every piston stays strictly on its cylinder axis', () => {
  for (const c of CYLINDERS) {
    for (let th = 0; th < 720; th += SAMPLE_DEG) {
      const p = pistonPinPosition(th, c, r, L);
      // distance from the cylinder axis line {s·u + z_cyl·ẑ} must be exactly 0
      const w = { x: p.x, y: p.y, z: p.z - c.z };
      const d = length(cross(c.axis, w));
      assert.ok(d < 1e-9, `cyl ${c.id} θ=${th}: off-axis by ${d}`);
      assert.ok(Math.abs(p.z - c.z) < EPS);
      // s must stay within [L−r, L+r]
      const s = pistonPinSAt(th, c, r, L);
      assert.ok(s >= L - r - 1e-9 && s <= L + r + 1e-9, `cyl ${c.id} θ=${th}: s=${s} out of range`);
    }
  }
});

test('conditions 2+3: rod ends stay connected and rod length is constant', () => {
  for (const c of CYLINDERS) {
    let minLen = Infinity;
    let maxLen = -Infinity;
    for (let th = 0; th < 720; th += SAMPLE_DEG) {
      const big = crankPinAtCylinderZ(th, c, r);
      const small = pistonPinPosition(th, c, r, L);
      const rodLen = length({ x: small.x - big.x, y: small.y - big.y, z: small.z - big.z });
      minLen = Math.min(minLen, rodLen);
      maxLen = Math.max(maxLen, rodLen);
      // big end must sit exactly on the crank pin orbit
      assert.ok(Math.abs(Math.hypot(big.x, big.y) - r) < 1e-9, `cyl ${c.id} θ=${th}: pin radius`);
      assert.ok(Math.abs(big.z - c.z) < EPS);
    }
    assert.ok(Math.abs(maxLen - L) < 1e-9 && Math.abs(minLen - L) < 1e-9, `cyl ${c.id}: rod length varies ${minLen}..${maxLen}`);
  }
});

test('condition 4: cross-plane crank — 4 shared pins at 90° phase intervals', () => {
  // Collect distinct pin phases
  const phases = new Map<number, number[]>();
  for (const c of CYLINDERS) {
    const key = c.pinAngleDeg;
    if (!phases.has(key)) phases.set(key, []);
    phases.get(key)!.push(c.id);
  }
  assert.equal(phases.size, 4, 'expected exactly 4 crank throws');
  const angles = [...phases.keys()].sort((a, b) => a - b);
  for (let i = 0; i < 4; i++) {
    const next = angles[(i + 1) % 4];
    const prev = angles[i];
    const gap = mod360(next - prev);
    assert.ok(gap === 90 || (i === 3 && gap === 270) || gap === 90, `pin phase gap ${gap}`);
  }
  // sorted phase gaps must all be 90°
  for (let i = 0; i < 3; i++) {
    assert.equal(mod360(angles[i + 1] - angles[i]), 90, 'pins not at 90° intervals');
  }
  // each pin shared by exactly one L and one R cylinder, with axial separation
  for (const [phase, ids] of phases) {
    assert.equal(ids.length, 2, `pin ${phase} used by ${ids.length} cylinders`);
    const a = CYLINDERS.find((c) => c.id === ids[0])!;
    const b = CYLINDERS.find((c) => c.id === ids[1])!;
    assert.notEqual(a.bank, b.bank, 'shared-pin cylinders must be on opposite banks');
    assert.equal(a.throwIndex, b.throwIndex);
    const axialGap = Math.abs(a.z - b.z);
    assert.ok(axialGap > 3.2, `rod big ends would collide: gap ${axialGap}`);
  }
  // cross-plane signature: consecutive throws 90° apart (not flat-plane 180°)
  const diffs: number[] = [];
  for (let i = 0; i < 4; i++) diffs.push(mod360(angles[(i + 1) % 4] - angles[i]));
  assert.ok(diffs.every((d) => d === 90), `throw phases ${angles} not cross-plane`);
});

test('condition 5: exactly one power stroke per 720° per cylinder', () => {
  for (const c of CYLINDERS) {
    let powerEntries = 0;
    let prevStroke = strokeOf(cycleAngle(c, -SAMPLE_DEG));
    for (let th = 0; th < 720; th += SAMPLE_DEG) {
      const s = strokeOf(cycleAngle(c, th));
      if (s !== prevStroke) {
        if (s === 'power') powerEntries++;
        prevStroke = s;
      }
    }
    assert.equal(powerEntries, 1, `cyl ${c.id}: ${powerEntries} power strokes per cycle`);
    // stroke order relative to the cylinder's own cycle angle γ:
    // power→exhaust→intake→compression, one of each per 720°
    const order: string[] = [];
    let last = '';
    for (let g = 0; g < 720; g += 1) {
      const s = strokeOf(g);
      if (s !== last) {
        order.push(s);
        last = s;
      }
    }
    assert.deepEqual(order, ['power', 'exhaust', 'intake', 'compression']);
    // and the cylinder's γ at absolute crank angle θ must equal (θ − F) mod 720
    assert.equal(cycleAngle(c, c.firingAngleDeg), 0);
    assert.equal(cycleAngle(c, c.firingAngleDeg + 720), 0);
  }
});

test('condition 6: firing order 1-8-4-3-6-5-7-2 at 90° intervals, ignition at TDC', () => {
  // Firing events within one 720° cycle, in crank-angle order
  const events = CYLINDERS.map((c) => ({ id: c.id, at: mod720(c.firingAngleDeg) })).sort((a, b) => a.at - b.at);
  assert.deepEqual(
    events.map((e) => e.id),
    [1, 8, 4, 3, 6, 5, 7, 2],
    'firing sequence mismatch',
  );
  for (let i = 0; i < 8; i++) {
    const gap = mod720(events[(i + 1) % 8].at - events[i].at);
    assert.equal(gap, 90, `firing interval ${gap}° != 90°`);
  }
  // At each cylinder's firing angle the piston must be exactly at TDC
  for (const c of CYLINDERS) {
    const st = pistonState(c.firingAngleDeg, c, r, L);
    assert.ok(Math.abs(st.s - st.sMax) < 1e-9, `cyl ${c.id}: not at TDC when firing (s=${st.s}, sMax=${st.sMax})`);
    assert.ok(Math.abs(st.fromTdc) < 1e-9);
    // and at BDC half a revolution later
    const stB = pistonState(c.firingAngleDeg + 180, c, r, L);
    assert.ok(Math.abs(stB.s - stB.sMin) < 1e-9, `cyl ${c.id}: not at BDC after power stroke`);
  }
  // Pistons reach TDC/BDC only when a pin aligns with the bank axis
  for (const c of CYLINDERS) {
    for (let th = 0; th < 720; th += SAMPLE_DEG) {
      const st = pistonState(th, c, r, L);
      const atTdc = Math.abs(st.s - st.sMax) < 1e-6;
      const atBdc = Math.abs(st.s - st.sMin) < 1e-6;
      if (atTdc || atBdc) {
        // TDC: crank pin aligned with cylinder axis (pinAlign ≡ 0);
        // BDC: pin exactly opposite the axis (pinAlign ≡ 180).
        const pinAlign = mod360(th + c.pinAngleDeg - (c.bank === 'L' ? 135 : 45));
        const aligned = pinAlign < 1e-6 || Math.abs(pinAlign - 180) < 1e-6 || Math.abs(pinAlign - 360) < 1e-6;
        assert.ok(aligned, `cyl ${c.id} θ=${th}: TDC/BDC without pin alignment (pinAlign=${pinAlign})`);
        if (atTdc) assert.ok(pinAlign < 1e-6 || Math.abs(pinAlign - 360) < 1e-6, `cyl ${c.id}: TDC with pin not on axis`);
      }
    }
  }
});

test('camshaft runs at exactly half crank speed', () => {
  for (let th = 0; th <= 1440; th += 37) {
    assert.ok(Math.abs(camAngleDeg(th) - th / 2) < EPS);
  }
  // one full 4-stroke cycle (720° crank) = exactly one cam revolution (360°)
  assert.equal(camAngleDeg(720), 360);
});

test('valves: lift peaks mid-stroke, zero at wrong strokes, overlap near gas-exchange TDC', () => {
  for (const c of CYLINDERS) {
    // intake open during intake stroke, closed during power
    const gIntake = cycleAngle(c, c.firingAngleDeg + 450);
    const gPower = cycleAngle(c, c.firingAngleDeg);
    assert.ok(valveLiftFractions(gIntake).intake > 0.99, `cyl ${c.id}: intake valve not fully open mid-intake`);
    assert.equal(valveLiftFractions(gPower).intake, 0, `cyl ${c.id}: intake open during power stroke`);
    // exhaust open during exhaust stroke
    const gExhaust = cycleAngle(c, c.firingAngleDeg + 270);
    assert.ok(valveLiftFractions(gExhaust).exhaust > 0.99, `cyl ${c.id}: exhaust valve not fully open mid-exhaust`);
    assert.equal(valveLiftFractions(gPower).exhaust, 0, `cyl ${c.id}: exhaust open during power stroke`);
    // both valves slightly open around overlap TDC (γ=360 boundary: end-exhaust/start-intake)
    const overlap = valveLiftFractions(360);
    assert.ok(overlap.intake > 0 && overlap.exhaust > 0, `cyl ${c.id}: no valve overlap`);
    // lift never exceeds 1
    for (let g = 0; g < 720; g += 3) {
      const v = valveLiftFractions(g);
      assert.ok(v.intake >= 0 && v.intake <= 1 + EPS && v.exhaust >= 0 && v.exhaust <= 1 + EPS);
    }
  }
});

test('piston velocity is zero at TDC/BDC and analytic-consistent', () => {
  for (const c of CYLINDERS) {
    const atTdc = pistonState(c.firingAngleDeg, c, r, L);
    assert.ok(Math.abs(atTdc.dsPerDeg) < 1e-6, `cyl ${c.id}: ds/dθ != 0 at TDC`);
    const atBdc = pistonState(c.firingAngleDeg + 180, c, r, L);
    assert.ok(Math.abs(atBdc.dsPerDeg) < 1e-6, `cyl ${c.id}: ds/dθ != 0 at BDC`);
    // velocity scales linearly with rpm
    const mid = pistonState(c.firingAngleDeg + 90, c, r, L);
    const v1 = pistonVelocityMs(mid, 1000);
    const v2 = pistonVelocityMs(mid, 2000);
    assert.ok(Math.abs(v2 / v1 - 2) < 1e-9);
    // mean piston speed = 2·stroke·rpm/60  (≈2.1 m/s at 800 rpm, 78 mm stroke)
    const strokeCm = 2 * r;
    const meanMs = (2 * strokeCm * (SPEC.idleRpm / 60)) / 100;
    assert.ok(Math.abs(meanMs - 2.08) < 0.05, `mean piston speed implausible: ${meanMs}`);
  }
});

test('displacement matches bore×stroke spec (~3.7 L)', () => {
  const cc = displacementCc();
  assert.ok(cc > 3600 && cc < 3800, `displacement ${cc} cc`);
});

test('reversed rotation: kinematics remain valid (θ decreasing)', () => {
  for (const c of CYLINDERS) {
    for (let th = 0; th > -720; th -= SAMPLE_DEG) {
      const p = pistonPinPosition(th, c, r, L);
      const w = { x: p.x, y: p.y, z: p.z - c.z };
      assert.ok(length(cross(c.axis, w)) < 1e-9);
      const big = crankPinAtCylinderZ(th, c, r);
      const rodLen = length({ x: p.x - big.x, y: p.y - big.y, z: 0 });
      assert.ok(Math.abs(rodLen - L) < 1e-9);
    }
  }
});

test('unit helpers are consistent', () => {
  const a = { x: 1, y: 2, z: 3 };
  const n = normalize(a);
  assert.ok(Math.abs(length(n) - 1) < EPS);
  assert.ok(Math.abs(dot(cross(a, n), a)) < EPS);
});

test('layout is deterministic and independent of construction order', () => {
  const again = buildCylinderLayout();
  assert.deepEqual(again, CYLINDERS);
});