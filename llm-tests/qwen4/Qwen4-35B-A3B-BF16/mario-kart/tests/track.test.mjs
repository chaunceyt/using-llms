// tests/track.test.mjs — A4 test suite (CONTRACT §7, "A4" row).
//
// For EACH of the 3 track defs: createTrack must succeed headless (no DOM —
// canvas textures are guarded), and the full §5.1 surface must behave:
//   * curve closed, length in the 900..1400 m design band (contract allows
//     800..1600; our tracks target 900..1400),
//   * 16 checkpoints evenly spaced by arc length,
//   * 8 spawnPoints in a 2×4 grid BEHIND the start line, yaws along tangent,
//   * project() at curve samples → t≈u, lateral≈0; at offset points → lateral≈offset,
//   * surfaceAt: on-road → 'road' (grip 1), 3 m outside → themed shoulder
//     (grip 0.55, mul 0.62), lagoon water zones → 'water' only off-road,
//   * respawnPoint near the curve, pulled toward the centerline,
//   * boostPads on the road (|lateral| + w/2 < width/2 + 1), itemBoxSpots on road,
//   * minimap points within bounds, no NaN anywhere,
//   * ≤ ~30 meshes, update() animates without throwing, dispose() cleans up.
//
// Sign convention (CONTRACT §0 / track.js): lateral '+' is along
// right = normalize(tangent × up) = (−tz, 0, tx). Water zone side 'left'
// therefore means lateral < 0 (the geometric inside of our right-handers).

import test from 'node:test';
import assert from 'node:assert/strict';

import * as THREE from 'three';
import { createTrack } from '../src/game/track.js';
import { TRACKS } from '../src/game/tracks/index.js';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function rightOf(tangent, out = new THREE.Vector3()) {
  // tangent × up, flattened + normalized (track.js rightAt).
  out.set(-tangent.z, 0, tangent.x);
  if (out.lengthSq() < 1e-12) out.set(1, 0, 0);
  return out.normalize();
}

function pointAtLateral(curve, u, lateral, out = new THREE.Vector3()) {
  const p = curve.getPointAt(u);
  const tg = curve.getTangentAt(u);
  const r = rightOf(tg);
  return out.set(p.x + r.x * lateral, p.y, p.z + r.z * lateral);
}

function assertFinite(label, value) {
  assert.ok(Number.isFinite(value), `${label} is not finite: ${value}`);
}

function collectNumbers(obj, path = '', out = []) {
  if (typeof obj === 'number') {
    out.push([path, obj]);
  } else if (Array.isArray(obj)) {
    obj.forEach((v, i) => collectNumbers(v, `${path}[${i}]`, out));
  } else if (obj && typeof obj === 'object') {
    if (obj.isVector3 || obj.isQuaternion) {
      for (const k of ['x', 'y', 'z', 'w']) {
        if (k in obj) out.push([`${path}.${k}`, obj[k]]);
      }
    } else {
      for (const [k, v] of Object.entries(obj)) {
        if (v && typeof v === 'object') collectNumbers(v, `${path}.${k}`, out);
      }
    }
  }
  return out;
}

const SHALLOW_KEYS = new Set([
  'def', 'group', 'curve', 'center',
]);

function deepFiniteCheck(label, track) {
  const data = {};
  for (const [k, v] of Object.entries(track)) {
    if (SHALLOW_KEYS.has(k)) continue;
    data[k] = v;
  }
  for (const [path, n] of collectNumbers(data)) {
    assertFinite(`${label} ${path}`, n);
  }
}

// ---------------------------------------------------------------------------
// Suite
// ---------------------------------------------------------------------------

assert.equal(TRACKS.length, 3, 'TRACKS must contain exactly 3 defs');
assert.deepEqual(
  TRACKS.map((d) => d.id),
  ['sunset-speedway', 'coconut-lagoon', 'summit-peaks'],
  'TRACKS order/ids',
);

for (const def of TRACKS) {
  const label = def.id;

  test(`${label}: createTrack succeeds headless with the §5.1 surface`, () => {
    assert.equal(typeof document, 'undefined', 'tests must run without a DOM');
    const track = createTrack(def);
    try {
      for (const key of [
        'id', 'name', 'theme', 'def', 'group', 'curve', 'length', 'width',
        'boundingRadius', 'center', 'minY', 'maxY', 'checkpoints',
        'spawnPoints', 'itemBoxSpots', 'boostPads', 'waterZones',
        'shoulderType', 'minimap', 'project', 'surfaceAt', 'respawnPoint',
        'update', 'dispose',
      ]) {
        assert.ok(key in track, `missing surface key: ${key}`);
      }
      assert.equal(track.id, def.id);
      assert.equal(track.def, def);
      assert.ok(track.group instanceof THREE.Group);
      assert.ok(track.curve instanceof THREE.CatmullRomCurve3);
      assert.ok(track.group.children.length <= 30, `too many meshes: ${track.group.children.length}`);
      const expectedShoulder = { sunset: 'grass', lagoon: 'sand', peaks: 'snow' }[def.theme];
      assert.equal(track.shoulderType, expectedShoulder);
      deepFiniteCheck(label, track);
    } finally {
      track.dispose();
    }
  });

  test(`${label}: curve is closed and length is in the design band`, () => {
    const track = createTrack(def);
    try {
      assert.equal(track.curve.closed, true);
      const a = track.curve.getPointAt(0);
      const b = track.curve.getPointAt(1);
      assert.ok(a.distanceTo(b) < 1e-6, 'curve endpoints must coincide');
      assert.ok(track.length >= 800 && track.length <= 1600, `length ${track.length} outside 800..1600`);
      assert.ok(track.length >= 900 && track.length <= 1400, `length ${track.length} outside design band 900..1400`);
      assert.equal(track.length, track.curve.getLength());
    } finally {
      track.dispose();
    }
  });

  test(`${label}: 16 checkpoints evenly spaced by arc length`, () => {
    const track = createTrack(def);
    try {
      assert.equal(track.checkpoints.length, 16);
      let prev = null;
      for (let i = 0; i < 16; i++) {
        const cp = track.checkpoints[i];
        assert.ok(Math.abs(cp.t - i / 16) < 1e-12, `checkpoint ${i} t=${cp.t}`);
        const onCurve = track.curve.getPointAt(i / 16);
        assert.ok(cp.position.distanceTo(onCurve) < 1e-6, `checkpoint ${i} off curve`);
        assert.ok(Math.abs(cp.tangent.length() - 1) < 1e-6, `checkpoint ${i} tangent not unit`);
        if (prev !== null) {
          // chord ≤ arc always; on tight corners (peaks switchbacks) the chord
          // shrinks to ~0.77× arc, so 0.7 is the sanity floor (catches
          // duplicates/degenerate spacing — even spacing itself is the t and
          // on-curve checks above).
          const chord = prev.distanceTo(cp.position);
          const arc = track.length / 16;
          assert.ok(chord > arc * 0.7, `checkpoint ${i} chord ${chord} vs arc ${arc}`);
          assert.ok(chord <= arc + 1e-6, `checkpoint ${i} chord exceeds arc`);
        }
        prev = cp.position;
      }
    } finally {
      track.dispose();
    }
  });

  test(`${label}: 8 spawn points behind the start line with tangent yaws`, () => {
    const track = createTrack(def);
    try {
      assert.equal(track.spawnPoints.length, 8);
      const start = track.curve.getPointAt(0);
      const startTan = track.curve.getTangentAt(0);
      const seen = new Set();
      for (const sp of track.spawnPoints) {
        const v = new THREE.Vector3().subVectors(sp.position, start);
        v.y = 0;
        const along = v.dot(new THREE.Vector3(startTan.x, 0, startTan.z).normalize());
        assert.ok(along < -3, `spawn not behind the line (along=${along.toFixed(2)})`);
        assert.ok(v.length() > 4 && v.length() < 30, `spawn distance ${v.length().toFixed(2)} out of 4..30`);
        // yaw: quaternion forward must match the local tangent
        const fwd = new THREE.Vector3(0, 0, 1).applyQuaternion(sp.quaternion);
        const pr = track.project(sp.position);
        const tan = track.curve.getTangentAt(pr.t);
        assert.ok(fwd.dot(tan) > 0.99, `spawn yaw off tangent (dot=${fwd.dot(tan).toFixed(4)})`);
        assert.ok(Math.abs(pr.lateral) < 2.5, `spawn too far off centerline: ${pr.lateral}`);
        const key = `${sp.position.x.toFixed(2)},${sp.position.z.toFixed(2)}`;
        assert.ok(!seen.has(key), 'duplicate spawn position');
        seen.add(key);
      }
      // 2 columns × 4 rows: 4 distinct arc-length "back" distances behind the
      // line, 2 lateral offsets each. (Euclidean projection onto the start
      // tangent jitters between grid columns; project().t recovers the arc
      // distance exactly enough that same-row spawns agree to <0.01 m.)
      const backs = new Set();
      for (const sp of track.spawnPoints) {
        const pr = track.project(sp.position);
        backs.add(Math.round((((1 - pr.t) % 1) + 1) % 1 * track.length * 100) / 100);
      }
      assert.equal(backs.size, 4, `expected 4 grid rows, got ${backs.size}`);
    } finally {
      track.dispose();
    }
  });

  test(`${label}: project() recovers t and lateral on/off the centerline`, () => {
    const track = createTrack(def);
    try {
      const half = track.width / 2;
      const us = [0.0, 0.07, 0.19, 0.31, 0.44, 0.57, 0.63, 0.71, 0.83, 0.92];
      for (const u of us) {
        // on the centerline
        const p = track.curve.getPointAt(u);
        const pr = track.project(p);
        assert.ok(Math.abs(pr.t - u) < 0.002, `project t ${pr.t} vs u ${u} (d=${(pr.t - u).toFixed(5)})`);
        assert.ok(Math.abs(pr.lateral) < 0.05, `project lateral ${pr.lateral} on centerline`);
        assert.ok(pr.dist < 0.05, `project dist ${pr.dist}`);
        assert.ok(Math.abs(pr.groundY - p.y) < 0.01, `project groundY ${pr.groundY} vs ${p.y}`);
        // offset laterally by +3 and −3 (sign must follow right = (−tz, tx))
        for (const off of [3, -3]) {
          const q = pointAtLateral(track.curve, u, off);
          const pr2 = track.project(q);
          assert.ok(Math.abs(pr2.lateral - off) < 0.35, `project lateral ${pr2.lateral} for offset ${off} at u=${u}`);
          assert.ok(Math.abs(pr2.t - u) < 0.004, `project t drift for offset point at u=${u}`);
        }
        assert.ok(half > 0);
      }
    } finally {
      track.dispose();
    }
  });

  test(`${label}: surfaceAt road/shoulder/water semantics`, () => {
    const track = createTrack(def);
    try {
      const half = track.width / 2;
      // u values clear of any water zone windows (lagoon zones: .545-.745, .25-.395)
      const clearUs = def.waterZones?.length
        ? [0.05, 0.15, 0.45, 0.8, 0.95]
        : [0.05, 0.2, 0.4, 0.6, 0.8, 0.95];
      for (const u of clearUs) {
        const onRoad = track.surfaceAt(pointAtLateral(track.curve, u, 0));
        assert.equal(onRoad.type, 'road', `u=${u} expected road`);
        assert.equal(onRoad.grip, 1);
        assert.equal(onRoad.maxSpeedMul, 1);
        assert.ok(Math.abs(onRoad.groundY - track.curve.getPointAt(u).y) < 0.01);

        const edge = track.surfaceAt(pointAtLateral(track.curve, u, half - 0.2));
        assert.equal(edge.type, 'road', `u=${u} near-edge expected road`);

        const shoulder = track.surfaceAt(pointAtLateral(track.curve, u, half + 3));
        assert.equal(shoulder.type, track.shoulderType, `u=${u} expected ${track.shoulderType} shoulder`);
        assert.ok(Math.abs(shoulder.grip - 0.55) < 1e-9, 'shoulder grip');
        assert.ok(Math.abs(shoulder.maxSpeedMul - 0.62) < 1e-9, 'shoulder mul');

        const far = track.surfaceAt(pointAtLateral(track.curve, u, half + 10));
        assert.equal(far.type, track.shoulderType, `u=${u} far shoulder`);
      }
      if (def.waterZones?.length) {
        assert.equal(track.waterZones.length, def.waterZones.length);
        for (let zi = 0; zi < def.waterZones.length; zi++) {
          const z = def.waterZones[zi];
          const resolved = track.waterZones[zi];
          assert.equal(resolved.side, z.side);
          assert.equal(resolved.y, def.waterLevel, 'water level from def');
          const u = (z.t0 + z.t1) / 2;
          const s = z.side === 'left' ? -1 : 1; // side 'left' ⇒ lateral < 0
          const wet = track.surfaceAt(pointAtLateral(track.curve, u, s * (half + 3)));
          assert.equal(wet.type, 'water', `zone ${zi} water point`);
          assert.ok(Math.abs(wet.grip - 0.2) < 1e-9);
          assert.ok(Math.abs(wet.maxSpeedMul - 0.35) < 1e-9);
          assert.ok(Math.abs(wet.groundY - resolved.y) < 1e-9, 'water groundY = zone level');
          // opposite side of the same u must NOT be water
          const dry = track.surfaceAt(pointAtLateral(track.curve, u, -s * (half + 3)));
          assert.notEqual(dry.type, 'water', `zone ${zi} wrong-side water leak`);
          // on the road inside the zone window must still be road
          const road = track.surfaceAt(pointAtLateral(track.curve, u, 0));
          assert.equal(road.type, 'road', `zone ${zi} road override`);
        }
      } else {
        assert.equal(track.waterZones.length, 0);
      }
    } finally {
      track.dispose();
    }
  });

  test(`${label}: respawnPoint lands near the curve, pulled toward center`, () => {
    const track = createTrack(def);
    try {
      for (const u of [0.1, 0.35, 0.6, 0.85]) {
        const off = pointAtLateral(track.curve, u, 4);
        const rp = track.respawnPoint(off);
        assert.ok(rp.position instanceof THREE.Vector3);
        assert.ok(rp.quaternion instanceof THREE.Quaternion);
        const pr = track.project(rp.position);
        // 4 m out → pulled 1.5 m toward the line → 2.5 m remaining
        assert.ok(Math.abs(Math.abs(pr.lateral) - 2.5) < 0.4, `respawn lateral ${pr.lateral}`);
        assert.ok(Math.abs(rp.position.y - (pr.groundY + 0.05)) < 0.06, 'respawn y = groundY + 0.05');
        const fwd = new THREE.Vector3(0, 0, 1).applyQuaternion(rp.quaternion);
        const tan = track.curve.getTangentAt(pr.t);
        assert.ok(fwd.dot(tan) > 0.99, 'respawn yaw along tangent');
        assert.ok(pr.dist < 5, `respawn ${pr.dist} m from centerline`);
      }
    } finally {
      track.dispose();
    }
  });

  test(`${label}: boost pads and item box spots sit on the road`, () => {
    const track = createTrack(def);
    try {
      const half = track.width / 2;
      assert.ok(track.boostPads.length >= 2 && track.boostPads.length <= 5);
      for (const pad of track.boostPads) {
        const pr = track.project(pad.position);
        assert.ok(
          Math.abs(pr.lateral) + pad.size.w / 2 < half + 1,
          `pad off road: lat=${pr.lateral.toFixed(2)} w=${pad.size.w}`,
        );
        assert.ok(Math.abs(pad.position.y - (pr.groundY + 0.04)) < 0.06, 'pad y above road');
        const fwd = new THREE.Vector3(Math.sin(pad.yaw), 0, Math.cos(pad.yaw));
        const tan = track.curve.getTangentAt(pr.t);
        assert.ok(fwd.dot(new THREE.Vector3(tan.x, 0, tan.z).normalize()) > 0.99, 'pad yaw along track');
        assert.ok(pad.size.w > 0 && pad.size.l > 0);
      }
      assert.ok(track.itemBoxSpots.length >= 12);
      for (const spot of track.itemBoxSpots) {
        const pr = track.project(spot.position);
        assert.ok(Math.abs(pr.lateral) < half - 0.4, `box off road: lat=${pr.lateral.toFixed(2)}`);
        assert.ok(Math.abs(spot.position.y - (pr.groundY + 1.0)) < 0.06, 'box hover height');
      }
    } finally {
      track.dispose();
    }
  });

  test(`${label}: minimap points within bounds`, () => {
    const track = createTrack(def);
    try {
      const { points, bounds } = track.minimap;
      assert.ok(points.length >= 60 && points.length <= 240, `minimap resolution ${points.length}`);
      for (const k of ['minX', 'maxX', 'minZ', 'maxZ']) assertFinite(`bounds.${k}`, bounds[k]);
      assert.ok(bounds.minX < bounds.maxX && bounds.minZ < bounds.maxZ);
      for (const [x, z] of points) {
        assert.ok(x >= bounds.minX - 1e-9 && x <= bounds.maxX + 1e-9, `minimap x ${x}`);
        assert.ok(z >= bounds.minZ - 1e-9 && z <= bounds.maxZ + 1e-9, `minimap z ${z}`);
      }
      // bounds must roughly cover the actual curve extent
      assert.ok(bounds.maxX - bounds.minX > 50 && bounds.maxZ - bounds.minZ > 50);
    } finally {
      track.dispose();
    }
  });

  test(`${label}: sections do not self-intersect (min separation)`, () => {
    const track = createTrack(def);
    try {
      const S = 600;
      const P = [];
      for (let i = 0; i < S; i++) P.push(track.curve.getPointAt(i / S));
      const minSep = track.width + 8;
      let worst = Infinity;
      for (let i = 0; i < S; i++) {
        for (let j = i + 30; j < S; j++) {
          const arc = (Math.abs(i - j) / S) * track.length;
          const arcWrapped = Math.min(arc, track.length - arc);
          if (arcWrapped < 70) continue; // adjacent-in-arclength sections may hug
          const d = Math.hypot(P[i].x - P[j].x, P[i].z - P[j].z);
          if (d < worst) worst = d;
        }
      }
      assert.ok(worst >= minSep, `sections come within ${worst.toFixed(1)} m (< ${minSep})`);
    } finally {
      track.dispose();
    }
  });

  test(`${label}: update() animates and dispose() cleans up`, () => {
    const track = createTrack(def);
    const meshCount = track.group.children.length;
    assert.ok(meshCount > 0);
    for (let i = 0; i < 30; i++) track.update(1 / 60, i / 60); // must not throw
    track.dispose();
    assert.equal(track.group.children.length, 0, 'dispose must clear meshes');
    track.update(1 / 60, 1); // still safe after dispose
    track.dispose(); // idempotent
  });
}