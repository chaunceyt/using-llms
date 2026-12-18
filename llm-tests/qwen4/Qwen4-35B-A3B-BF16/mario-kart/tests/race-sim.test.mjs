// Turbo Kart — headless race simulation test (CONTRACT §7, Agent A3).
//
// Builds an inline FAKE circular track (CatmullRomCurve3, radius 120, flat,
// width 14, 16 checkpoints) implementing the Track API subset — does NOT
// import A4's track.js. Runs 4 karts + 4 AI controllers (no items system)
// through a 3-lap race at dt=1/60 and asserts the whole vehicle/race/AI
// stack works headlessly: clean laps, gate-validated lap counting, sorted
// standings, frozen grid during countdown, no NaN, mini-turbo payoff.

import test from 'node:test';
import assert from 'node:assert';
import * as THREE from 'three';

import { events } from '../src/core/events.js';
import { CHARACTERS } from '../src/game/characters.js';
import { createKart } from '../src/game/kart.js';
import { createRace } from '../src/game/race.js';
import { createAI, DIFFICULTY } from '../src/game/ai.js';

// ---------------------------------------------------------------------------
// Fake track — circle of radius 120, flat (y=0), width 14, 16 gates
// ---------------------------------------------------------------------------

function makeFakeTrack() {
  const R = 120;
  const pts = [];
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * R, 0, Math.sin(a) * R));
  }
  const curve = new THREE.CatmullRomCurve3(pts, true, 'centripetal');
  const length = curve.getLength();
  const width = 14;
  const UP = new THREE.Vector3(0, 1, 0);

  // coarse polyline for project()
  const SAMPLES = 720;
  const sx = new Float64Array(SAMPLES);
  const sz = new Float64Array(SAMPLES);
  for (let i = 0; i < SAMPLES; i++) {
    const p = curve.getPointAt(i / SAMPLES);
    sx[i] = p.x;
    sz[i] = p.z;
  }

  const checkpoints = [];
  for (let i = 0; i < 16; i++) {
    const u = i / 16;
    checkpoints.push({
      position: curve.getPointAt(u),
      tangent: curve.getTangentAt(u),
      t: u,
    });
  }

  // 8 grid slots: 2 cols x 4 rows, ~2.6 m row spacing, BEFORE the start line
  const spawnPoints = [];
  for (let i = 0; i < 8; i++) {
    const row = Math.floor(i / 2);
    const col = i % 2;
    const u = ((1 - 0.006 - row * 0.0035) % 1 + 1) % 1;
    const p = curve.getPointAt(u);
    const tan = curve.getTangentAt(u);
    const lat = col === 0 ? -1.3 : 1.3; // right = tangent × up = (-tz, 0, tx)
    const position = new THREE.Vector3(p.x + -tan.z * lat, 0.05, p.z + tan.x * lat);
    const yaw = Math.atan2(tan.x, tan.z);
    const quaternion = new THREE.Quaternion().setFromAxisAngle(UP, yaw);
    spawnPoints.push({ position, quaternion });
  }

  const _p = new THREE.Vector3();
  const _tan = new THREE.Vector3();

  function project(pos) {
    // coarse nearest sample
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < SAMPLES; i++) {
      const dx = pos.x - sx[i];
      const dz = pos.z - sz[i];
      const d = dx * dx + dz * dz;
      if (d < bestD) { bestD = d; best = i; }
    }
    // local refinement over ±1 sample
    let bu = best / SAMPLES;
    let bd = bestD;
    const u0 = ((best - 1) / SAMPLES + 1) % 1;
    const step = 2 / SAMPLES / 24;
    for (let k = 0; k <= 24; k++) {
      const u = (u0 + k * step) % 1;
      curve.getPointAt(u, _p);
      const dx = pos.x - _p.x;
      const dz = pos.z - _p.z;
      const d = dx * dx + dz * dz;
      if (d < bd) { bd = d; bu = u; }
    }
    curve.getPointAt(bu, _p);
    curve.getTangentAt(bu, _tan);
    const dx = pos.x - _p.x;
    const dz = pos.z - _p.z;
    const lateral = dx * -_tan.z + dz * _tan.x;
    return { t: bu, lateral, groundY: 0, dist: Math.sqrt(bd) };
  }

  function surfaceAt(pos) {
    const pr = project(pos);
    if (Math.abs(pr.lateral) <= width / 2) {
      return { type: 'road', grip: 1, maxSpeedMul: 1, groundY: 0 };
    }
    return { type: 'grass', grip: 0.55, maxSpeedMul: 0.62, groundY: 0 };
  }

  function respawnPoint(pos) {
    const pr = project(pos);
    curve.getPointAt(pr.t, _p);
    curve.getTangentAt(pr.t, _tan);
    const dx = _p.x - pos.x;
    const dz = _p.z - pos.z;
    const d = Math.hypot(dx, dz);
    const pull = Math.min(d, 1.5);
    const nx = d > 1e-4 ? pos.x + (dx / d) * pull : pos.x;
    const nz = d > 1e-4 ? pos.z + (dz / d) * pull : pos.z;
    const yaw = Math.atan2(_tan.x, _tan.z);
    return {
      position: new THREE.Vector3(nx, 0.05, nz),
      quaternion: new THREE.Quaternion().setFromAxisAngle(UP, yaw),
    };
  }

  return {
    group: new THREE.Group(),
    curve,
    length,
    width,
    boundingRadius: R + 30,
    checkpoints,
    spawnPoints,
    itemBoxSpots: [],
    boostPads: [],
    project,
    surfaceAt,
    respawnPoint,
    minimap: { points: [], bounds: { minX: -R, maxX: R, minZ: -R, maxZ: R } },
    update() {},
    dispose() {},
  };
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const ZERO_INPUT = { steer: 0, throttle: 0, brake: 0, drift: false, useItem: false };
const DT = 1 / 60;

function checkStandingsSorted(race, karts) {
  const s = race.standings;
  assert.equal(s.length, karts.length);
  const finishedSet = new Set(race.finishOrder.map((e) => e.kart));
  const timeOf = new Map(race.finishOrder.map((e) => [e.kart, e.time]));
  for (let i = 0; i < s.length - 1; i++) {
    const a = s[i];
    const b = s[i + 1];
    const aFin = finishedSet.has(a);
    const bFin = finishedSet.has(b);
    if (aFin && !bFin) continue;
    assert.ok(!(!aFin && bFin), 'standings: unfinished kart ranked above a finished one');
    if (aFin && bFin) {
      assert.ok(timeOf.get(a) <= timeOf.get(b) + 1e-9, 'standings: finish times out of order');
    } else {
      assert.ok(
        race.progress(a) >= race.progress(b) - 1e-6,
        `standings: progress out of order (${race.progress(a)} < ${race.progress(b)})`,
      );
    }
  }
  for (let i = 0; i < s.length; i++) {
    assert.equal(race.placeOf(s[i]), i + 1, 'placeOf inconsistent with standings');
  }
}

// ---------------------------------------------------------------------------
// Test 1 — full headless race
// ---------------------------------------------------------------------------

test('race sim: 4 AI karts complete 3 laps of the r=120 circle cleanly', () => {
  assert.equal(CHARACTERS.length, 6);
  // difficulty presets expose [min,max] skill bands for main.js
  for (const key of ['easy', 'normal', 'hard']) {
    const band = DIFFICULTY[key].skill;
    assert.ok(Array.isArray(band) && band.length === 2 && band[0] < band[1], `DIFFICULTY.${key}.skill`);
  }

  const track = makeFakeTrack();
  assert.ok(track.length > 700 && track.length < 810, `curve length ${track.length}`);

  const karts = [];
  for (let i = 0; i < 4; i++) {
    const c = CHARACTERS[i];
    const k = createKart({ character: c, isPlayer: false, name: c.name });
    const sp = track.spawnPoints[i % track.spawnPoints.length];
    k.respawn(sp.position, sp.quaternion);
    karts.push(k);
  }

  const race = createRace({ track, karts, laps: 3 });
  const skills = [0.8, 0.75, 0.7, 0.65];
  const lanes = [-0.45, -0.15, 0.15, 0.45];
  const ais = karts.map((k, i) =>
    createAI({ kart: k, track, race, skill: skills[i], lane: lanes[i] }));

  // event tracking
  const countdownNs = [];
  let goCount = 0;
  const lapCounts = new Map(karts.map((k) => [k, 0]));
  const finishPlaces = [];
  const wrongWayOn = [];
  const offs = [
    events.on('race:countdown', ({ n }) => countdownNs.push(n)),
    events.on('race:go', () => { goCount++; }),
    events.on('race:lap', ({ kart }) => lapCounts.set(kart, (lapCounts.get(kart) || 0) + 1)),
    events.on('kart:finish', ({ place }) => finishPlaces.push(place)),
    events.on('race:wrongway', ({ on }) => { if (on) wrongWayOn.push(1); }),
  ];

  race.start();
  assert.equal(race.state, 'countdown');
  assert.equal(race.canDrive, false);
  assert.deepEqual(countdownNs, [3]);

  const startPos = karts.map((k) => k.position.clone());
  const lapHistory = karts.map(() => []);
  const progHistory = karts.map(() => 0);
  let simT = 0;
  let frame = 0;
  let sawGo = false;
  const MAX_T = 240;

  while (race.state !== 'finished' && simT < MAX_T) {
    race.update(DT);
    simT += DT;
    frame++;
    if (!sawGo && race.canDrive) sawGo = true;

    for (let i = 0; i < karts.length; i++) {
      const k = karts[i];
      const inp = race.canDrive ? ais[i].update(DT) : ZERO_INPUT;
      const surface = track.surfaceAt(k.position);
      k.update(DT, inp, surface);

      // no NaN anywhere
      assert.ok(Number.isFinite(k.position.x) && Number.isFinite(k.position.y) &&
        Number.isFinite(k.position.z), `kart ${i} NaN position @${simT.toFixed(2)}`);
      assert.ok(Number.isFinite(k.speed), `kart ${i} NaN speed @${simT.toFixed(2)}`);
      assert.ok(Number.isFinite(k.yaw), `kart ${i} NaN yaw @${simT.toFixed(2)}`);
      assert.ok(Number.isFinite(k.velocity.x) && Number.isFinite(k.velocity.z),
        `kart ${i} NaN velocity @${simT.toFixed(2)}`);

      // countdown freeze: nothing moves (x/z) before GO
      if (!sawGo) {
        const dxz = Math.hypot(k.position.x - startPos[i].x, k.position.z - startPos[i].z);
        assert.ok(dxz < 1e-9, `kart ${i} moved during countdown (xz ${dxz})`);
        assert.equal(k.speed, 0, `kart ${i} has speed during countdown`);
        assert.equal(race.canDrive, false);
      }

      // lap sequence tracking (1 → 2 → 3, never anything else)
      const lap = race.lapOf(k);
      const hist = lapHistory[i];
      if (hist.length === 0 || hist[hist.length - 1] !== lap) hist.push(lap);

      // progress monotonic (tiny epsilon for float noise)
      const pr = race.progress(k);
      assert.ok(pr >= progHistory[i] - 1e-6,
        `kart ${i} progress regressed ${progHistory[i]} → ${pr} @${simT.toFixed(2)}`);
      progHistory[i] = Math.max(progHistory[i], pr);

      // karts stay on the road (anti-beaching)
      const lat = Math.abs(track.project(k.position).lateral);
      assert.ok(lat < track.width / 2 + 1.5,
        `kart ${i} left the road (lateral ${lat.toFixed(2)}) @${simT.toFixed(2)}`);
    }

    if (frame % 15 === 0) checkStandingsSorted(race, karts);
  }

  for (const off of offs) off();

  // --- countdown ---
  assert.ok(sawGo, 'race:go never fired');
  assert.equal(goCount, 1);
  assert.deepEqual(countdownNs, [3, 2, 1]);

  // --- everything finished in time ---
  assert.equal(race.state, 'finished',
    `race not finished after ${MAX_T}s (state=${race.state}, simT=${simT.toFixed(1)})`);
  assert.ok(simT < MAX_T);
  assert.equal(race.finishOrder.length, 4);
  assert.deepEqual(finishPlaces.sort((a, b) => a - b), [1, 2, 3, 4]);
  assert.deepEqual(race.finishOrder.map((e) => e.place).sort((a, b) => a - b), [1, 2, 3, 4]);

  for (const e of race.finishOrder) {
    assert.ok(karts.includes(e.kart), 'finishOrder kart unknown');
    assert.ok(Number.isFinite(e.time) && e.time > 30, `finish time ${e.time}`);
    assert.ok(Number.isFinite(e.bestLap) && e.bestLap > 12 && e.bestLap < 90,
      `bestLap ${e.bestLap} outside sane band`);
    assert.equal(e.laps, 3);
  }

  // --- laps validated by gates: each kart saw exactly 1→2→3 ---
  for (let i = 0; i < karts.length; i++) {
    assert.deepEqual(lapHistory[i], [1, 2, 3],
      `kart ${i} lap sequence ${JSON.stringify(lapHistory[i])}`);
    assert.equal(race.lapOf(karts[i]), 3);
    // race:lap fires for laps 2 and 3 (final completion emits kart:finish)
    assert.equal(lapCounts.get(karts[i]), 2, `kart ${i} race:lap count`);
    // progress ends at ≥ 3 laps
    assert.ok(race.progress(karts[i]) >= 3,
      `kart ${i} final progress ${race.progress(karts[i])} < 3`);
  }

  // clean driving → no wrong-way warnings
  assert.equal(wrongWayOn.length, 0, 'wrong-way fired during a clean race');

  // final standings consistency
  checkStandingsSorted(race, karts);
});

// ---------------------------------------------------------------------------
// Test 2 — drift / mini-turbo actually pays off
// ---------------------------------------------------------------------------

test('drift: hop → charge tiers → mini-turbo boosts top speed', () => {
  const kart = createKart({ character: CHARACTERS[0], name: 'Tester' });
  kart.respawn(new THREE.Vector3(0, 0, 0), new THREE.Quaternion());
  const road = { type: 'road', grip: 1, maxSpeedMul: 1, groundY: 0 };

  let hopSeen = false;
  let driftDir = 0;
  const tiers = [];
  let turboTier = 0;
  const offs = [
    events.on('kart:hop', ({ kart: k }) => { if (k === kart) hopSeen = true; }),
    events.on('kart:drift-start', ({ kart: k, dir }) => { if (k === kart) driftDir = dir; }),
    events.on('kart:drift-tier', ({ kart: k, tier }) => { if (k === kart) tiers.push(tier); }),
    events.on('kart:mini-turbo', ({ kart: k, tier }) => { if (k === kart) turboTier = tier; }),
  ];

  // 3 s of straight-line acceleration
  for (let i = 0; i < 180; i++) {
    kart.update(DT, { steer: 0, throttle: 1, brake: 0, drift: false }, road);
  }
  const baseSpeed = kart.speed;
  assert.ok(baseSpeed > 20, `baseline speed ${baseSpeed}`);

  // 2.5 s of held right drift
  for (let i = 0; i < 150; i++) {
    kart.update(DT, { steer: 1, throttle: 1, brake: 0, drift: true }, road);
  }
  assert.ok(hopSeen, 'no hop on drift press');
  assert.equal(driftDir, 1, 'drift direction should be right (+1)');
  assert.ok(kart.drifting, 'kart not drifting while held');
  assert.ok(tiers.length >= 1, `no drift tiers reached (charge ${kart.driftCharge})`);
  assert.deepEqual(tiers, tiers.slice().sort((a, b) => a - b));

  // release → mini-turbo
  for (let i = 0; i < 20; i++) {
    kart.update(DT, { steer: 0, throttle: 1, brake: 0, drift: false }, road);
  }
  for (const off of offs) off();
  assert.ok(turboTier >= 1, 'no mini-turbo on drift release');
  assert.ok(kart.boosting && kart.boostTimer > 0, 'boost not active after mini-turbo');

  // the boost must actually raise achievable speed
  let maxSeen = 0;
  for (let i = 0; i < 300; i++) {
    kart.update(DT, { steer: 0, throttle: 1, brake: 0, drift: false }, road);
    maxSeen = Math.max(maxSeen, kart.speed);
  }
  assert.ok(maxSeen > baseSpeed + 1.5,
    `mini-turbo did not pay off (max ${maxSeen.toFixed(1)} vs base ${baseSpeed.toFixed(1)})`);
});

// ---------------------------------------------------------------------------
// Test 3 — spin-out, invincibility, shrink, respawn
// ---------------------------------------------------------------------------

test('kart: spinout cuts speed, star protects, shrink slows, respawn resets', () => {
  const kart = createKart({ character: CHARACTERS[2], name: 'Subject' });
  kart.respawn(new THREE.Vector3(10, 0, 20), new THREE.Quaternion());
  const road = { type: 'road', grip: 1, maxSpeedMul: 1, groundY: 0 };

  // accelerate
  for (let i = 0; i < 240; i++) {
    kart.update(DT, { steer: 0, throttle: 1, brake: 0, drift: false }, road);
  }
  const fast = kart.speed;
  assert.ok(fast > 22, `setup speed ${fast}`);

  // spinout: immediate ~60% cut + event + control lock
  let spun = 0;
  const offSpin = events.on('kart:spinout', ({ kart: k }) => { if (k === kart) spun++; });
  kart.spinOut(1.4);
  offSpin();
  assert.equal(spun, 1);
  assert.ok(kart.speed < fast * 0.55, `spinout did not cut speed (${kart.speed} vs ${fast})`);
  // spin: accumulate wrapped yaw delta over the full 1.4 s (~3 revs ≈ 18.8 rad)
  let spinRad = 0;
  let prevY = kart.yaw;
  for (let i = 0; i < 84; i++) {
    kart.update(DT, { steer: 1, throttle: 1, brake: 0, drift: false }, road);
    let dy = kart.yaw - prevY;
    if (dy > Math.PI) dy -= Math.PI * 2;
    if (dy < -Math.PI) dy += Math.PI * 2;
    if (dy > 0) spinRad += dy;
    prevY = kart.yaw;
  }
  assert.ok(spinRad > 12, `kart did not spin ~3 revs (rotated ${spinRad.toFixed(1)} rad)`);
  // controls stay locked through the whole 1.4 s
  for (let i = 0; i < 10; i++) {
    kart.update(DT, { steer: 0, throttle: 1, brake: 0, drift: false }, road);
  }
  assert.ok(Math.abs(kart.speed) < 3, `speed recovered too fast during spin (${kart.speed})`);

  // invincibility blocks spinout and expires
  kart.setInvincible(2);
  assert.equal(kart.isInvincible(), true);
  const before = kart.speed;
  kart.spinOut(1.4);
  assert.equal(kart.speed, before, 'spinout should be blocked while invincible');
  for (let i = 0; i < 130; i++) {
    kart.update(DT, { steer: 0, throttle: 0, brake: 1, drift: false }, road);
  }
  assert.equal(kart.isInvincible(), false, 'invincibility did not expire');

  // shrink reduces top speed
  const full = createKart({ character: CHARACTERS[2], name: 'Full' });
  full.respawn(new THREE.Vector3(0, 0, 0), new THREE.Quaternion());
  const shrunk = createKart({ character: CHARACTERS[2], name: 'Small' });
  shrunk.respawn(new THREE.Vector3(0, 0, 0), new THREE.Quaternion());
  shrunk.setShrunk(true);
  assert.equal(shrunk.isShrunk, true);
  for (let i = 0; i < 600; i++) {
    full.update(DT, { steer: 0, throttle: 1, brake: 0, drift: false }, road);
    shrunk.update(DT, { steer: 0, throttle: 1, brake: 0, drift: false }, road);
  }
  assert.ok(shrunk.speed < full.speed * 0.85,
    `shrunk top speed ${shrunk.speed} not below full ${full.speed}`);

  // respawn: hard reset
  kart.respawn(new THREE.Vector3(-5, 0, 7),
    new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), 1.23));
  assert.equal(kart.speed, 0);
  assert.equal(kart.position.x, -5);
  assert.equal(kart.position.z, 7);
  assert.ok(Math.abs(kart.yaw - 1.23) < 1e-6, `yaw ${kart.yaw}`);
  assert.equal(kart.airborne, false);
  assert.equal(kart.drifting, false);
  assert.equal(kart.boosting, false);
});

// ---------------------------------------------------------------------------
// Test 4 — race countdown timing + anti-cheese lap rules
// ---------------------------------------------------------------------------

test('race: countdown gates canDrive; reversing over the line never laps', () => {
  const track = makeFakeTrack();
  const karts = [];
  for (let i = 0; i < 2; i++) {
    const k = createKart({ character: CHARACTERS[i], name: `K${i}` });
    const sp = track.spawnPoints[i];
    k.respawn(sp.position, sp.quaternion);
    karts.push(k);
  }
  const race = createRace({ track, karts, laps: 3 });

  const ns = [];
  let goCount = 0;
  const offs = [
    events.on('race:countdown', ({ n }) => ns.push(n)),
    events.on('race:go', () => { goCount++; }),
  ];

  race.start();
  assert.equal(race.state, 'countdown');
  let simT = 0;
  while (race.state === 'countdown' && simT < 10) {
    race.update(DT);
    simT += DT;
    if (race.state === 'countdown') assert.equal(race.canDrive, false);
  }
  for (const off of offs) off();
  assert.deepEqual(ns, [3, 2, 1]);
  assert.equal(goCount, 1);
  assert.equal(race.state, 'racing');
  assert.equal(race.canDrive, true);
  assert.ok(simT > 2.5 && simT < 4.0, `countdown lasted ${simT}s (want ~3.2)`);

  // --- anti-cheese: a kart parked just past the line that reverses over it
  // gains no lap and no progress regression ---
  const solo = createKart({ character: CHARACTERS[0], name: 'Solo' });
  // place at u = 0.02 (just past the start line)
  const u = 0.02;
  const p = track.curve.getPointAt(u);
  const tan = track.curve.getTangentAt(u);
  solo.respawn(
    new THREE.Vector3(p.x, 0.05, p.z),
    new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.atan2(tan.x, tan.z)),
  );
  const soloRace = createRace({ track, karts: [solo], laps: 3 });
  let lapEvents = 0;
  const offLap = events.on('race:lap', () => { lapEvents++; });
  soloRace.start();
  for (let i = 0; i < 220; i++) soloRace.update(DT); // blow through countdown
  assert.equal(soloRace.state, 'racing');
  soloRace.update(DT); // establishes lastT ≈ 0.02

  // teleport backwards over the seam (simulates reversing across the line)
  const uBack = 0.985;
  const pb = track.curve.getPointAt(uBack);
  const tb = track.curve.getTangentAt(uBack);
  solo.respawn(
    new THREE.Vector3(pb.x, 0.05, pb.z),
    new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.atan2(tb.x, tb.z)),
  );
  const progBefore = soloRace.progress(solo);
  soloRace.update(DT);
  soloRace.update(DT);
  assert.equal(soloRace.lapOf(solo), 1, 'lap gained/lost by reversing over the line');
  assert.equal(lapEvents, 0, 'race:lap fired without gates');
  assert.ok(soloRace.progress(solo) >= progBefore - 1e-9, 'progress regressed on reverse');
  offLap();
});