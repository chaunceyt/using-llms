// End-to-end integration test: replicates main.js's frame loop headlessly
// (no renderer/DOM/audio) and runs full 8-kart races with items on every
// real track. Catches cross-module wiring bugs the unit tests miss.

import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';

import { events } from '../src/core/events.js';
import { CHARACTERS } from '../src/game/characters.js';
import { createKart } from '../src/game/kart.js';
import { createRace } from '../src/game/race.js';
import { createAI } from '../src/game/ai.js';
import { createTrack } from '../src/game/track.js';
import { TRACKS } from '../src/game/tracks/index.js';
import { buildEnvironment } from '../src/game/environment.js';
import { createItemSystem } from '../src/game/items.js';

function buildWorld(def) {
  const scene = new THREE.Scene();
  const track = createTrack(def);
  scene.add(track.group);
  const environment = buildEnvironment(scene, track);

  const karts = [];
  const playerKart = createKart({ character: CHARACTERS[0], isPlayer: true, name: CHARACTERS[0].name });
  karts.push(playerKart);
  const others = CHARACTERS.filter((c) => c.id !== CHARACTERS[0].id);
  for (let i = 0; i < 7; i++) {
    const c = others[i % others.length];
    karts.push(createKart({ character: c, isPlayer: false, name: c.name }));
  }

  const slotOrder = [4, 0, 1, 2, 3, 5, 6, 7];
  slotOrder.forEach((slotIdx, kartIdx) => {
    const sp = track.spawnPoints[slotIdx % track.spawnPoints.length];
    karts[kartIdx].respawn(sp.position, sp.quaternion);
  });
  for (const k of karts) scene.add(k.group);

  const race = createRace({ track, karts, laps: 3 });
  const ais = [];
  for (let i = 1; i < karts.length; i++) {
    const lane = (((i - 1) % 4) - 1.5) * 0.42;
    ais.push(createAI({ kart: karts[i], track, race, skill: 0.5 + 0.05 * i, lane }));
  }
  // player kart also AI-driven for the sim
  const playerAI = createAI({ kart: playerKart, track, race, skill: 0.7, lane: 0 });

  const items = createItemSystem({ track, karts, getPlace: (kart) => race.placeOf(kart) });
  scene.add(items.group);

  return { scene, track, environment, karts, ais, playerAI, items, race, playerKart };
}

function separateKarts(karts) {
  // same pairwise push-out main.js applies
  const MIN = 1.7;
  for (let i = 0; i < karts.length; i++) {
    for (let j = i + 1; j < karts.length; j++) {
      const a = karts[i], b = karts[j];
      const dx = b.position.x - a.position.x;
      const dz = b.position.z - a.position.z;
      const d2 = dx * dx + dz * dz;
      if (d2 > 0.0001 && d2 < MIN * MIN) {
        const d = Math.sqrt(d2);
        const push = (MIN - d) / 2;
        const nx = dx / d, nz = dz / d;
        a.position.x -= nx * push; a.position.z -= nz * push;
        b.position.x += nx * push; b.position.z += nz * push;
      }
    }
  }
}

for (const def of TRACKS) {
  test(`full race integration: ${def.id}`, { timeout: 120000 }, () => {
    const w = buildWorld(def);
    const { track, environment, karts, ais, playerAI, items, race, playerKart } = w;

    // --- countdown gating ---
    assert.equal(race.state, 'grid');
    assert.equal(race.canDrive, false);
    race.start();
    assert.equal(race.state, 'countdown');

    const startPositions = karts.map((k) => k.position.clone());
    for (let i = 0; i < 60; i++) race.update(1 / 60); // 1s of countdown
    for (const k of karts) {
      assert.ok(k.position.distanceTo(startPositions[karts.indexOf(k)]) < 0.001,
        'kart moved during countdown');
    }

    // --- counters wired through the bus (mirrors main.js listeners) ---
    let itemsUsed = 0;
    let waterRespawns = 0;
    let goFired = false;
    let finishFired = false;
    const waterTimers = new Map();
    const subs = [
      events.on('race:go', () => { goFired = true; }),
      events.on('item:used', () => { itemsUsed++; }),
      events.on('kart:water', ({ kart }) => {
        if (!waterTimers.has(kart)) { waterTimers.set(kart, 0.9); waterRespawns++; }
      }),
      events.on('race:finish', () => { finishFired = true; }),
    ];

    // --- run the race exactly like main.js's frame loop ---
    const dt = 1 / 60;
    const padCooldowns = new Map();
    const tmp = new THREE.Vector3();
    let elapsed = 0;
    let maxSteps = 60 * 420; // 7 minutes of sim time max
    let steps = 0;

    // race.state flips to 'finished' 6 s after the PLAYER finishes (grace),
    // but the other karts keep racing — simulate until all 8 have finish
    // entries, exactly like a real results screen would await.
    while (race.finishOrder.length < karts.length && steps < maxSteps) {
      steps++;
      elapsed += dt;
      race.update(dt);

      const playerDone = race.finishOrder.some((e) => e.kart === playerKart);

      // player input (AI-driven in sim)
      let playerInput = { steer: 0, throttle: 0, brake: 0, drift: false };
      if (race.canDrive && !playerDone) {
        const ai = playerAI.update(dt);
        playerInput = { steer: ai.steer, throttle: ai.throttle, brake: ai.brake, drift: ai.drift };
        if (ai.useItem && playerKart.item) items.useItem(playerKart);
      }

      // AI inputs
      for (let i = 0; i < ais.length; i++) {
        const kart = karts[i + 1];
        if (!race.canDrive) { kart._aiInput = { steer: 0, throttle: 0, brake: 0, drift: false }; continue; }
        const aiInput = ais[i].update(dt);
        kart._aiInput = aiInput;
        if (aiInput.useItem && kart.item) items.useItem(kart);
      }

      // physics
      for (const kart of karts) {
        let kInput;
        if (!race.canDrive) kInput = { steer: 0, throttle: 0, brake: 0, drift: false };
        else if (kart.isPlayer) kInput = playerInput;
        else kInput = kart._aiInput || { steer: 0, throttle: 0, brake: 0, drift: false };
        const surface = track.surfaceAt(kart.position);
        kart.update(dt, kInput, surface);
      }

      // boost pads (mirrors main.js)
      for (const kart of karts) {
        let cd = padCooldowns.get(kart);
        if (!cd) { cd = new Map(); padCooldowns.set(kart, cd); }
        for (let p = 0; p < track.boostPads.length; p++) {
          const pad = track.boostPads[p];
          const left = (cd.get(p) || 0) - dt;
          cd.set(p, left);
          if (left > 0 || kart.airborne) continue;
          tmp.copy(kart.position).sub(pad.position);
          tmp.y = 0;
          if (tmp.length() < Math.max(pad.size.w, pad.size.l)) {
            kart.addBoost(1.55, 1.15);
            cd.set(p, 1.5);
          }
        }
      }

      separateKarts(karts);

      // water respawns (mirrors main.js)
      for (const [kart, t] of [...waterTimers]) {
        const nt = t - dt;
        if (nt <= 0) {
          waterTimers.delete(kart);
          const rp = track.respawnPoint(kart.position);
          kart.respawn(rp.position, rp.quaternion);
        } else waterTimers.set(kart, nt);
      }

      items.update(dt);
      track.update(dt, elapsed);
      environment.update(dt, elapsed);

      // sanity: no NaN
      for (const kart of karts) {
        assert.ok(Number.isFinite(kart.position.x) && Number.isFinite(kart.position.y) && Number.isFinite(kart.position.z),
          `NaN position on ${kart.name} @step ${steps}`);
        assert.ok(Number.isFinite(kart.speed), `NaN speed on ${kart.name} @step ${steps}`);
      }
    }

    // --- final assertions ---
    assert.ok(goFired, 'race:go never fired');
    assert.equal(race.state, 'finished', `race did not finish within sim limit (state=${race.state}, steps=${steps})`);
    assert.ok(finishFired, 'race:finish never fired');
    assert.equal(race.finishOrder.length, karts.length, 'not all karts have finish entries');

    const places = race.finishOrder.map((e) => e.place).sort((a, b) => a - b);
    assert.deepEqual(places, [1, 2, 3, 4, 5, 6, 7, 8], 'finish places are not unique 1..8');

    for (const e of race.finishOrder) {
      assert.ok(Number.isFinite(e.time) && e.time > 0, `bad finish time for ${e.kart.name}`);
      assert.ok(e.bestLap > 0 && e.bestLap <= e.time, `bad bestLap for ${e.kart.name}`);
      assert.equal(e.laps, 3);
    }

    for (const k of karts) {
      assert.equal(race.lapOf(k), 3, `${k.name} lapOf != 3 at finish`);
    }

    // standings consistency: finished karts first by finish time ASC, then
    // unfinished by progress DESC. Raw progress is not a valid cross-group
    // key — a finished kart's frac freezes wherever it was at the line, so
    // an earlier finisher can show lower progress than a later one.
    const rankKey = race.standings.map((k) => {
      const e = race.finishOrder.find((x) => x.kart === k);
      return e ? { fin: 0, key: e.time } : { fin: 1, key: -race.progress(k) };
    });
    for (let i = 1; i < rankKey.length; i++) {
      const a = rankKey[i - 1], b = rankKey[i];
      if (a.fin !== b.fin) {
        assert.ok(a.fin < b.fin, 'unfinished kart ranked above a finished one');
      } else {
        assert.ok(a.key <= b.key + 1e-6, 'standings not sorted within group');
      }
    }

    assert.ok(itemsUsed > 0, 'no items were used during the whole race');
    // note: waterRespawns may legitimately be 0 on non-lagoon tracks / clean AI driving

    console.log(`  [${def.id}] finished in ${steps / 60 | 0}s sim; times: ` +
      race.finishOrder.map((e) => `${e.place}:${e.kart.name} ${e.time.toFixed(1)}s(best ${e.bestLap.toFixed(1)})`).join(' ') +
      `; itemsUsed=${itemsUsed} waterRespawns=${waterRespawns}`);

    // --- teardown like main.js ---
    for (const off of subs) off();
    items.dispose();
    environment.dispose();
    track.dispose();
  });
}