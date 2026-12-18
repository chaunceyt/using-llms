// items.js — item boxes, the six items and projectiles (CONTRACT §5.4).
//
// createItemSystem({track, karts, getPlace}) -> { group, update(dt),
// useItem(kart), reset(), dispose() }. main.js adds `group` to the scene and
// calls update(dt) once per frame (before track/environment updates).
//
// Boxes live at track.itemBoxSpots: spinning, bobbing, translucent octahedra
// whose hue cycles via material.color.setHSL (per-box phase offset). Entering
// one (radius 1.7 m, kart must be empty-handed and not mid-roulette) starts a
// 0.7 s roulette (item:roulette spin ticks every 0.07 s) and then grants a
// place-weighted item; the box shrinks away and grows back after 4 s.
//
// Items (exact §5.4 numbers):
//   mushroom    addBoost(1.5, 1.6)
//   shell-green straight 55 m/s, life 3 s, dies at 45 m, hit radius 1.3
//   shell-red   homing (nearest kart within 90 m & ±40° cone), 48 m/s,
//               turn 2.6 rad/s, life 6 s, ignores owner 1 s
//   banana      dropped 2.5 m behind, stationary, life 45 s, hit radius 1.1
//   star        setInvincible(7) + addBoost(1.35, 7); contact (1.6 m) spins
//               out other karts (0.6 s per-carrier cooldown)
//   lightning   every OTHER kart: spinOut(1.2) + setShrunk(true) for 5 s
//               (timers owned here), item:lightning-flash {}
//
// Projectile hits: victim.spinOut(1.5) unless victim.isInvincible() (a star
// still absorbs the projectile — item:hit fires for the feedback); shrunk
// victims have hit radius 0.8. Owners are hit after the ignore window.
// Shells ride the terrain via track.surfaceAt().groundY.
//
// Events (payloads per CONTRACT §8): item:pickup {kart, item:null},
// item:roulette {kart, spin} (+ start:true on the first), item:granted
// {kart, item}, item:used {kart, item}, item:hit {victim, by, item},
// item:trail {position, color} (shells only, every 0.05 s — a stationary
// banana would just drip sparks in place), item:lightning-flash {}.
//
// Karts are touched ONLY through the §4.2 API (item/setItem/spinOut/
// addBoost/setInvincible/isInvincible/setShrunk/isShrunk/position/yaw).

import * as THREE from 'three';
import { events } from '../core/events.js';

// Place-weighted table, rows = place 1..8, cols =
// [banana, shell-green, mushroom, shell-red, star, lightning].
// Banana/green dominate early; star+lightning reach ~25% combined in 8th.
const WEIGHTS = [
  [0.34, 0.30, 0.22, 0.08, 0.04, 0.02], // 1st
  [0.29, 0.28, 0.23, 0.12, 0.05, 0.03], // 2nd
  [0.25, 0.25, 0.23, 0.15, 0.07, 0.05], // 3rd
  [0.22, 0.21, 0.24, 0.18, 0.09, 0.06], // 4th
  [0.19, 0.18, 0.23, 0.21, 0.10, 0.09], // 5th
  [0.16, 0.15, 0.22, 0.24, 0.13, 0.10], // 6th
  [0.13, 0.12, 0.24, 0.27, 0.14, 0.10], // 7th
  [0.10, 0.09, 0.23, 0.33, 0.16, 0.09], // 8th (star+lightning = 0.25)
];

const PICKUP_RADIUS = 1.7;
const ROULETTE_TIME = 0.7;
const ROULETTE_TICK = 0.07;
const BOX_RESPAWN = 4.0;   // s hidden before growing back
const BOX_GROW = 0.4;      // s grow-back animation
const STAR_HIT_RADIUS = 1.6;
const STAR_HIT_COOLDOWN = 0.6;
const LIGHTNING_SHRINK = 5.0;

const TRAIL_COLOR = {
  'shell-green': 0x3ddc6a,
  'shell-red': 0xef233c,
};

function wrapAngle(a) {
  return Math.atan2(Math.sin(a), Math.cos(a));
}

export function createItemSystem({ track, karts, getPlace }) {
  const group = new THREE.Group();
  group.name = 'items';
  const disposables = []; // { geometry?, material? }

  let elapsed = 0;

  // ------------------------------------------------------------------
  // Item boxes — one shared octahedron geometry, per-box hue-cycled
  // Lambert material (translucent + emissive).
  // ------------------------------------------------------------------
  const boxGeo = new THREE.OctahedronGeometry(0.55, 0);
  disposables.push({ geometry: boxGeo });
  const boxes = (track.itemBoxSpots || []).map((spot, i) => {
    const mat = new THREE.MeshLambertMaterial({
      color: 0xffffff,
      emissive: 0x222222,
      transparent: true,
      opacity: 0.82,
    });
    const mesh = new THREE.Mesh(boxGeo, mat);
    mesh.name = `item-box:${i}`;
    mesh.position.copy(spot.position);
    group.add(mesh);
    disposables.push({ material: mat });
    return {
      spot,
      mesh,
      mat,
      phase: i * 0.6180339887, // golden-ratio hue/anim offset
      state: 'ready',          // 'ready' | 'taken' | 'growing'
      timer: 0,
    };
  });

  // ------------------------------------------------------------------
  // Projectile visuals — shared geometries/materials; each live projectile
  // gets a small Group (body + stripe) so it can spin independently.
  // ------------------------------------------------------------------
  const shellGeo = new THREE.SphereGeometry(0.42, 12, 10);
  shellGeo.scale(1, 0.72, 1); // flattened sphere
  const stripeGeo = new THREE.TorusGeometry(0.4, 0.055, 8, 20);
  stripeGeo.rotateX(Math.PI / 2); // equatorial band
  const bananaGeo = new THREE.TorusGeometry(0.32, 0.13, 7, 12, Math.PI * 1.15);
  bananaGeo.rotateX(Math.PI / 2); // crescent lying on the ground
  disposables.push(
    { geometry: shellGeo },
    { geometry: stripeGeo },
    { geometry: bananaGeo },
  );

  const projectileMats = {
    'shell-green': [
      new THREE.MeshLambertMaterial({ color: 0x2fae4e, emissive: 0x0e5c26 }),
      new THREE.MeshLambertMaterial({ color: 0xbdf7c8, emissive: 0x3ddc6a, emissiveIntensity: 0.7 }),
    ],
    'shell-red': [
      new THREE.MeshLambertMaterial({ color: 0xd92b3a, emissive: 0x5c0e14 }),
      new THREE.MeshLambertMaterial({ color: 0xffffff, emissive: 0x888888 }),
    ],
    banana: [
      new THREE.MeshLambertMaterial({ color: 0xffd23f, emissive: 0x6b5900 }),
      null,
    ],
  };
  for (const mats of Object.values(projectileMats)) {
    for (const m of mats) if (m) disposables.push({ material: m });
  }

  function buildProjectileMesh(kind) {
    const g = new THREE.Group();
    if (kind === 'banana') {
      const mesh = new THREE.Mesh(bananaGeo, projectileMats.banana[0]);
      mesh.castShadow = true;
      g.add(mesh);
    } else {
      const [bodyMat, stripeMat] = projectileMats[kind];
      const body = new THREE.Mesh(shellGeo, bodyMat);
      body.castShadow = true;
      const stripe = new THREE.Mesh(stripeGeo, stripeMat);
      g.add(body, stripe);
    }
    return g;
  }

  // ------------------------------------------------------------------
  // State
  // ------------------------------------------------------------------
  const projectiles = []; // { kind, owner, group, pos:Vector3, yaw, speed,
                          //   life, age, traveled, hitRadius, ignore,
                          //   trailTimer, turnRate? }
  const roulettes = new Map();   // kart -> { t, spin, nextTick }
  const stars = new Map();       // kart -> seconds of active star left
  const starCooldowns = new Map(); // kart -> s until it may spin someone out
  const shrunkTimers = new Map();  // kart -> seconds until setShrunk(false)

  const _v = new THREE.Vector3();

  function surfaceY(pos) {
    return track.surfaceAt(pos).groundY;
  }

  function removeProjectile(p) {
    group.remove(p.group);
    const i = projectiles.indexOf(p);
    if (i >= 0) projectiles.splice(i, 1);
  }

  function clearProjectiles() {
    for (const p of [...projectiles]) removeProjectile(p);
  }

  // ------------------------------------------------------------------
  // Item grants (place-weighted)
  // ------------------------------------------------------------------
  function pickItem(kart) {
    let place = 4;
    if (typeof getPlace === 'function') {
      const p = getPlace(kart);
      if (Number.isFinite(p)) place = p;
    }
    const row = WEIGHTS[Math.max(0, Math.min(WEIGHTS.length - 1, Math.round(place) - 1))];
    let r = Math.random();
    for (let i = 0; i < row.length; i++) {
      r -= row[i];
      if (r <= 0) {
        return ['banana', 'shell-green', 'mushroom', 'shell-red', 'star', 'lightning'][i];
      }
    }
    return 'banana'; // float rounding fallback
  }

  // ------------------------------------------------------------------
  // Projectile spawning + per-frame simulation
  // ------------------------------------------------------------------
  function spawnProjectile(kind, owner) {
    const fwdX = Math.sin(owner.yaw);
    const fwdZ = Math.cos(owner.yaw);
    const mesh = buildProjectileMesh(kind);
    group.add(mesh);
    const pos = new THREE.Vector3().copy(owner.position);

    const p = {
      kind,
      owner,
      group: mesh,
      pos,
      yaw: owner.yaw,
      age: 0,
      traveled: 0,
      trailTimer: 0,
    };

    if (kind === 'banana') {
      pos.x -= fwdX * 2.5;
      pos.z -= fwdZ * 2.5;
      p.life = 45;
      p.hitRadius = 1.1;
      p.ignore = 1.5; // owner just dropped it — brief grace
      pos.y = surfaceY(pos) + 0.14;
    } else if (kind === 'shell-green') {
      pos.x += fwdX * 1.6;
      pos.z += fwdZ * 1.6;
      p.speed = 55;
      p.life = 3;
      p.hitRadius = 1.3;
      p.ignore = 0.4;
      pos.y = surfaceY(pos) + 0.42;
    } else {
      // shell-red
      pos.x += fwdX * 1.6;
      pos.z += fwdZ * 1.6;
      p.speed = 48;
      p.life = 6;
      p.hitRadius = 1.3;
      p.ignore = 1.0;
      p.turnRate = 2.6;
      pos.y = surfaceY(pos) + 0.42;
    }
    mesh.position.copy(pos);
    projectiles.push(p);
  }

  function updateProjectile(p, dt) {
    p.age += dt;
    if (p.age >= p.life) {
      removeProjectile(p);
      return;
    }

    if (p.kind !== 'banana') {
      if (p.kind === 'shell-red') {
        // Re-acquire: nearest kart within 90 m inside a ±40° nose cone
        // (owner exempt for the first second).
        let best = null;
        let bestD = 90;
        const hx = Math.sin(p.yaw);
        const hz = Math.cos(p.yaw);
        for (const kart of karts) {
          if (kart === p.owner && p.age < p.ignore) continue;
          const dx = kart.position.x - p.pos.x;
          const dz = kart.position.z - p.pos.z;
          const d = Math.hypot(dx, dz);
          if (d < 0.001 || d > bestD) continue;
          const dot = (hx * dx + hz * dz) / d;
          if (dot < Math.cos(0.6981)) continue; // > 40° off the nose
          best = kart;
          bestD = d;
        }
        if (best) {
          const dx = best.position.x - p.pos.x;
          const dz = best.position.z - p.pos.z;
          const desired = Math.atan2(dx, dz);
          const diff = wrapAngle(desired - p.yaw);
          const maxTurn = p.turnRate * dt;
          p.yaw += Math.max(-maxTurn, Math.min(maxTurn, diff));
        }
      }
      const step = p.speed * dt;
      p.pos.x += Math.sin(p.yaw) * step;
      p.pos.z += Math.cos(p.yaw) * step;
      p.traveled += step;
      p.pos.y = surfaceY(p.pos) + 0.42; // ride the terrain
      if (p.kind === 'shell-green' && p.traveled >= 45) {
        removeProjectile(p);
        return;
      }
      // Spark trail every 0.05 s.
      p.trailTimer -= dt;
      if (p.trailTimer <= 0) {
        p.trailTimer += 0.05;
        events.emit('item:trail', {
          position: _v.copy(p.pos).clone(),
          color: TRAIL_COLOR[p.kind],
        });
      }
      // Spin visuals.
      p.group.rotation.y += 9 * dt;
      p.group.rotation.x += 3 * dt;
    } else {
      p.group.rotation.y += 1.5 * dt; // lazy banana spin
    }
    p.group.position.copy(p.pos);

    // --- collisions -------------------------------------------------
    for (const kart of karts) {
      if (kart === p.owner && p.age < p.ignore) continue;
      const dx = kart.position.x - p.pos.x;
      const dy = kart.position.y - p.pos.y;
      const dz = kart.position.z - p.pos.z;
      if (dx * dx + dy * dy + dz * dz > 9) continue; // > 3 m, cheap reject
      const radius = kart.isShrunk ? 0.8 : p.hitRadius;
      if (Math.hypot(dx, dy, dz) > radius) continue;
      if (!kart.isInvincible()) kart.spinOut(1.5);
      events.emit('item:hit', { victim: kart, by: p.owner, item: p.kind });
      removeProjectile(p); // removed on hit (star absorbs silently-spun)
      return;
    }
  }

  // ------------------------------------------------------------------
  // Star contact spin-outs
  // ------------------------------------------------------------------
  function updateStars(dt) {
    for (const [kart, t] of [...stars]) {
      const left = t - dt;
      if (left <= 0) {
        stars.delete(kart);
        starCooldowns.delete(kart);
        continue;
      }
      stars.set(kart, left);
      const cd = (starCooldowns.get(kart) ?? 0) - dt;
      starCooldowns.set(kart, cd);
      if (cd > 0) continue;
      for (const other of karts) {
        if (other === kart || other.isInvincible()) continue;
        const d = kart.position.distanceTo(other.position);
        if (d < STAR_HIT_RADIUS) {
          other.spinOut(1.6);
          events.emit('item:hit', { victim: other, by: kart, item: 'star' });
          starCooldowns.set(kart, STAR_HIT_COOLDOWN);
          break;
        }
      }
    }
  }

  function updateShrinks(dt) {
    for (const [kart, t] of [...shrunkTimers]) {
      const left = t - dt;
      if (left <= 0) {
        shrunkTimers.delete(kart);
        kart.setShrunk(false);
      } else {
        shrunkTimers.set(kart, left);
      }
    }
  }

  // ------------------------------------------------------------------
  // Boxes: spin/bob/hue, pickup, respawn cycle
  // ------------------------------------------------------------------
  function updateBoxes(dt) {
    for (const box of boxes) {
      if (box.state === 'ready') {
        box.mesh.rotation.y += 1.7 * dt;
        box.mesh.position.y = box.spot.position.y + Math.sin(elapsed * 2.2 + box.phase * 6) * 0.12;
        const hue = (elapsed * 0.22 + box.phase) % 1;
        box.mat.color.setHSL(hue, 0.72, 0.58);
        box.mat.emissive.setHSL(hue, 0.85, 0.3);
        // Pickup: empty-handed karts not already in a roulette.
        for (const kart of karts) {
          if (kart.item || roulettes.has(kart)) continue;
          if (kart.position.distanceTo(box.mesh.position) < PICKUP_RADIUS) {
            box.state = 'taken';
            box.timer = BOX_RESPAWN;
            box.mesh.scale.setScalar(0.001);
            events.emit('item:pickup', { kart, item: null });
            roulettes.set(kart, { t: ROULETTE_TIME, spin: 0, nextTick: 0 });
            events.emit('item:roulette', { kart, spin: 0, start: true });
            break;
          }
        }
      } else if (box.state === 'taken') {
        box.mesh.rotation.y += 0.6 * dt;
        box.timer -= dt;
        // Shrink out over the first 0.25 s of the hidden window.
        const takenElapsed = BOX_RESPAWN - box.timer;
        box.mesh.scale.setScalar(Math.max(0.001, 1 - takenElapsed / 0.25));
        if (box.timer <= 0) {
          box.state = 'growing';
          box.timer = BOX_GROW;
          box.mesh.scale.setScalar(0.001);
        }
      } else {
        // growing
        box.timer -= dt;
        const s = 1 - Math.max(0, box.timer) / BOX_GROW;
        box.mesh.scale.setScalar(Math.max(0.001, s));
        if (box.timer <= 0) {
          box.state = 'ready';
          box.mesh.scale.setScalar(1);
        }
      }
    }
  }

  function updateRoulettes(dt) {
    for (const [kart, r] of [...roulettes]) {
      r.t -= dt;
      r.nextTick -= dt;
      if (r.nextTick <= 0) {
        r.spin += 1;
        r.nextTick += ROULETTE_TICK;
        events.emit('item:roulette', { kart, spin: r.spin });
      }
      if (r.t <= 0) {
        roulettes.delete(kart);
        const item = pickItem(kart);
        kart.setItem(item);
        events.emit('item:granted', { kart, item });
      }
    }
  }

  // ------------------------------------------------------------------
  // Public API
  // ------------------------------------------------------------------
  function update(dt) {
    elapsed += dt;
    updateBoxes(dt);
    updateRoulettes(dt);
    for (const p of [...projectiles]) updateProjectile(p, dt);
    updateStars(dt);
    updateShrinks(dt);
  }

  function useItem(kart) {
    const item = kart.item;
    if (!item) return false;
    kart.setItem(null);
    events.emit('item:used', { kart, item });
    switch (item) {
      case 'mushroom':
        kart.addBoost(1.5, 1.6);
        break;
      case 'shell-green':
      case 'shell-red':
      case 'banana':
        spawnProjectile(item, kart);
        break;
      case 'star':
        kart.setInvincible(7);
        kart.addBoost(1.35, 7);
        stars.set(kart, 7);
        starCooldowns.set(kart, 0);
        break;
      case 'lightning': {
        events.emit('item:lightning-flash', {});
        for (const other of karts) {
          if (other === kart) continue;
          other.spinOut(1.2);
          other.setShrunk(true);
          shrunkTimers.set(other, LIGHTNING_SHRINK);
        }
        break;
      }
      default:
        break; // unknown item id: consumed silently
    }
    return true;
  }

  function reset() {
    clearProjectiles();
    roulettes.clear();
    stars.clear();
    starCooldowns.clear();
    for (const kart of [...shrunkTimers.keys()]) kart.setShrunk(false);
    shrunkTimers.clear();
    for (const box of boxes) {
      box.state = 'ready';
      box.timer = 0;
      box.mesh.scale.setScalar(1);
    }
  }

  let disposed = false;
  function dispose() {
    if (disposed) return;
    disposed = true;
    clearProjectiles();
    roulettes.clear();
    stars.clear();
    starCooldowns.clear();
    shrunkTimers.clear();
    for (const entry of disposables) {
      entry.geometry?.dispose?.();
      entry.material?.dispose?.();
    }
    disposables.length = 0;
    group.clear?.();
    while (group.children.length) group.remove(group.children[0]);
  }

  return { group, update, useItem, reset, dispose };
}