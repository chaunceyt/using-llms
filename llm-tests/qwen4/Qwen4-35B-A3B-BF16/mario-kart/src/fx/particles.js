// Turbo Kart — particle FX (Agent A5).
//
// Pooled billboard quads per CONTRACT.md §6.1 (updated signature):
//   createParticles(scene) -> { update(dt, camera), dust, sparks, boost,
//     splash, hit, confetti, setQuality(0|1|2), dispose }
//
// Design:
//   * One shared PlaneGeometry(1,1). Three texture "kinds" baked as tiny
//     DataTextures (soft radial puff / hot glow / flat square) — no canvas,
//     no DOM, importable in Node.
//   * Three bounded pools (soft/normal-blend, glow/additive, flat/normal):
//     220 + 260 + 180 = 660 meshes worst case; quality scaling caps active
//     counts well under that. Per-particle materials are cloned once at pool
//     construction and recycled forever — zero per-frame allocations.
//   * Billboarding: every active particle copies the camera quaternion each
//     frame; confetti adds a per-particle roll (flutter) via quaternion
//     multiply.
//   * Opacity fades via per-particle material.opacity (transparent=true,
//     depthWrite=false). Size curves are per-family (grow / hold-shrink).

import * as THREE from 'three';

const MAX_SOFT = 220;
const MAX_GLOW = 260;
const MAX_FLAT = 180;

const DUST_COLORS = [0xb5906b, 0x9a7a58, 0xc9a67e, 0x8a6d4f];
const SPLASH_COLORS = [0xffffff, 0xd8f3ff, 0x7fd8f7, 0xa8e6ff];
const CONFETTI_COLORS = [0xff5d5d, 0xffd166, 0x6ee7b7, 0x4cc9f0, 0xc77dff, 0xff9ecd, 0x9bf6ff];
const FLAME_ORANGE = [0xff9f1c, 0xffbf5e, 0xff6d00];
const FLAME_BLUE = [0x4cc9f0, 0x90e0ef];

function makeTexture(kind) {
  // 16x16 RGBA textures built as plain Uint8 arrays (DataTexture — no DOM).
  const size = 16;
  const data = new Uint8Array(size * size * 4);
  const c = (size - 1) / 2;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      let a;
      if (kind === 'flat') {
        a = 255;
      } else if (kind === 'soft') {
        const dx = (x - c) / c;
        const dy = (y - c) / c;
        const d = Math.sqrt(dx * dx + dy * dy);
        // Soft cloud: smooth falloff, slightly squashed core.
        a = Math.max(0, 1 - d);
        a = a * a * (3 - 2 * a) * 235;
      } else {
        // 'glow': hot core + wide halo.
        const dx = (x - c) / c;
        const dy = (y - c) / c;
        const d = Math.sqrt(dx * dx + dy * dy);
        const core = Math.max(0, 1 - d * 2.2);
        const halo = Math.max(0, 1 - d);
        a = Math.min(255, core * 255 + halo * halo * 150);
      }
      data[i] = 255;
      data[i + 1] = 255;
      data[i + 2] = 255;
      data[i + 3] = a;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, undefined, undefined, undefined,
    undefined, undefined, THREE.LinearFilter, THREE.LinearFilter);
  return tex;
}

function makePool(scene, geometry, kind, max, blending) {
  const texture = makeTexture(kind);
  const meshes = [];
  const free = [];
  const byId = new Map();
  for (let i = 0; i < max; i++) {
    const material = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      map: texture,
      transparent: true,
      opacity: 1,
      depthWrite: false,
      blending,
    });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.visible = false;
    mesh.renderOrder = 20;
    mesh.frustumCulled = false;
    const rec = {
      mesh,
      material,
      active: false,
      // state
      vx: 0, vy: 0, vz: 0,
      age: 0, life: 1,
      size0: 1, size1: 1,
      alpha: 1,
      gravity: 0,
      drag: 0,
      roll: 0, rollVel: 0,
      flutterAmp: 0, flutterFreq: 0, flutterPhase: 0,
      baseY: 0,
    };
    mesh.userData.rec = rec;
    meshes.push(mesh);
    free.push(rec);
    byId.set(mesh.id, rec);
  }
  scene.add(makeGroupHolder(meshes));
  return { meshes, free, byId, texture };
}

// Keep pool meshes parented to a single Group for cheap add/remove bookkeeping.
function makeGroupHolder(meshes) {
  const g = new THREE.Group();
  g.name = 'tk-particles';
  for (let i = 0; i < meshes.length; i++) g.add(meshes[i]);
  return g;
}

export function createParticles(scene) {
  const geometry = new THREE.PlaneGeometry(1, 1);
  const soft = makePool(scene, geometry, 'soft', MAX_SOFT, THREE.NormalBlending);
  const glow = makePool(scene, geometry, 'glow', MAX_GLOW, THREE.AdditiveBlending);
  const flat = makePool(scene, geometry, 'flat', MAX_FLAT, THREE.NormalBlending);

  const softActive = [];
  const glowActive = [];
  const flatActive = [];

  // activeArr -> max active particles at full quality (halved at quality 1).
  const CAPS = new Map();
  CAPS.set(softActive, MAX_SOFT);
  CAPS.set(glowActive, MAX_GLOW);
  CAPS.set(flatActive, MAX_FLAT);

  let quality = 2; // 0 off | 1 half | 2 full
  let disposed = false;

  // Scratch — reused every emission/update, never per-frame garbage.
  const _dir = new THREE.Vector3();
  const _up = new THREE.Vector3(0, 1, 0);
  const _side = new THREE.Vector3();
  const _qRoll = new THREE.Quaternion();
  const _axisZ = new THREE.Vector3(0, 0, 1);

  function alloc(pool, activeArr) {
    if (quality === 0) return null;
    const cap = CAPS.get(activeArr);
    if (activeArr.length >= cap) {
      // Pool exhausted: recycle the oldest particle.
      const victim = activeArr[0];
      activeArr.shift();
      release(pool, victim);
    }
    const rec = pool.free.pop();
    if (!rec) return null;
    rec.active = true;
    rec.mesh.visible = true;
    rec.mesh.material.opacity = 1;
    rec.mesh.material.color.setHex(0xffffff);
    rec.mesh.scale.setScalar(0.001);
    rec.mesh.rotation.z = 0;
    activeArr.push(rec);
    return rec;
  }

  function release(pool, rec) {
    rec.active = false;
    rec.mesh.visible = false;
    pool.free.push(rec);
  }

  function sweep(arr, pool, dt) {
    // Returns a new length boundary; swaps dead records to the end and
    // truncates in place (no allocation).
    let write = 0;
    for (let i = 0; i < arr.length; i++) {
      const rec = arr[i];
      rec.age += dt;
      if (rec.age >= rec.life) {
        release(pool, rec);
        continue;
      }
      // integrate
      rec.vy -= rec.gravity * dt;
      if (rec.drag > 0) {
        const f = Math.max(0, 1 - rec.drag * dt);
        rec.vx *= f; rec.vy *= f; rec.vz *= f;
      }
      rec.mesh.position.x += rec.vx * dt;
      rec.mesh.position.y += rec.vy * dt;
      rec.mesh.position.z += rec.vz * dt;

      const t = rec.age / rec.life;
      // size curve
      let s;
      if (rec.size1 >= rec.size0) {
        // grow (dust, splash crown)
        s = rec.size0 + (rec.size1 - rec.size0) * (1 - (1 - t) * (1 - t));
      } else {
        // hold then shrink (sparks, flames, confetti)
        s = t < 0.6 ? rec.size0 : rec.size0 + (rec.size1 - rec.size0) * ((t - 0.6) / 0.4);
      }
      rec.mesh.scale.setScalar(s);

      // opacity: quick fade-in, eased fade-out
      const fadeIn = t < 0.08 ? t / 0.08 : 1;
      const fadeOut = t > 0.55 ? 1 - (t - 0.55) / 0.45 : 1;
      rec.mesh.material.opacity = rec.alpha * fadeIn * Math.max(0, fadeOut);

      // flutter (confetti): lateral wobble around base path + roll spin
      if (rec.flutterAmp > 0) {
        rec.flutterPhase += rec.flutterFreq * dt;
        rec.mesh.position.x += Math.sin(rec.flutterPhase) * rec.flutterAmp * dt;
        rec.mesh.position.z += Math.cos(rec.flutterPhase * 0.83) * rec.flutterAmp * 0.6 * dt;
      }
      if (rec.rollVel !== 0) {
        rec.roll += rec.rollVel * dt;
      }

      arr[write++] = rec;
    }
    arr.length = write;
  }

  function billboard(camera) {
    if (!camera || !camera.quaternion) return;
    const q = camera.quaternion;
    for (let i = 0; i < softActive.length; i++) softActive[i].mesh.quaternion.copy(q);
    for (let i = 0; i < glowActive.length; i++) glowActive[i].mesh.quaternion.copy(q);
    for (let i = 0; i < flatActive.length; i++) {
      const rec = flatActive[i];
      rec.mesh.quaternion.copy(q);
      if (rec.roll !== 0) {
        _qRoll.setFromAxisAngle(_axisZ, rec.roll);
        rec.mesh.quaternion.multiply(_qRoll);
      }
    }
  }

  // --- emission helpers -----------------------------------------------------

  function rand(a, b) { return a + Math.random() * (b - a); }

  function emit(pool, activeArr, px, py, pz, opts) {
    const rec = alloc(pool, activeArr);
    if (!rec) return;
    rec.mesh.position.set(px, py, pz);
    rec.vx = opts.vx; rec.vy = opts.vy; rec.vz = opts.vz;
    rec.age = 0; rec.life = opts.life;
    rec.size0 = opts.size0; rec.size1 = opts.size1;
    rec.alpha = opts.alpha ?? 1;
    rec.gravity = opts.gravity ?? 0;
    rec.drag = opts.drag ?? 0;
    rec.roll = opts.roll ?? 0;
    rec.rollVel = opts.rollVel ?? 0;
    rec.flutterAmp = opts.flutterAmp ?? 0;
    rec.flutterFreq = opts.flutterFreq ?? 0;
    rec.flutterPhase = Math.random() * Math.PI * 2;
    rec.mesh.material.color.setHex(opts.color);
  }

  // --- public API -----------------------------------------------------------

  function update(dt, camera) {
    if (disposed || quality === 0) return;
    sweep(softActive, soft, dt);
    sweep(glowActive, glow, dt);
    sweep(flatActive, flat, dt);
    billboard(camera);
  }

  // Soft brown puffs (offroad / landing). velocity: world velocity of source
  // (optional) — puffs bias backwards/downwards from it.
  function dust(position, velocity) {
    if (disposed || quality === 0 || !position) return;
    const n = quality === 2 ? 8 : 4;
    const vx = velocity ? velocity.x : 0;
    const vz = velocity ? velocity.z : 0;
    const sp = Math.min(14, Math.sqrt(vx * vx + vz * vz));
    for (let i = 0; i < n; i++) {
      const a = Math.random() * Math.PI * 2;
      const r = rand(0.4, 2.2) + sp * 0.05;
      emit(soft, softActive,
        position.x + Math.cos(a) * rand(0.1, 0.5),
        position.y + rand(0.05, 0.35),
        position.z + Math.sin(a) * rand(0.1, 0.5),
        {
          vx: -vx * 0.12 + Math.cos(a) * r,
          vy: rand(0.8, 2.4),
          vz: -vz * 0.12 + Math.sin(a) * r,
          life: rand(0.5, 0.95),
          size0: rand(0.25, 0.45),
          size1: rand(0.9, 1.5),
          alpha: rand(0.35, 0.6),
          gravity: 1.2,
          drag: 2.4,
          color: DUST_COLORS[(Math.random() * DUST_COLORS.length) | 0],
        });
    }
  }

  // Drift / trail sparks. color passed in (tier color or projectile tint).
  function sparks(position, color, count, spread) {
    if (disposed || quality === 0 || !position) return;
    const q = quality === 2 ? 1 : 0.5;
    const n = Math.max(1, Math.round((count || 6) * q));
    const spr = spread ?? 1;
    for (let i = 0; i < n; i++) {
      const a = Math.random() * Math.PI * 2;
      const elev = rand(-0.2, 1.1);
      const speed = rand(3, 9) * (0.6 + spr * 0.5);
      emit(glow, glowActive,
        position.x + rand(-0.12, 0.12),
        position.y + rand(0.05, 0.4),
        position.z + rand(-0.12, 0.12),
        {
          vx: Math.cos(a) * speed * spr * 0.5,
          vy: elev * speed * 0.6,
          vz: Math.sin(a) * speed * spr * 0.5,
          life: rand(0.25, 0.55),
          size0: rand(0.14, 0.3),
          size1: 0.02,
          alpha: rand(0.8, 1),
          gravity: 14,
          drag: 1.4,
          color: color ?? 0xffffff,
        });
    }
  }

  // Boost flame burst along `direction` (unit-ish Vector3). Emitted from the
  // kart's rear, travelling backwards with a hot orange/blue mix.
  function boost(position, direction) {
    if (disposed || quality === 0 || !position || !direction) return;
    _dir.copy(direction);
    if (_dir.lengthSq() < 1e-6) _dir.set(0, 0, 1);
    _dir.normalize();
    // perpendicular basis on the XZ plane
    _side.set(-_dir.z, 0, _dir.x);
    const n = quality === 2 ? 16 : 8;
    for (let i = 0; i < n; i++) {
      const back = rand(0.9, 1.9); // behind the kart
      const lat = rand(-0.35, 0.35);
      const blue = Math.random() < 0.3;
      const palette = blue ? FLAME_BLUE : FLAME_ORANGE;
      const speed = rand(6, 13);
      emit(glow, glowActive,
        position.x - _dir.x * back + _side.x * lat,
        position.y + rand(0.1, 0.45),
        position.z - _dir.z * back + _side.z * lat,
        {
          vx: -_dir.x * speed + _side.x * lat * 4 + rand(-1, 1),
          vy: rand(0.5, 2.6),
          vz: -_dir.z * speed + _side.z * lat * 4 + rand(-1, 1),
          life: rand(0.22, 0.45),
          size0: rand(0.3, 0.6),
          size1: 0.05,
          alpha: rand(0.75, 1),
          gravity: -1.5, // flames rise slightly
          drag: 3.2,
          color: palette[(Math.random() * palette.length) | 0],
        });
    }
  }

  // Water splash: white/blue droplets thrown upwards.
  function splash(position) {
    if (disposed || quality === 0 || !position) return;
    const n = quality === 2 ? 26 : 13;
    for (let i = 0; i < n; i++) {
      const a = Math.random() * Math.PI * 2;
      const r = rand(0.5, 3.4);
      emit(glow, glowActive,
        position.x + Math.cos(a) * rand(0, 0.5),
        position.y + rand(0, 0.2),
        position.z + Math.sin(a) * rand(0, 0.5),
        {
          vx: Math.cos(a) * r,
          vy: rand(4.5, 9.5),
          vz: Math.sin(a) * r,
          life: rand(0.5, 0.9),
          size0: rand(0.12, 0.28),
          size1: 0.04,
          alpha: rand(0.85, 1),
          gravity: 18,
          drag: 0.4,
          color: SPLASH_COLORS[(Math.random() * SPLASH_COLORS.length) | 0],
        });
    }
    // soft crown ring at the surface
    const softN = quality === 2 ? 8 : 4;
    for (let i = 0; i < softN; i++) {
      const a = (i / softN) * Math.PI * 2 + rand(-0.2, 0.2);
      emit(soft, softActive,
        position.x + Math.cos(a) * 0.6,
        position.y + 0.1,
        position.z + Math.sin(a) * 0.6,
        {
          vx: Math.cos(a) * 2.2,
          vy: rand(1.5, 3),
          vz: Math.sin(a) * 2.2,
          life: rand(0.4, 0.7),
          size0: 0.3,
          size1: 0.9,
          alpha: 0.7,
          gravity: 6,
          drag: 1.6,
          color: 0xe8f7ff,
        });
    }
  }

  // Impact starburst (spinouts, shell hits).
  function hit(position, color) {
    if (disposed || quality === 0 || !position) return;
    const n = quality === 2 ? 22 : 11;
    const c = color ?? 0xffd166;
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2 + rand(-0.15, 0.15);
      const speed = rand(6, 12);
      emit(glow, glowActive,
        position.x,
        position.y + rand(0.3, 0.8),
        position.z,
        {
          vx: Math.cos(a) * speed,
          vy: rand(1.5, 6),
          vz: Math.sin(a) * speed,
          life: rand(0.3, 0.6),
          size0: rand(0.2, 0.42),
          size1: 0.03,
          alpha: 1,
          gravity: 10,
          drag: 2.2,
          color: Math.random() < 0.25 ? 0xffffff : c,
        });
    }
  }

  // Finish celebration: colorful fluttering quads raining down.
  function confetti(position, count) {
    if (disposed || quality === 0 || !position) return;
    const n = Math.round((count ?? 40) * (quality === 2 ? 1 : 0.5));
    for (let i = 0; i < n; i++) {
      const a = Math.random() * Math.PI * 2;
      const r = rand(0, 2.4);
      emit(flat, flatActive,
        position.x + Math.cos(a) * r,
        position.y + rand(2.2, 4.5),
        position.z + Math.sin(a) * r,
        {
          vx: Math.cos(a) * rand(0.5, 2.5),
          vy: rand(1.5, 4.5),
          vz: Math.sin(a) * rand(0.5, 2.5),
          life: rand(1.6, 2.8),
          size0: rand(0.14, 0.26),
          size1: rand(0.1, 0.2),
          alpha: 1,
          gravity: 3.2,
          drag: 1.6,
          roll: Math.random() * Math.PI * 2,
          rollVel: rand(-9, 9),
          flutterAmp: rand(2, 5),
          flutterFreq: rand(5, 11),
          color: CONFETTI_COLORS[(Math.random() * CONFETTI_COLORS.length) | 0],
        });
    }
  }

  function setQuality(q) {
    quality = q === 0 ? 0 : q === 1 ? 1 : 2;
    const scale = quality === 1 ? 0.5 : 1;
    CAPS.set(softActive, Math.ceil(MAX_SOFT * scale));
    CAPS.set(glowActive, Math.ceil(MAX_GLOW * scale));
    CAPS.set(flatActive, Math.ceil(MAX_FLAT * scale));
    if (quality === 0) {
      // drop everything immediately
      for (const rec of softActive) release(soft, rec);
      for (const rec of glowActive) release(glow, rec);
      for (const rec of flatActive) release(flat, rec);
      softActive.length = 0;
      glowActive.length = 0;
      flatActive.length = 0;
    }
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    for (const pool of [soft, glow, flat]) {
      for (const mesh of pool.meshes) {
        mesh.removeFromParent();
        mesh.material.dispose();
      }
      pool.texture.dispose();
    }
    geometry.dispose();
  }

  return {
    update,
    dust,
    sparks,
    boost,
    splash,
    hit,
    confetti,
    setQuality,
    dispose,
  };
}