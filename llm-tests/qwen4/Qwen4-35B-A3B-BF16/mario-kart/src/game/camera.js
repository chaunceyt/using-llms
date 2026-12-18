// Turbo Kart — chase camera with countdown/finish cinematics (CONTRACT §4.3).
//
// Modes:
//   'countdown' — slow cinematic orbit (~1 rev / 8 s, radius ~9 m) around the
//                 kart. NOTE: main.js never switches the camera back to 'race'
//                 after the countdown (it only calls setMode for 'countdown'
//                 and 'finish'), so this mode AUTO-TRANSITIONS to chase-cam
//                 behavior once the kart is actually moving (speed > 2 m/s) or
//                 after ~3.4 s — the orbit is for the grid, the chase is for
//                 the race. See final report.
//   'race'      — damped chase cam: ~6.5 m behind, ~2.8 m up, look-ahead along
//                 the heading scaled by speed, FOV 68 → ~78+ with boost,
//                 slight roll into corners, clamped above ground.
//   'finish'    — slow orbit around the player kart (~7 m) with gentle bob.
//
// shake(mag, dur) is additive; main.js (and kart events via main) trigger it.

import * as THREE from 'three';

const _fwd = new THREE.Vector3();
const _desired = new THREE.Vector3();
const _look = new THREE.Vector3();
const _shakeOffset = new THREE.Vector3();
const _qRoll = new THREE.Quaternion();
const Z_AXIS = new THREE.Vector3(0, 0, 1);

const BASE_FOV = 68;
const RACE_BACK = 6.5;
const RACE_UP = 2.8;
const MIN_Y = 0.6;

export function createChaseCamera(camera) {
  let mode = 'race';
  let kartRef = null;
  let modeTimer = 0;
  let orbitAngle = 0;
  let initialized = false;

  let shakeMag = 0;
  let shakeTimer = 0;
  let shakeDur = 1;

  let prevYaw = 0;
  let yawRate = 0;
  let rollCurrent = 0;
  let fovCurrent = camera.fov ?? BASE_FOV;

  const smoothPos = camera.position.clone();
  const smoothLook = new THREE.Vector3(0, 1, 0);

  function raceDesired(kart, opts, outPos, outLook) {
    const yaw = kart.yaw || 0;
    const fx = Math.sin(yaw);
    const fz = Math.cos(yaw);
    _fwd.set(fx, 0, fz);

    const speed01 = opts.speed01 ?? 0;
    const boosting = !!opts.boosting;
    const back = RACE_BACK + speed01 * 0.9 + (boosting ? 0.8 : 0);
    const up = RACE_UP + (opts.airborne ? 0.6 : 0) + speed01 * 0.25;

    outPos.set(
      kart.position.x - fx * back,
      kart.position.y + up,
      kart.position.z - fz * back,
    );
    const ahead = 3.5 + speed01 * 5.0;
    outLook.set(
      kart.position.x + fx * ahead,
      kart.position.y + 1.15,
      kart.position.z + fz * ahead,
    );
  }

  function applyShake(dt) {
    if (shakeTimer > 0) {
      shakeTimer -= dt;
      const k = shakeMag * Math.max(0, shakeTimer / shakeDur);
      if (k > 0.0005) {
        _shakeOffset.set(
          (Math.random() - 0.5) * 2 * k,
          (Math.random() - 0.5) * 2 * k,
          (Math.random() - 0.5) * 2 * k,
        );
        camera.position.add(_shakeOffset);
      }
    }
  }

  const api = {
    setMode(nextMode, kart) {
      mode = nextMode;
      if (kart) kartRef = kart;
      modeTimer = 0;
      orbitAngle = 0;
      initialized = false;
      if (kart) prevYaw = kart.yaw || 0;
    },

    update(dt, kart, opts = {}) {
      if (kart) kartRef = kart;
      if (!kartRef || dt <= 0) return;
      const k = kartRef;
      modeTimer += dt;

      // 'countdown' auto-hands-off to chase behavior once moving (see note).
      const effectiveMode = (mode === 'countdown' &&
        (Math.abs(k.speed) > 2 || modeTimer > 3.4)) ? 'race' : mode;

      if (effectiveMode === 'race') {
        raceDesired(k, opts, _desired, _look);
        const posA = initialized ? 1 - Math.exp(-8 * dt) : 1;
        const lookA = initialized ? 1 - Math.exp(-11 * dt) : 1;
        smoothPos.lerp(_desired, posA);
        smoothLook.lerp(_look, lookA);
        camera.position.copy(smoothPos);
        camera.lookAt(smoothLook);

        // corner roll from yaw rate
        const dy = (k.yaw || 0) - prevYaw;
        const instRate = dy / dt;
        yawRate += (instRate - yawRate) * Math.min(1, 6 * dt);
        const rollTarget = THREE.MathUtils.clamp(yawRate * 0.055, -0.10, 0.10);
        rollCurrent += (rollTarget - rollCurrent) * Math.min(1, 5 * dt);
        _qRoll.setFromAxisAngle(Z_AXIS, rollCurrent);
        camera.quaternion.multiply(_qRoll);

        // FOV kick
        const speed01 = opts.speed01 ?? 0;
        const fovTarget = BASE_FOV + (opts.boosting ? 10 : 0) + speed01 * 3.5;
        fovCurrent += (fovTarget - fovCurrent) * (1 - Math.exp(-5 * dt));
        if (Math.abs(camera.fov - fovCurrent) > 0.01) {
          camera.fov = fovCurrent;
          camera.updateProjectionMatrix();
        }
      } else if (effectiveMode === 'countdown') {
        orbitAngle += dt * (Math.PI * 2 / 8); // 1 rev per 8 s
        const r = 9;
        _desired.set(
          k.position.x + Math.sin(orbitAngle) * r,
          k.position.y + 3.4 + Math.sin(orbitAngle * 0.5) * 0.5,
          k.position.z + Math.cos(orbitAngle) * r,
        );
        _look.set(k.position.x, k.position.y + 1.2, k.position.z);
        const a = initialized ? 1 - Math.exp(-6 * dt) : 1;
        smoothPos.lerp(_desired, a);
        smoothLook.lerp(_look, a);
        camera.position.copy(smoothPos);
        camera.lookAt(smoothLook);
        // settle FOV back to base during cinematic
        fovCurrent += (BASE_FOV - fovCurrent) * (1 - Math.exp(-4 * dt));
        if (Math.abs(camera.fov - fovCurrent) > 0.01) {
          camera.fov = fovCurrent;
          camera.updateProjectionMatrix();
        }
      } else if (mode === 'finish') {
        orbitAngle += dt * 0.55;
        const r = 7;
        const bob = Math.sin(modeTimer * 1.3) * 0.4;
        _desired.set(
          k.position.x + Math.sin(orbitAngle) * r,
          k.position.y + 2.6 + bob,
          k.position.z + Math.cos(orbitAngle) * r,
        );
        _look.set(k.position.x, k.position.y + 1.1, k.position.z);
        const a = initialized ? 1 - Math.exp(-4 * dt) : 1;
        smoothPos.lerp(_desired, a);
        smoothLook.lerp(_look, a);
        camera.position.copy(smoothPos);
        camera.lookAt(smoothLook);
      }

      // never clip below ground
      if (camera.position.y < MIN_Y) camera.position.y = MIN_Y;

      applyShake(dt);
      initialized = true;
      prevYaw = k.yaw || 0;
    },

    shake(magnitude, duration) {
      if (shakeTimer <= 0 || magnitude >= shakeMag) {
        shakeMag = magnitude;
        shakeDur = Math.max(0.05, duration);
        shakeTimer = shakeDur;
      }
    },

    snapTo(kart) {
      if (!kart) return;
      kartRef = kart;
      prevYaw = kart.yaw || 0;
      const opts = { speed01: 0, boosting: false, airborne: false };
      raceDesired(kart, opts, _desired, _look);
      smoothPos.copy(_desired);
      smoothLook.copy(_look);
      camera.position.copy(smoothPos);
      camera.lookAt(smoothLook);
      if (camera.position.y < MIN_Y) camera.position.y = MIN_Y;
      initialized = true;
      modeTimer = 0;
      orbitAngle = 0;
    },

    dispose() {
      // no external resources held
    },
  };

  return api;
}