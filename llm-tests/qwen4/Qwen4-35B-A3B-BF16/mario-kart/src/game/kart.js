// Turbo Kart — the player/AI vehicle: arcade physics + stylized procedural mesh.
//
// Conventions (see CONTRACT.md §0):
//   - Y is up, 1 unit = 1 m. Heading yaw is about +Y; forward vector is
//     (sin(yaw), 0, cos(yaw)), so the kart mesh is authored facing +Z and the
//     physics group quaternion is a pure Y-rotation.
//   - "Right" of the heading is cross(forward, up) = (-cos(yaw), 0, sin(yaw)),
//     matching the track's lateral sign convention.
//   - Steering sign: input.steer +1 = RIGHT = yaw DECREASES.
//   - All visuals are primitives + plain colors (no canvas/textures) so karts
//     work headless in Node tests. Boost flames are additive sprites.
//
// Events emitted on the global bus (payloads include `kart` — main.js and the
// HUD rely on that): kart:hop, kart:drift-start, kart:drift-tier,
// kart:mini-turbo, kart:boost, kart:land, kart:water, kart:spinout,
// kart:offroad.

import * as THREE from 'three';
import { events } from '../core/events.js';

const Y_AXIS = new THREE.Vector3(0, 1, 0);
const Z_AXIS = new THREE.Vector3(0, 0, 1);

// ---------------------------------------------------------------------------
// Tuning (arcade feel — CONTRACT §4.2 targets)
// ---------------------------------------------------------------------------
const BASE_TOP_SPEED = 26;      // m/s before character/surface/boost factors
const REVERSE_TOP = -9;         // m/s
const BRAKE_DECEL = 28;         // m/s²
const COAST_DECEL_BASE = 2.6;   // m/s² + speed-proportional term
const COAST_DECEL_SPEED = 0.09;
const GRAVITY = -26;            // m/s²
const AIRBORNE_DROP = 0.35;     // m of ground drop that launches a kart
const HOP_TIME = 0.25;          // s
const DRIFT_MIN_SPEED = 8;      // m/s needed to hop into a drift
const DRIFT_ENGAGE_SPEED = 6;   // m/s (forgiving re-engage after hop)
const DRIFT_CHARGE_TIERS = [1.1, 2.3, 3.8]; // s of charge → tier 1/2/3
const MINI_TURBO_MUL = [0, 1.32, 1.55, 1.85];
const MINI_TURBO_DUR = [0, 0.7, 1.1, 1.5];
const WATER_EMIT_DELAY = 0.8;   // s submerged before kart:water
const SHRUNK_SCALE = 0.55;
const SHRUNK_TOP_MUL = 0.72;

const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
const _qYaw = new THREE.Quaternion();

// ---------------------------------------------------------------------------
// Shared geometry (created once — pure math, safe in Node)
// ---------------------------------------------------------------------------
const GEO = {
  body: new THREE.BoxGeometry(0.92, 0.3, 1.42),
  nose: new THREE.BoxGeometry(0.62, 0.2, 0.5),
  chassis: new THREE.BoxGeometry(1.02, 0.12, 1.52),
  sidePod: new THREE.BoxGeometry(0.16, 0.18, 0.72),
  spoiler: new THREE.BoxGeometry(0.86, 0.06, 0.16),
  spoilerStrut: new THREE.BoxGeometry(0.06, 0.22, 0.06),
  wheel: (() => { const g = new THREE.CylinderGeometry(0.27, 0.27, 0.24, 14); g.rotateZ(Math.PI / 2); return g; })(),
  hubcap: (() => { const g = new THREE.CylinderGeometry(0.12, 0.12, 0.26, 10); g.rotateZ(Math.PI / 2); return g; })(),
  torso: new THREE.BoxGeometry(0.36, 0.42, 0.28),
  head: new THREE.SphereGeometry(0.2, 14, 10),
  hatCrown: new THREE.SphereGeometry(0.225, 14, 8, 0, Math.PI * 2, 0, Math.PI / 2),
  hatBrim: new THREE.BoxGeometry(0.24, 0.045, 0.24),
  exhaust: (() => { const g = new THREE.CylinderGeometry(0.055, 0.07, 0.34, 8); g.rotateX(Math.PI / 2); return g; })(),
  seat: new THREE.BoxGeometry(0.34, 0.3, 0.1),
};

function lambert(color, opts = {}) {
  return new THREE.MeshLambertMaterial({ color, ...opts });
}

// ---------------------------------------------------------------------------
// Visual factory — stylized kart from primitives, in character colors.
// ---------------------------------------------------------------------------
function buildVisual(character) {
  const visual = new THREE.Group();
  visual.name = 'kart-visual';

  // Materials we tint/animate later (per-kart instances, never shared).
  const bodyMat = new THREE.MeshPhongMaterial({
    color: character.color, emissive: new THREE.Color(character.color).multiplyScalar(0.14),
    shininess: 55, specular: 0x333333,
  });
  const accentMat = new THREE.MeshPhongMaterial({
    color: character.accent, emissive: new THREE.Color(character.accent).multiplyScalar(0.12),
    shininess: 40,
  });
  const darkMat = lambert(0x22222e);
  const tireMat = lambert(0x1a1a22);
  const hubMat = lambert(0xcfcfe0);
  const skinMat = lambert(0xe8b48c);
  const exhaustMat = new THREE.MeshPhongMaterial({ color: 0x8a8a99, emissive: 0x000000, shininess: 80 });

  const shadowify = (m) => { m.castShadow = true; m.receiveShadow = true; return m; };

  // Chassis + bodywork
  const chassis = shadowify(new THREE.Mesh(GEO.chassis, darkMat));
  chassis.position.set(0, 0.17, 0);
  visual.add(chassis);

  const body = shadowify(new THREE.Mesh(GEO.body, bodyMat));
  body.position.set(0, 0.38, 0.02);
  visual.add(body);

  const nose = shadowify(new THREE.Mesh(GEO.nose, accentMat));
  nose.position.set(0, 0.32, 0.9);
  visual.add(nose);

  for (const sx of [-1, 1]) {
    const pod = shadowify(new THREE.Mesh(GEO.sidePod, accentMat));
    pod.position.set(sx * 0.53, 0.3, -0.05);
    visual.add(pod);
  }

  const spoiler = shadowify(new THREE.Mesh(GEO.spoiler, accentMat));
  spoiler.position.set(0, 0.66, -0.72);
  visual.add(spoiler);
  for (const sx of [-1, 1]) {
    const strut = new THREE.Mesh(GEO.spoilerStrut, darkMat);
    strut.position.set(sx * 0.32, 0.54, -0.72);
    visual.add(strut);
  }

  // Seat
  const seat = new THREE.Mesh(GEO.seat, darkMat);
  seat.position.set(0, 0.6, -0.32);
  visual.add(seat);

  // Wheels: front pair on steering pivots, all spin about local X.
  const wheels = [];
  const steerPivots = [];
  const wheelPositions = [
    { x: -0.56, z: 0.56, front: true },
    { x: 0.56, z: 0.56, front: true },
    { x: -0.58, z: -0.56, front: false },
    { x: 0.58, z: -0.56, front: false },
  ];
  for (const wp of wheelPositions) {
    const pivot = new THREE.Group();
    pivot.position.set(wp.x, 0.27, wp.z);
    const wheel = shadowify(new THREE.Mesh(GEO.wheel, tireMat));
    const hub = new THREE.Mesh(GEO.hubcap, hubMat);
    wheel.add(hub);
    pivot.add(wheel);
    visual.add(pivot);
    wheels.push(wheel);
    if (wp.front) steerPivots.push(pivot);
  }

  // Driver: torso in character color, head, cap in accent.
  const torso = shadowify(new THREE.Mesh(GEO.torso, bodyMat));
  torso.position.set(0, 0.72, -0.18);
  visual.add(torso);

  const head = shadowify(new THREE.Mesh(GEO.head, skinMat));
  head.position.set(0, 1.02, -0.16);
  visual.add(head);

  const hatCrown = shadowify(new THREE.Mesh(GEO.hatCrown, accentMat));
  hatCrown.position.set(0, 1.06, -0.16);
  visual.add(hatCrown);

  const hatBrim = new THREE.Mesh(GEO.hatBrim, accentMat);
  hatBrim.position.set(0, 1.05, 0.06);
  visual.add(hatBrim);

  // Exhausts (rear, facing -Z).
  const exhausts = [];
  for (const sx of [-1, 1]) {
    const ex = new THREE.Mesh(GEO.exhaust, exhaustMat);
    ex.position.set(sx * 0.26, 0.34, -0.8);
    visual.add(ex);
    exhausts.push(ex);
  }

  // Boost flames — additive sprites, hidden unless boosting.
  const flameMat = new THREE.SpriteMaterial({
    color: 0xffa630, blending: THREE.AdditiveBlending, transparent: true,
    opacity: 0.95, depthWrite: false, fog: false,
  });
  const flames = [];
  for (const sx of [-1, 1]) {
    const flame = new THREE.Sprite(flameMat.clone());
    flame.position.set(sx * 0.26, 0.34, -1.02);
    flame.scale.set(0.42, 0.42, 1);
    flame.visible = false;
    visual.add(flame);
    flames.push(flame);
  }

  return {
    visual, bodyMat, accentMat, exhaustMat, flameMat,
    wheels, steerPivots, flames, body, head,
  };
}

// ---------------------------------------------------------------------------
// Kart
// ---------------------------------------------------------------------------
export function createKart({ character, isPlayer = false, name }) {
  if (!character) throw new Error('createKart: character required');

  const group = new THREE.Group();
  group.name = `kart:${name || character.id}`;

  const parts = buildVisual(character);
  group.add(parts.visual);

  const stats = character.stats;
  const speedFactor = 0.84 + stats.speed * 0.034;          // 0.94 .. 1.15
  const handlingFactor = 0.82 + stats.handling * 0.036;    // 0.89 .. 1.18
  const accelBase = (11.5 + stats.accel * 0.9) * (1.14 - stats.weight * 0.028);

  const kart = {
    // --- public surface (contract §4.2) ---
    group,
    character,
    isPlayer: !!isPlayer,
    name: name || character.name,
    velocity: new THREE.Vector3(),
    speed: 0,
    yaw: 0,
    airborne: false,
    drifting: false,
    driftCharge: 0,
    driftTier: 0,
    boosting: false,
    boostTimer: 0,
    item: null,
    isShrunk: false,

    // --- internals (private-ish; used by camera/AI/tests) ---
    _parts: parts,
    _spinTimer: 0,
    _spinDuration: 1.4,
    _invincibleTimer: 0,
    _tintActive: false,
    _hopTimer: 0,
    _driftDir: 0,
    _prevDrift: false,
    _vy: 0,
    _y: 0,
    _waterTimer: 0,
    _waterEmitted: false,
    _sink: 0,
    _offroadEmitTimer: 0,
    _boostMul: 1,
    _shrunkScale: 1,
    _steerVisual: 0,
    _pitchVisual: 0,
    _rollVisual: 0,
    _lateral: 0,        // sideways slide component (m/s) along kart-right
    _aiTopMul: 1,       // set externally by ai.js rubber-banding (documented hook)
    _time: 0,
  };

  Object.defineProperties(kart, {
    position: { get() { return group.position; }, enumerable: true },
    quaternion: { get() { return group.quaternion; }, enumerable: true },
  });

  // -----------------------------------------------------------------------
  // Public methods
  // -----------------------------------------------------------------------

  kart.setItem = function setItem(item) {
    this.item = item ?? null;
  };

  kart.setInvincible = function setInvincible(seconds) {
    this._invincibleTimer = Math.max(this._invincibleTimer, seconds);
  };

  kart.isInvincible = function isInvincible() {
    return this._invincibleTimer > 0;
  };

  kart.setShrunk = function setShrunk(shrunk) {
    this.isShrunk = !!shrunk;
  };

  kart.spinOut = function spinOut(duration = 1.4) {
    if (this._invincibleTimer > 0) return; // stars protect
    this._spinTimer = duration;
    this._spinDuration = duration;
    this.speed *= 0.4;
    this._cancelDrift(false);
    this._hopTimer = 0;
    events.emit('kart:spinout', { kart: this });
  };

  // Optional third arg `source` tags the kart:boost event ('pad' | 'mushroom'
  // | 'star' | ...). Mini-turbo passes 'mini-turbo' internally. main.js
  // handles pad sfx/particles itself, so external callers may omit it.
  // Stacking per contract: latest wins.
  kart.addBoost = function addBoost(speedMul, duration, source = null) {
    this._boostMul = speedMul;
    this.boostTimer = duration;
    this.boosting = true;
    if (source) events.emit('kart:boost', { kart: this, source, mul: speedMul });
  };

  kart.respawn = function respawn(position, quaternion) {
    group.position.copy(position);
    this._y = position.y;
    if (quaternion) {
      _euler.setFromQuaternion(quaternion, 'YXZ');
      this.yaw = _euler.y;
    }
    _qYaw.setFromAxisAngle(Y_AXIS, this.yaw);
    group.quaternion.copy(_qYaw);
    this.speed = 0;
    this.velocity.set(0, 0, 0);
    this._lateral = 0;
    this._vy = 0;
    this.airborne = false;
    this._cancelDrift(false);
    this._spinTimer = 0;
    this._hopTimer = 0;
    this._prevDrift = false;
    this._waterTimer = 0;
    this._waterEmitted = false;
    this._sink = 0;
    this.boostTimer = 0;
    this.boosting = false;
    this._boostMul = 1;
    parts.visual.position.y = 0;
  };

  // -----------------------------------------------------------------------
  // Drift helpers
  // -----------------------------------------------------------------------

  kart._tierFor = function tierFor(charge) {
    if (charge >= DRIFT_CHARGE_TIERS[2]) return 3;
    if (charge >= DRIFT_CHARGE_TIERS[1]) return 2;
    if (charge >= DRIFT_CHARGE_TIERS[0]) return 1;
    return 0;
  };

  kart._cancelDrift = function cancelDrift(grantTurbo) {
    if (this.drifting && grantTurbo && this.driftTier >= 1) {
      const tier = this.driftTier;
      events.emit('kart:mini-turbo', { kart: this, tier });
      this.addBoost(MINI_TURBO_MUL[tier], MINI_TURBO_DUR[tier], 'mini-turbo');
    }
    this.drifting = false;
    this.driftCharge = 0;
    this.driftTier = 0;
    this._driftDir = 0;
  };

  // -----------------------------------------------------------------------
  // Per-frame update
  // -----------------------------------------------------------------------
  // input: {steer:-1..1, throttle:0..1, brake:0..1, drift:bool}
  // surface: track.surfaceAt() → {type, grip, maxSpeedMul, groundY}
  kart.update = function update(dt, input, surface) {
    this._time += dt;
    const steer = clamp(input.steer || 0, -1, 1);
    const throttle = clamp(input.throttle || 0, 0, 1);
    const brake = clamp(input.brake || 0, 0, 1);
    const driftInput = !!input.drift;
    const surf = surface || { type: 'road', grip: 1, maxSpeedMul: 1, groundY: this._y };
    const grip = clamp(surf.grip ?? 1, 0.05, 1);

    // --- timers ---
    if (this.boostTimer > 0) {
      this.boostTimer -= dt;
      if (this.boostTimer <= 0) { this.boostTimer = 0; this.boosting = false; this._boostMul = 1; }
      else this.boosting = true;
    }
    if (this._invincibleTimer > 0) this._invincibleTimer = Math.max(0, this._invincibleTimer - dt);
    if (this._offroadEmitTimer > 0) this._offroadEmitTimer -= dt;

    const groundY = surf.groundY ?? this._y;
    const spinning = this._spinTimer > 0;
    const driftPressed = driftInput && !this._prevDrift;
    this._prevDrift = driftInput;

    // --- spin-out: locked controls, ~3 revs over the duration ---
    if (spinning) {
      this._spinTimer -= dt;
      this.yaw += ((Math.PI * 6) / this._spinDuration) * dt;
      const decay = 1 - Math.min(1, 3.2 * dt);
      this.speed *= decay;
      if (Math.abs(this.speed) < 0.4) this.speed = 0;
    } else {
      this._controlStep(dt, steer, driftPressed, driftInput);
    }

    // --- longitudinal speed ---
    this._integrateSpeed(dt, surf, grip, spinning ? 0 : throttle, spinning ? 0 : brake);

    // --- drift charge accumulation ---
    if (!spinning) this._driftStep(dt, steer);

    // --- yaw ---
    const absSpeed = Math.abs(this.speed);
    const steerScale = clamp((absSpeed - 0.5) / 2.0, 0, 1); // zero below 0.5 m/s
    if (!spinning) {
      let yawRate;
      if (this.drifting && this._driftDir !== 0) {
        const dir = this._driftDir;
        const inward = Math.max(0, steer * dir);
        const outward = Math.max(0, -steer * dir);
        const driftRate = (0.70 + 0.30 * inward - 0.42 * outward) * clamp(absSpeed / 16, 0.5, 1.0);
        yawRate = -dir * driftRate * (0.55 + 0.45 * grip);
      } else {
        const speed01 = clamp(absSpeed / 30, 0, 1);
        const turnBase = 0.54 - 0.20 * speed01; // ~0.54 low/mid → ~0.34 at top
        const airMul = this.airborne ? 0.15 : 1;
        const gripSteer = 0.45 + 0.55 * grip;
        const dirSign = this.speed >= 0 ? 1 : -1; // inverted steering in reverse
        yawRate = -steer * turnBase * handlingFactor * gripSteer * steerScale * airMul * dirSign;
      }
      this.yaw += yawRate * dt;
    }
    // keep yaw bounded
    if (this.yaw > Math.PI) this.yaw -= Math.PI * 2;
    else if (this.yaw < -Math.PI) this.yaw += Math.PI * 2;
    _qYaw.setFromAxisAngle(Y_AXIS, this.yaw);
    group.quaternion.copy(_qYaw);

    // --- lateral slide + velocity composition ---
    const fwdX = Math.sin(this.yaw);
    const fwdZ = Math.cos(this.yaw);
    const rightX = -fwdZ;
    const rightZ = fwdX;

    let slideTarget = 0;
    if (this.drifting && this._driftDir !== 0) {
      slideTarget = -this._driftDir * Math.min(absSpeed * 0.14, 4.0);
    }
    const slideLerp = 1 - Math.exp(-(2 + grip * 9) * dt);
    this._lateral += (slideTarget - this._lateral) * slideLerp;

    const desiredVX = fwdX * this.speed + rightX * this._lateral;
    const desiredVZ = fwdZ * this.speed + rightZ * this._lateral;
    // On low grip the velocity vector lags the heading (slide feel).
    const align = 1 - Math.exp(-(3 + grip * 10) * dt);
    this.velocity.x += (desiredVX - this.velocity.x) * align;
    this.velocity.z += (desiredVZ - this.velocity.z) * align;

    group.position.x += this.velocity.x * dt;
    group.position.z += this.velocity.z * dt;

    // --- vertical: ground follow / airborne / water ---
    this._verticalStep(dt, surf, groundY);

    // --- events tied to surface ---
    if (!spinning && grip < 0.95 && absSpeed > 4 && this._offroadEmitTimer <= 0 && !this.airborne) {
      this._offroadEmitTimer = 0.15;
      events.emit('kart:offroad', { kart: this, speed: absSpeed });
    }

    this._visualStep(dt, steer, throttle, brake, absSpeed);
  };

  // Control sub-steps ------------------------------------------------------

  kart._controlStep = function _controlStep(dt, steer, driftPressed, driftInput) {
    // Hop & drift engage/release.
    const absSpeed = Math.abs(this.speed);

    if (this._hopTimer > 0) this._hopTimer -= dt;

    if (driftPressed && !this.drifting && this._hopTimer <= 0 && !this.airborne &&
        absSpeed >= DRIFT_MIN_SPEED && Math.abs(steer) > 0.2) {
      this._hopTimer = HOP_TIME;
      events.emit('kart:hop', { kart: this });
    }

    if (!this.drifting && driftInput && !this.airborne && this._hopTimer <= 0.06 &&
        absSpeed >= DRIFT_ENGAGE_SPEED && Math.abs(steer) > 0.2) {
      this.drifting = true;
      this._driftDir = steer > 0 ? 1 : -1;
      this.driftCharge = 0;
      this.driftTier = 0;
      events.emit('kart:drift-start', { kart: this, dir: this._driftDir });
    }

    if (this.drifting && (!driftInput || absSpeed < 4.5 || this.airborne)) {
      this._cancelDrift(true);
    }
  };

  kart._driftStep = function _driftStep(dt, steer) {
    if (!this.drifting) return;
    const absSpeed = Math.abs(this.speed);
    this.driftCharge += dt * (0.5 + 0.5 * Math.abs(steer)) * clamp(absSpeed / 18, 0.3, 1.25);
    const tier = this._tierFor(this.driftCharge);
    if (tier > this.driftTier) {
      this.driftTier = tier;
      events.emit('kart:drift-tier', { kart: this, tier });
    }
  };

  kart._integrateSpeed = function _integrateSpeed(dt, surf, grip, throttle, brake) {
    const topBase = BASE_TOP_SPEED * speedFactor * (surf.maxSpeedMul ?? 1) *
      (this.isShrunk ? SHRUNK_TOP_MUL : 1) * (this._aiTopMul || 1);
    const top = this.boosting ? topBase * this._boostMul : topBase;

    const accel = accelBase * (this.boosting ? 1 + (this._boostMul - 1) * 1.2 : 1) *
      (this.isShrunk ? 0.9 : 1);

    if (throttle > 0) {
      if (this.speed < -0.1) {
        // throttle while reversing = brake out of reverse
        this.speed = Math.min(0, this.speed + BRAKE_DECEL * throttle * dt);
      } else {
        this.speed += accel * throttle * (1 - 0.55 * clamp(this.speed / Math.max(top, 1), 0, 1.4)) * dt;
      }
    } else if (brake > 0) {
      if (this.speed > 0.4) {
        this.speed = Math.max(0, this.speed - BRAKE_DECEL * brake * dt);
      } else {
        this.speed = Math.max(REVERSE_TOP, this.speed - 9 * brake * dt);
      }
    } else {
      // natural coast drag
      const dec = (COAST_DECEL_BASE + Math.abs(this.speed) * COAST_DECEL_SPEED) * dt;
      if (this.speed > 0) this.speed = Math.max(0, this.speed - dec);
      else if (this.speed < 0) this.speed = Math.min(0, this.speed + dec);
    }

    // off-road / water extra drag
    if (grip < 0.95) this.speed -= this.speed * (1 - grip) * 0.9 * dt;
    if (surf.type === 'water') this.speed *= Math.exp(-1.7 * dt);

    // soft ceiling (decays back after a boost ends)
    if (this.speed > top) this.speed -= (this.speed - top) * Math.min(1, 3.5 * dt);
    if (this.speed < REVERSE_TOP) this.speed = REVERSE_TOP;
  };

  kart._verticalStep = function _verticalStep(dt, surf, groundY) {
    const water = surf.type === 'water';

    if (this.airborne) {
      this._vy += GRAVITY * dt;
      this._y += this._vy * dt;
      if (this._y <= groundY) {
        this._y = groundY;
        const impact = Math.max(0, -this._vy);
        this.airborne = false;
        this._vy = 0;
        if (impact > 1) events.emit('kart:land', { kart: this, impact });
      }
    } else {
      const drop = this._y - groundY;
      if (drop > AIRBORNE_DROP) {
        // ground fell away (ramp crest): launch
        this.airborne = true;
        this._vy = Math.max(0, this._launchVy || 0);
      } else {
        // follow the ground (remember vertical speed for launches)
        const yVel = (groundY - this._y) / Math.max(dt, 1e-4);
        this._launchVy = yVel;
        this._y += (groundY - this._y) * Math.min(1, 18 * dt);
        if (Math.abs(groundY - this._y) < 0.01) this._y = groundY;
      }
    }

    // water sink + event
    if (water && !this.airborne) {
      this._waterTimer += dt;
      this._sink = Math.min(0.55, this._sink + dt * 0.5);
      if (this._waterTimer >= WATER_EMIT_DELAY && !this._waterEmitted) {
        this._waterEmitted = true;
        events.emit('kart:water', { kart: this });
      }
    } else {
      this._waterTimer = 0;
      this._waterEmitted = false;
      this._sink = Math.max(0, this._sink - dt * 2.5);
    }

    group.position.y = this._y;
  };

  kart._visualStep = function _visualStep(dt, steer, throttle, brake, absSpeed) {
    const v = parts.visual;

    // smoothed steer/roll/pitch juice
    this._steerVisual += (steer - this._steerVisual) * Math.min(1, 10 * dt);
    const speed01 = clamp(absSpeed / 26, 0, 1.2);
    const rollTarget = -this._steerVisual * 0.10 * clamp(absSpeed / 14, 0, 1);
    this._rollVisual += (rollTarget - this._rollVisual) * Math.min(1, 8 * dt);
    const pitchTarget = (brake * 0.05 - throttle * 0.028) * clamp(absSpeed / 10, 0, 1) +
      (this.airborne ? clamp(-this._vy * 0.006, -0.06, 0.1) : 0);
    this._pitchVisual += (pitchTarget - this._pitchVisual) * Math.min(1, 8 * dt);

    v.rotation.z = this._rollVisual;
    v.rotation.x = this._pitchVisual;
    v.rotation.y = this.drifting ? -this._driftDir * 0.16 : v.rotation.y * (1 - Math.min(1, 8 * dt));

    // hop bump
    let hopY = 0;
    if (this._hopTimer > 0) {
      const ph = 1 - this._hopTimer / HOP_TIME; // 0..1
      hopY = Math.sin(ph * Math.PI) * 0.42;
    }
    v.position.y = hopY - this._sink;

    // shrunk scale (smooth)
    const scaleTarget = this.isShrunk ? SHRUNK_SCALE : 1;
    this._shrunkScale += (scaleTarget - this._shrunkScale) * Math.min(1, 8 * dt);
    v.scale.setScalar(this._shrunkScale);

    // wheels: spin + front steer
    const wheelSpin = (this.speed / 0.27) * dt;
    for (const w of parts.wheels) w.rotation.x += wheelSpin;
    const steerAngle = -this._steerVisual * 0.42;
    for (const p of parts.steerPivots) {
      p.rotation.y += (steerAngle - p.rotation.y) * Math.min(1, 14 * dt);
    }

    // boost flames + exhaust glow
    const boosting = this.boosting;
    for (const f of parts.flames) {
      f.visible = boosting;
      if (boosting) {
        const s = 0.38 + 0.14 * Math.sin(this._time * 42) + 0.1 * this._boostMul;
        f.scale.set(s, s * (1.1 + 0.3 * Math.sin(this._time * 55)), 1);
        f.material.opacity = 0.75 + 0.25 * Math.sin(this._time * 60);
      }
    }
    const exEmissive = boosting ? 0.9 : 0.0;
    parts.exhaustMat.emissive.setRGB(exEmissive, exEmissive * 0.45, exEmissive * 0.1);

    // star invincibility: hue-cycle tint on body + accent
    if (this._invincibleTimer > 0) {
      const hue = (this._time * 2.4) % 1;
      parts.bodyMat.color.setHSL(hue, 0.85, 0.55);
      parts.bodyMat.emissive.setHSL(hue, 0.9, 0.3);
      parts.accentMat.color.setHSL((hue + 0.5) % 1, 0.85, 0.6);
      this._tintActive = true;
    } else if (this._tintActive) {
      parts.bodyMat.color.set(character.color);
      parts.bodyMat.emissive.set(character.color).multiplyScalar(0.14);
      parts.accentMat.color.set(character.accent);
      this._tintActive = false;
    }
  };

  // Initialize at origin so headless use is safe before first respawn().
  kart.respawn(new THREE.Vector3(0, 0, 0), new THREE.Quaternion());

  return kart;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}