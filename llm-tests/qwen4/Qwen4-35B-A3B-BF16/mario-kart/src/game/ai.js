// Turbo Kart — AI drivers (CONTRACT §4.5).
//
// Steering: pure-pursuit waypoint following with a curvature feed-forward
// term. The raw bearing error to a lookahead point is far smaller than the
// error a proportional controller would need to actually achieve the required
// yaw rate, so we convert the pursuit geometry to a target curvature
// (κ = 2·sin(α)/L_d), scale it by speed into the yaw rate the kart's steering
// can produce, and close a small PD loop on the residual heading/lane error.
// This tracks the racing line cleanly at 25-30 m/s without oscillation.
//
// Also: lane offsets + slow wander, curvature-based corner braking, drift on
// sustained sharp corners (released for mini-turbo like a player), skill-
// scaled rubber-banding via kart._aiTopMul (read by kart.js top speed),
// item decisions per §5.4 (useItem = one-frame edge), and stuck recovery.
//
// STUCK RECOVERY DECISION (documented per contract): the AI respawns the kart
// DIRECTLY via kart.respawn(track.respawnPoint(pos)). main.js must NOT also
// handle an 'ai:stuck' event — none is emitted.
//
// Rubber-band hook: kart._aiTopMul (default 1) is written by the AI each
// frame; kart.js multiplies it into top speed. Documented for the orchestrator.

import * as THREE from 'three';

export const DIFFICULTY = {
  easy: {
    skill: [0.35, 0.55],
    label: 'Easy',
    blurb: 'Relaxed rivals who make mistakes.',
  },
  normal: {
    skill: [0.55, 0.78],
    label: 'Normal',
    blurb: 'Competent drivers who drift and use items.',
  },
  hard: {
    skill: [0.75, 0.95],
    label: 'Hard',
    blurb: 'Sharp lines, early mini-turbos, ruthless items.',
  },
};

// deterministic RNG (mulberry32) — same config ⇒ same race behavior
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashSeed(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }
function wrapPi(a) {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

const _p1 = new THREE.Vector3();
const _t1 = new THREE.Vector3();
const _t2 = new THREE.Vector3();

export function createAI({ kart, track, race, skill = 0.7, lane = 0 }) {
  const rng = mulberry32(hashSeed(`${kart.name || kart.character?.id || 'ai'}:${skill}:${lane}`));

  let time = rng() * 100;          // wander phase offset
  let prevErr = 0;
  let stuckT = 0;
  let offTrackT = 0;
  let driftApproachT = 0;
  let driftHoldT = 0;
  let driftCooldown = 0;
  let wantDrift = false;
  let itemCooldown = 0;
  let itemDelay = 0.3 + rng() * 1.2;
  let noiseT = 0;
  let noiseAmp = 0;

  const handlingFactor = 0.82 + (kart.character?.stats?.handling ?? 6) * 0.036;
  const maxDriftTime = 1.0 + skill * 2.5;
  const latAccel = 12 + skill * 8;         // m/s² cornering budget
  const kp = 0.9 + skill * 0.7;            // residual heading P
  const kd = 0.05 + skill * 0.05;          // heading rate D
  const laneKeep = 0.022 + skill * 0.01;

  const ZERO = { steer: 0, throttle: 0, brake: 0, drift: false, useItem: false };

  function finishedAlready() {
    return !!(race && race.finishOrder && race.finishOrder.some((e) => e.kart === kart));
  }

  function rubberBand() {
    if (!race || !race.karts || typeof race.progress !== 'function') { kart._aiTopMul = 1; return; }
    const player = race.karts.find((k) => k.isPlayer);
    if (!player || player === kart) { kart._aiTopMul = 1; return; }
    const gap = race.progress(player) - race.progress(kart); // laps (+ = AI behind)
    const help = 1.25 - skill * 0.5; // weaker AI gets more catch-up
    if (gap > 0.05) {
      kart._aiTopMul = 1 + Math.min(0.12, gap * 0.5) * help;
    } else if (gap < -0.05) {
      kart._aiTopMul = 1 - Math.min(0.08, -gap * 0.35) * help;
    } else {
      kart._aiTopMul = 1;
    }
  }

  function signedCurvature(u) {
    // + = turning right (yaw decreasing), from two nearby tangents.
    const du = 0.014;
    track.curve.getTangentAt(((u - du * 0.5) % 1 + 1) % 1, _t1);
    track.curve.getTangentAt(((u + du * 0.5) % 1 + 1) % 1, _t2);
    const crossY = _t1.z * _t2.x - _t1.x * _t2.z;
    const arc = du * track.length;
    return arc > 1e-6 ? -crossY / arc : 0;
  }

  function itemDecision(dt, proj, kappa, v) {
    if (!kart.item) return false;
    if (itemCooldown > 0) return false;
    let use = false;
    const others = race && race.karts ? race.karts.filter((k) => k !== kart) : [];
    const fx = Math.sin(kart.yaw);
    const fz = Math.cos(kart.yaw);

    switch (kart.item) {
      case 'star':
      case 'lightning': {
        itemDelay -= dt;
        if (itemDelay <= 0) use = true;
        break;
      }
      case 'banana': {
        for (const o of others) {
          const dx = o.position.x - kart.position.x;
          const dz = o.position.z - kart.position.z;
          const along = dx * fx + dz * fz;
          const dist = Math.hypot(dx, dz);
          if (along < -1 && dist < 12 && Math.abs(along) < 14) { use = true; break; }
        }
        break;
      }
      case 'mushroom': {
        if (Math.abs(kappa) < 0.0045 && v > 13) use = true;
        else if (race && race.placeOf(kart) > 1 && Math.abs(kappa) < 0.008 && v > 18 && rng() < 0.5 * dt) use = true;
        break;
      }
      case 'shell-green': {
        for (const o of others) {
          const dx = o.position.x - kart.position.x;
          const dz = o.position.z - kart.position.z;
          const dist = Math.hypot(dx, dz);
          const along = dx * fx + dz * fz;
          if (along > 2 && dist < 60) {
            const ang = Math.abs(Math.atan2(dx * fz - dz * fx, along));
            if (ang < 0.44) { use = true; break; }
          }
        }
        break;
      }
      case 'shell-red': {
        let best = null;
        let bestDist = Infinity;
        for (const o of others) {
          const dx = o.position.x - kart.position.x;
          const dz = o.position.z - kart.position.z;
          const dist = Math.hypot(dx, dz);
          const along = dx * fx + dz * fz;
          if (along > 2 && dist < 90 && dist < bestDist) {
            const ang = Math.abs(Math.atan2(dx * fz - dz * fx, along));
            if (ang < 0.7) { best = o; bestDist = dist; }
          }
        }
        if (best) use = true;
        break;
      }
      default:
        break;
    }

    if (use) {
      itemCooldown = 1.5;
      itemDelay = 0.3 + rng() * 1.2;
      return true;
    }
    return false;
  }

  const ai = {
    update(dt) {
      if (dt <= 0) return { ...ZERO };
      time += dt;
      if (itemCooldown > 0) itemCooldown -= dt;
      if (driftCooldown > 0) driftCooldown -= dt;
      if (noiseT > 0) noiseT -= dt;

      if (finishedAlready()) {
        // coast to a stop after finishing
        const v = Math.abs(kart.speed);
        return { steer: 0, throttle: 0, brake: v > 3 ? 0.4 : 0, drift: false, useItem: false };
      }
      if (!race || !race.canDrive) return { ...ZERO };

      rubberBand();

      const proj = track.project(kart.position);
      const t = proj.t;
      const v = Math.abs(kart.speed);
      const halfW = track.width / 2;

      // --- lookahead waypoint (arc-length fraction ∝ speed) ---
      const ldM = clamp(8 + v * 0.55, 8, 26);           // meters
      const ldU = clamp(ldM / Math.max(track.length, 1), 0.008, 0.035);
      const uTarget = (t + ldU) % 1;
      track.curve.getPointAt(uTarget, _p1);
      track.curve.getTangentAt(uTarget, _t2);
      // right = tangent × up = (-tz, 0, tx)
      const wander = Math.sin(time * 0.35 + lane * 7.1) * 0.9 * (1.15 - skill * 0.6);
      let laneLat = lane * (halfW - 1.6) + wander;
      laneLat = clamp(laneLat, -(halfW - 1.2), halfW - 1.2);
      const tx = _p1.x + -_t2.z * laneLat;
      const tz = _p1.z + _t2.x * laneLat;

      // --- pure pursuit geometry ---
      const dx = tx - kart.position.x;
      const dz = tz - kart.position.z;
      const fx = Math.sin(kart.yaw);
      const fz = Math.cos(kart.yaw);
      const ld = Math.max(Math.hypot(dx, dz), 1e-3);
      const crossFD = fz * dx - fx * dz;   // < 0 when target is to the RIGHT
      const dotFD = fx * dx + fz * dz;
      const alpha = -Math.atan2(crossFD, dotFD); // + = target right
      const kappaPursuit = (2 * Math.sin(alpha)) / ld;

      // --- feed-forward + residual PD ---
      const speed01 = clamp(v / 30, 0, 1);
      const steerScale = clamp((v - 0.5) / 2.0, 0, 1);
      // effective yaw rate (rad/s) produced per unit of steer input at speed v
      const K = Math.max(0.1, (0.54 - 0.20 * speed01) * handlingFactor * steerScale);
      let steer = (kappaPursuit * Math.max(v, 2)) / K;

      // lateral error correction (keep the lane)
      const eLat = proj.lateral - laneLat;
      steer -= eLat * laneKeep * clamp(v / 8, 0, 1);

      // residual heading correction + rate damping (kills oscillation)
      const tanAt = track.curve.getTangentAt(t, _t1);
      const trackAng = Math.atan2(tanAt.x, tanAt.z);
      const errHead = wrapPi(kart.yaw - trackAng); // + = pointing left of tangent
      const headRate = wrapPi(errHead - prevErr) / dt;
      prevErr = errHead;
      steer -= errHead * kp;
      steer -= headRate * kd;

      // mistakes at low skill
      if (noiseT > 0) steer += noiseAmp;
      else if (rng() < 0.12 * (1 - skill) * dt) {
        noiseT = 0.25 + rng() * 0.3;
        noiseAmp = (rng() - 0.5) * 0.5 * (1.3 - skill);
      }

      steer = clamp(steer, -1, 1);

      // --- curvature, corner speed, braking ---
      const kappa = signedCurvature(t);
      const absK = Math.abs(kappa);
      const vCorner = Math.sqrt(latAccel / Math.max(absK, 1e-4));

      let throttle = 1;
      let brake = 0;
      if (v > vCorner && v > 6) {
        const over = (v - vCorner) / (vCorner * 0.6 + 4);
        brake = clamp(0.25 + over, 0.25, 1);
        throttle = brake > 0.55 ? 0 : 0.35;
      }
      // never brake out of a drift we're charging (keeps mini-turbo viable)
      if (kart.drifting && v > vCorner * 1.25) { throttle = 0.5; brake = 0; }

      // --- drift on sustained sharp corners ---
      const sharp = absK > 0.013 && v > 12;
      if (sharp) driftApproachT += dt;
      else driftApproachT = Math.max(0, driftApproachT - dt * 2);

      let driftOut = false;
      if (kart.drifting) {
        driftHoldT += dt;
        const exit = absK < 0.007 || v < 8 || driftHoldT > maxDriftTime ||
          (kart.driftTier >= 3 && driftHoldT > 1.2);
        if (exit) {
          wantDrift = false;
          driftHoldT = 0;
          driftApproachT = 0;
          driftCooldown = 0.7;
        } else {
          driftOut = true; // keep holding → kart releases mini-turbo on exit
        }
      } else if (!wantDrift && driftApproachT > 0.25 && v > 12 && driftCooldown <= 0) {
        wantDrift = true;
      }
      if (wantDrift && !kart.drifting) {
        // hand the drift to the kart (it hops + engages on its own rules)
        driftOut = true;
        if (Math.abs(steer) < 0.25) {
          // nudge steer toward the corner so the kart's engage test passes
          steer = clamp(steer + (kappa > 0 ? 0.3 : -0.3), -1, 1);
        }
      }
      if (!wantDrift) driftHoldT = 0;

      // --- items ---
      const useItem = itemDecision(dt, proj, kappa, v);

      // --- stuck recovery (DIRECT respawn — see header note) ---
      if (v < 1.5 && !kart.airborne) stuckT += dt; else stuckT = 0;
      if (Math.abs(proj.lateral) > halfW + 4) offTrackT += dt; else offTrackT = 0;
      if (stuckT > 2.5 || offTrackT > 4) {
        const rp = track.respawnPoint(kart.position);
        kart.respawn(rp.position, rp.quaternion);
        stuckT = 0;
        offTrackT = 0;
        wantDrift = false;
        driftHoldT = 0;
        driftApproachT = 0;
        driftCooldown = 1.0;
        prevErr = 0;
      }

      return { steer, throttle, brake, drift: driftOut, useItem };
    },

    setTargetLane(nextLane) {
      lane = nextLane;
    },

    dispose() {
      kart._aiTopMul = 1;
    },
  };

  return ai;
}