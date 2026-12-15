// ---------------------------------------------------------------------------
// animate.js — the whole diorama as a pure function of time.
//
// parts.update(t) positions every moving part. Every period below divides
// LOOP (48 s), and the car flow is shaped so three signal cycles advance the
// avenue traffic by exactly two block lengths — so t=LOOP and t=0 are the
// same frame and the loop is seamless.
// ---------------------------------------------------------------------------

import * as THREE from 'three';
import { LOOP, TRAFFIC, TRAIN, LINE2, LEVELS, STATION, STREET, BLOCK } from './layout.js';

const mod = (a, n) => ((a % n) + n) % n;
const lerp = (a, b, t) => a + (b - a) * t;
const clamp01 = (t) => (t < 0 ? 0 : t > 1 ? 1 : t);
const smooth = (t) => t * t * (3 - 2 * t);
// wrap v into [a, b)
const wrapR = (v, a, b) => { const p = b - a; return mod(v - a, p) + a; };

// Car flow: distance per 16 s signal cycle. Three cycles span two block
// lengths (2 * 2 * hx / 3) so the avenue tiles perfectly over LOOP.
const CYCLE_D = (2 * 2 * BLOCK.hx) / 3;          // 53.33
const V_GREEN = CYCLE_D / 9;                      // green 8 s + yellow ramp 2 s

function carDist(u) {
  if (u < TRAFFIC.green) return V_GREEN * u;
  const w = u - TRAFFIC.green;
  if (w < TRAFFIC.yellow) return V_GREEN * (TRAFFIC.green + w - (w * w) / (2 * TRAFFIC.yellow));
  return CYCLE_D;
}

export function attachAnimation(parts) {
  // --- escalator cleats: slide along each flight and wrap -------------------
  const cleats = [];
  for (const flight of parts.escalators || []) {
    const list = flight.children.filter((c) => c.name === 'cleat');
    if (list.length < 2) continue;
    const spacing = (list[list.length - 1].position.z - list[0].position.z) / (list.length - 1);
    const len = spacing * list.length;
    for (const c of list) cleats.push({ m: c, z0: c.position.z, spacing, len });
  }

  // --- crowd agents: role assigned the same way buildCrowd scattered them ---
  const crowd = parts.crowd;
  const agents = crowd
    ? crowd.data.map((d, i) => ({ i, role: i % 3, dir: i % 2 ? 1 : -1, ...d,
        zs: (i % 2 ? 1 : -1) * (STREET.roadHalf + 2.5),
        cx: STREET.crosswalkX + ((i % 3) - 1) * 1.4 }))
    : [];
  const M4 = new THREE.Matrix4();
  const HEAD_DY = 0.75;

  const train = parts.train, train2 = parts.train2;
  const STOP_X = 5.6, TUNNEL_X = -35;
  const setLamps = (pair, on) => { for (const m of pair) m.visible = on; };

  parts.update = (t) => {
    // -- traffic signals -----------------------------------------------------
    const u = mod(t, TRAFFIC.cycle);
    const phase = u < TRAFFIC.green ? 0 : u < TRAFFIC.green + TRAFFIC.yellow ? 1 : 2;
    for (const lamps of parts.lights) {
      lamps.red.emissiveIntensity = phase === 2 ? 2.6 : 0.05;
      lamps.yellow.emissiveIntensity = phase === 1 ? 2.6 : 0.05;
      lamps.green.emissiveIntensity = phase === 0 ? 2.6 : 0.05;
    }

    // -- avenue traffic: stop-go, wrapping at the block ends ------------------
    const D = carDist(u);
    for (const c of parts.cars) {
      const x = c.dir > 0 ? wrapR(c.baseX + D, -BLOCK.hx, BLOCK.hx)
                          : wrapR(c.baseX - D, -BLOCK.hx, BLOCK.hx);
      c.grp.position.x = x;
    }

    // -- escalators ------------------------------------------------------------
    const off = mod(t * 1.4, 1e9);
    for (const c of cleats) {
      c.m.position.z = mod(c.z0 + off + c.len / 2, c.len) - c.len / 2;
    }

    // -- main line train: tunnel -> dwell -> back to tunnel ---------------------
    const ut = mod(t, TRAIN.cycle);
    let tx = TUNNEL_X, leadA = false, leadB = false;
    if (ut < TRAIN.approach) {
      tx = lerp(TUNNEL_X, STOP_X, smooth(ut / TRAIN.approach)); leadB = true;
    } else if (ut < TRAIN.approach + TRAIN.dwell) {
      tx = STOP_X;
    } else if (ut < TRAIN.approach + TRAIN.dwell + TRAIN.depart) {
      tx = lerp(STOP_X, TUNNEL_X, smooth((ut - TRAIN.approach - TRAIN.dwell) / TRAIN.depart)); leadA = true;
    }
    train.position.x = tx;
    setLamps(train.userData.lampA, leadA);
    setLamps(train.userData.lampB, leadB);

    // -- line-2 shuttle: hidden under the west half, out through the trench,
    //    turnaround masked by the +Z headwall, back into the dark -------------
    const u2 = mod(t, LINE2.cycle);
    const HALF = LINE2.pass / 2, SPD = 41 / HALF;
    let z2 = -11, l2a = false, l2b = false;
    if (u2 < LINE2.pass) {
      if (u2 < HALF) { z2 = -11 + SPD * u2; l2a = true; }
      else { z2 = 30 - SPD * (u2 - HALF); l2b = true; }
      if (z2 > 30) z2 = 30;
    }
    train2.position.z = z2;
    setLamps(train2.userData.lampA, l2a);
    setLamps(train2.userData.lampB, l2b);

    // -- crowd ------------------------------------------------------------------
    if (crowd) {
      for (const a of agents) {
        let x = a.x, y = a.y, z = a.z;
        if (a.role === 0) {                       // platform: mill about
          x += Math.sin(t * 0.6 + a.i * 1.7) * 1.2;
          z += Math.cos(t * 0.5 + a.i) * 0.35;
        } else if (a.role === 1) {                // concourse: walk the hall
          x = wrapR(a.x + a.dir * 1.25 * t, -30, 30);
          z += Math.sin(t * 0.8 + a.i) * 0.2;
        } else if (a.i % 5 === 0) {               // crossers: wait, then zebra
          const uc = mod(t, TRAFFIC.cycle);
          const s = smooth(clamp01((uc - (TRAFFIC.green + TRAFFIC.yellow + 0.5)) / 4.5));
          x = a.cx;
          z = lerp(a.zs, -a.zs, s);
        } else {                                  // sidewalks: stroll
          x = wrapR(a.x + a.dir * 2.5 * t, -30, 30);
        }
        M4.makeTranslation(x, y, z);
        crowd.bodies.setMatrixAt(a.i, M4);
        M4.makeTranslation(x, y + HEAD_DY, z);
        crowd.heads.setMatrixAt(a.i, M4);
      }
      crowd.bodies.instanceMatrix.needsUpdate = true;
      crowd.heads.instanceMatrix.needsUpdate = true;
    }
  };
}