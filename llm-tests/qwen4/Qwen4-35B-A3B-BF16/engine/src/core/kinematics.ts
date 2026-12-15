// Pure kinematics of the V8 engine — no Three.js dependency, fully testable.
//
// Single source of truth: crank angle θ (degrees). Every component position is
// a pure function of θ (and per-cylinder constants), never of frame timing.
//
// Slider-crank solution (per specification §5):
//   Given cylinder axis unit vector u, in-plane perpendicular v = ẑ × u, and
//   crank pin position q (radius r, phase φ):
//       s = dot(q, u) + sqrt(L² − dot(q, v)²)
//   where L is the rod center-to-center length. The piston pin sits at
//   p = s·u + (0, 0, z_cyl), which guarantees |p − q| = L exactly.

import type { CylinderLayout } from './spec.ts';
import { mod720 } from './spec.ts';

export const DEG = Math.PI / 180;

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export const v3 = (x = 0, y = 0, z = 0): Vec3 => ({ x, y, z });
export const add = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
export const sub = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
export const scale = (a: Vec3, k: number): Vec3 => ({ x: a.x * k, y: a.y * k, z: a.z * k });
export const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
export const cross = (a: Vec3, b: Vec3): Vec3 => ({
  x: a.y * b.z - a.z * b.y,
  y: a.z * b.x - a.x * b.z,
  z: a.x * b.y - a.y * b.x,
});
export const length = (a: Vec3): number => Math.hypot(a.x, a.y, a.z);
export const normalize = (a: Vec3): Vec3 => {
  const l = length(a) || 1;
  return { x: a.x / l, y: a.y / l, z: a.z / l };
};
export const lerp3 = (a: Vec3, b: Vec3, t: number): Vec3 => ({
  x: a.x + (b.x - a.x) * t,
  y: a.y + (b.y - a.y) * t,
  z: a.z + (b.z - a.z) * t,
});

/** Crank pin center for a cylinder at crank angle θ (deg). Pin orbit radius r. */
export function crankPinPosition(thetaDeg: number, pinAngleDeg: number, crankRadius: number): Vec3 {
  const a = (thetaDeg + pinAngleDeg) * DEG;
  return { x: crankRadius * Math.cos(a), y: crankRadius * Math.sin(a), z: 0 };
}

/** Axial piston-pin coordinate s from the slider-crank equation. */
export function pistonPinS(q: Vec3, u: Vec3, v: Vec3, rodLength: number): number {
  const a = dot(q, u);
  const b = dot(q, v);
  const disc = rodLength * rodLength - b * b;
  if (disc < 0) {
    // Cannot happen for a physical engine (L > r); fail loudly in tests.
    throw new Error(`kinematics: rod too short for crank offset (disc=${disc})`);
  }
  return a + Math.sqrt(disc);
}

/** Scalar axial position of the piston pin for a cylinder at crank angle θ. */
export function pistonPinSAt(thetaDeg: number, cyl: CylinderLayout, crankRadius: number, rodLength: number): number {
  const q = crankPinPosition(thetaDeg, cyl.pinAngleDeg, crankRadius);
  return pistonPinS(q, cyl.axis, cyl.perp, rodLength);
}

/** World position of the piston pin (small end center) for a cylinder at θ. */
export function pistonPinPosition(thetaDeg: number, cyl: CylinderLayout, crankRadius: number, rodLength: number): Vec3 {
  const s = pistonPinSAt(thetaDeg, cyl, crankRadius, rodLength);
  return { x: s * cyl.axis.x, y: s * cyl.axis.y, z: cyl.z };
}

/** Big end center = crank pin position, lifted to the cylinder's z plane. */
export function crankPinAtCylinderZ(thetaDeg: number, cyl: CylinderLayout, crankRadius: number): Vec3 {
  const q = crankPinPosition(thetaDeg, cyl.pinAngleDeg, crankRadius);
  return { x: q.x, y: q.y, z: cyl.z };
}

export interface PistonState {
  /** Axial coordinate of the piston pin (cm from crank center along bank axis) */
  s: number;
  /** Distance from TDC along the bank axis (cm); 0 at TDC */
  fromTdc: number;
  /** ds/dθ (cm per degree of crank rotation) */
  dsPerDeg: number;
  /** Minimum/maximum possible s */
  sMin: number;
  sMax: number;
}

/** Full piston state including numerical velocity coefficient ds/dθ. */
export function pistonState(thetaDeg: number, cyl: CylinderLayout, crankRadius: number, rodLength: number): PistonState {
  const s = pistonPinSAt(thetaDeg, cyl, crankRadius, rodLength);
  const h = 0.01; // deg
  const sPlus = pistonPinSAt(thetaDeg + h, cyl, crankRadius, rodLength);
  const sMinus = pistonPinSAt(thetaDeg - h, cyl, crankRadius, rodLength);
  return {
    s,
    fromTdc: rodLength + crankRadius - s,
    dsPerDeg: (sPlus - sMinus) / (2 * h),
    sMin: rodLength - crankRadius,
    sMax: rodLength + crankRadius,
  };
}

/**
 * Piston pin velocity in m/s given engine rpm.
 * v = ds/dθ · ω,  ω = rpm/60 · 360 °/s.
 */
export function pistonVelocityMs(st: PistonState, rpm: number): number {
  return (st.dsPerDeg * (rpm / 60) * 360) / 100; // cm/s → m/s
}

// ---------------------------------------------------------------------------
// Four-stroke cycle
// ---------------------------------------------------------------------------

export type Stroke = 'intake' | 'compression' | 'power' | 'exhaust';

/**
 * Cycle angle γ for a cylinder: 0 at power TDC (ignition), increasing with
 * crank rotation. Strokes:
 *   γ ∈ [0,180)   power       (descending, combustion)
 *   γ ∈ [180,360) exhaust     (ascending)
 *   γ ∈ [360,540) intake      (descending)
 *   γ ∈ [540,720) compression (ascending, ignition at γ→720≡0)
 */
export function cycleAngle(cyl: CylinderLayout, crankCycleDeg: number): number {
  return mod720(crankCycleDeg - cyl.firingAngleDeg);
}

export function strokeOf(gamma: number): Stroke {
  if (gamma < 180) return 'power';
  if (gamma < 360) return 'exhaust';
  if (gamma < 540) return 'intake';
  return 'compression';
}

/** Smooth cam-like lift window (Hann) centered at `center`, `durationDeg` wide. */
function liftWindow(gamma: number, center: number, durationDeg: number): number {
  let d = gamma - center;
  if (d > 360) d -= 720;
  if (d < -360) d += 720;
  const half = durationDeg / 2;
  if (Math.abs(d) >= half) return 0;
  return 0.5 * (1 + Math.cos((Math.PI * d) / half));
}

export interface ValveState {
  intake: number; // 0..1 fraction of max lift
  exhaust: number;
}

/**
 * Valve lift fractions from the 4-stroke cycle angle.
 * Intake peaks mid-intake stroke (γ=450), exhaust peaks mid-exhaust (γ=270).
 * Duration 250° crank gives realistic overlap around the gas-exchange TDC.
 */
export function valveLiftFractions(gamma: number): ValveState {
  return {
    intake: liftWindow(gamma, 450, 250),
    exhaust: liftWindow(gamma, 270, 250),
  };
}

/** Camshaft angle: exactly half crank speed. */
export function camAngleDeg(crankThetaDeg: number): number {
  return crankThetaDeg / 2;
}

/**
 * Combustion glow intensity 0..1 for the power stroke.
 * Sharp flash at ignition (γ=0), exponential decay through early power stroke.
 */
export function combustionIntensity(gamma: number): number {
  if (gamma >= 220) return 0;
  return Math.exp(-gamma / 42);
}

/** In-cylinder mixture compression glow 0..1 (visual only). */
export function compressionGlow(gamma: number): number {
  // ramps up during compression (540→720), drops at ignition
  if (gamma < 540) return 0;
  const t = (gamma - 540) / 180;
  return t * t * 0.55;
}