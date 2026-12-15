// Engine specification and cylinder layout for a 90° cross-plane V8,
// four-stroke gasoline engine. All linear dimensions are in centimeters (cm),
// all angles in degrees.
//
// Coordinate system (right-handed):
//   +Z : crankshaft axis, rear of engine (flywheel side)
//   +Y : up
//   +X : right (viewer's right when looking at the engine front)
//   Crank rotation angle θ increases => crank pin rotates counter-clockwise
//   in the XY plane when viewed from +Z.
//
// Cylinder numbering (per specification):
//   Left  bank (front→rear): 1, 3, 5, 7
//   Right bank (front→rear): 2, 4, 6, 8
//   Firing order: 1 → 8 → 4 → 3 → 6 → 5 → 7 → 2  (90° interval, 720° cycle)

import type { Stroke, Vec3 } from './kinematics.ts';

export const DEG = Math.PI / 180;

export interface EngineSpec {
  cylinderCount: 8;
  bankIncludedAngleDeg: 90;
  bankTiltDeg: 45; // each bank tilted 45° from vertical
  crankRadius: number; // crank throw radius (half stroke)
  boreRadius: number;
  rodLength: number; // connecting rod center-to-center length
  pistonCompressionHeight: number; // piston pin center → crown top
  pistonSkirtBelowPin: number; // piston pin center → skirt bottom
  pistonPinRadius: number;
  cylinderPairSpacing: number; // distance between crank throw centers
  pairLateralOffset: number; // each cylinder of a shared-pin pair is offset ±from pair center
  deckHeight: number; // block top surface, measured along bank axis from crank center
  bankBottom: number; // bank block bottom, measured along bank axis
  bankHalfWidth: number; // bank block half-width (along bank lateral axis)
  crankcaseHalfWidth: number;
  crankcaseTop: number; // y of crankcase top edge
  crankcaseBottom: number; // y of crankcase bottom (pan rail)
  engineHalfLength: number; // z extent of crankcase
  headTop: number; // along bank axis
  coverTop: number; // along bank axis
  camAxisHeight: number; // camshaft axis distance along bank axis from crank center
  // Valvetrain stack (bank-local, along bank axis u):
  //   headTop 24.4 | spring base 24.5 | stem top / beam underside 26.1 |
  //   finger beam 26.3..26.7 | cam pad top 26.95 = camAxisHeight − lobe base 0.95 |
  //   cam axis 27.9 | intake lobe tip radius 2.457 (reaches 30.36) | cover interior top 30.6
  maxValveLift: number;
  valveStemRadius: number;
  valveHeadRadius: number;
  valveLateralOffset: number; // valve centerline offset from bank axis plane (intake +, exhaust −)
  firingOrder: readonly number[];
  firingIntervalDeg: 90;
  cycleDeg: 720;
  idleRpm: 800;
  maxRpm: 8000;
  redlineRpm: 6500;
}

export const SPEC: EngineSpec = {
  cylinderCount: 8,
  bankIncludedAngleDeg: 90,
  bankTiltDeg: 45,
  crankRadius: 3.9, // 78 mm stroke
  boreRadius: 4.35, // 87 mm bore
  rodLength: 13.5,
  pistonCompressionHeight: 2.6,
  pistonSkirtBelowPin: 3.4,
  pistonPinRadius: 0.9,
  cylinderPairSpacing: 9.6,
  pairLateralOffset: 2.0,
  deckHeight: 20.2,
  bankBottom: 6.0,
  bankHalfWidth: 5.8,
  crankcaseHalfWidth: 10.6,
  crankcaseTop: 5.0,
  crankcaseBottom: -8.0,
  engineHalfLength: 21.5,
  headTop: 24.4,
  coverTop: 31.0,
  camAxisHeight: 27.9,
  maxValveLift: 0.85,
  valveStemRadius: 0.28,
  valveHeadRadius: 1.55,
  valveLateralOffset: 2.05,
  firingOrder: [1, 8, 4, 3, 6, 5, 7, 2],
  firingIntervalDeg: 90,
  cycleDeg: 720,
  idleRpm: 800,
  maxRpm: 8000,
  redlineRpm: 6500,
};

export type Bank = 'L' | 'R';

export interface CylinderLayout {
  id: number; // 1..8
  bank: Bank;
  /** Position along the bank, front→rear index 0..3 */
  positionInBank: number;
  /** z coordinate of the cylinder axis */
  z: number;
  /** Unit vector along the cylinder axis (piston motion direction), u */
  axis: Vec3;
  /** Unit vector perpendicular to u in the XY plane, v = ẑ × u */
  perp: Vec3;
  /** Unit vector pointing from the bank toward the intake valley (inward), in XY */
  inward: Vec3;
  /** Crank pin phase angle φ: pin direction = θ + φ (CCW from +X, viewed from +Z) */
  pinAngleDeg: number;
  /** Index of the shared crank throw (0..3), front→rear */
  throwIndex: number;
  /** Crank angle (within the 720° cycle) at which this cylinder fires (power TDC) */
  firingAngleDeg: number;
  /** Firing sequence position 0..7 */
  firingSequence: number;
}

function unit(v: Vec3): Vec3 {
  const l = Math.hypot(v.x, v.y, v.z);
  return { x: v.x / l, y: v.y / l, z: v.z / l };
}

export function mod360(d: number): number {
  return ((d % 360) + 360) % 360;
}
export function mod720(d: number): number {
  return ((d % 720) + 720) % 720;
}

/** Build the full cylinder layout: axes, phases, z positions, firing angles. */
export function buildCylinderLayout(spec: EngineSpec = SPEC): CylinderLayout[] {
  const t = spec.bankTiltDeg * DEG;
  const sin = Math.sin(t);
  const cos = Math.cos(t);

  // Bank axis unit vectors (45° from vertical, 90° included angle)
  const uR: Vec3 = { x: sin, y: cos, z: 0 };
  const uL: Vec3 = { x: -sin, y: cos, z: 0 };
  // perp v = ẑ × u  (right-handed basis (v, ẑ, u))
  const vR: Vec3 = { x: -uR.y, y: uR.x, z: 0 };
  const vL: Vec3 = { x: -uL.y, y: uL.x, z: 0 };
  // inward (toward the intake valley between the banks)
  const inR: Vec3 = vR; // right bank: valley side is +v
  const inL: Vec3 = { x: -vL.x, y: -vL.y, z: 0 }; // left bank: valley side is −v

  const cylinders: CylinderLayout[] = [];
  for (let k = 0; k < 4; k++) {
    const pairZ = (k - 1.5) * spec.cylinderPairSpacing;
    for (const bank of ['L', 'R'] as const) {
      const id = bank === 'L' ? 2 * k + 1 : 2 * k + 2;
      const axis = bank === 'L' ? uL : uR;
      const perp = bank === 'L' ? vL : vR;
      const inward = bank === 'L' ? inL : inR;
      const firingAngleDeg = spec.firingOrder.indexOf(id) * spec.firingIntervalDeg;
      // TDC of a cylinder occurs when the crank pin aligns with the bank axis:
      //   θ + φ ≡ axisAngle  (mod 360),  axisAngle = 135° (L) / 45° (R)
      // With φ chosen this way, cylinders sharing a crank throw have identical
      // pin phases → true cross-plane shared-pin crankshaft.
      const axisAngle = bank === 'L' ? 135 : 45;
      const pinAngleDeg = mod360(axisAngle - firingAngleDeg);
      cylinders.push({
        id,
        bank,
        positionInBank: k,
        z: pairZ + (bank === 'L' ? -spec.pairLateralOffset : spec.pairLateralOffset),
        axis: unit(axis),
        perp: unit(perp),
        inward: unit(inward),
        pinAngleDeg,
        throwIndex: k,
        firingAngleDeg,
        firingSequence: spec.firingOrder.indexOf(id),
      });
    }
  }
  return cylinders;
}

export const CYLINDERS: CylinderLayout[] = buildCylinderLayout();

export function cylinderById(id: number): CylinderLayout {
  const c = CYLINDERS.find((c) => c.id === id);
  if (!c) throw new Error(`Unknown cylinder ${id}`);
  return c;
}

/** Displacement in cc computed from the modeled bore × stroke. */
export function displacementCc(spec: EngineSpec = SPEC): number {
  const boreCm = spec.boreRadius * 2;
  const strokeCm = spec.crankRadius * 2;
  return 8 * Math.PI * 0.25 * boreCm * boreCm * strokeCm; // cm³ ≡ cc
}

export const STROKE_LABEL_KO: Record<Stroke, string> = {
  intake: '흡기',
  compression: '압축',
  power: '폭발',
  exhaust: '배기',
};

export const STROKE_COLOR: Record<Stroke, string> = {
  intake: '#3b82f6',
  compression: '#eab308',
  power: '#ef4444',
  exhaust: '#9ca3af',
};