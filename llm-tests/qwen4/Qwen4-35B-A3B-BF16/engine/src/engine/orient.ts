// Orientation helpers shared by engine parts.
//
// Bank-local frames use the right-handed basis (v, ẑ, u):
//   local X → bank lateral axis v (= ẑ × u)
//   local Y → world Z (crank/cam axis direction)
//   local Z → bank axis u (piston motion direction)
// Parts built in this frame (block slabs, heads, valvetrain) get a quaternion
// from makeBasis(v, ẑ, u), which has determinant +1 (no mirroring).

import * as THREE from 'three';
import type { CylinderLayout } from '../core/spec.ts';

const Z_AXIS = new THREE.Vector3(0, 0, 1);

export function bankQuaternion(cyl: Pick<CylinderLayout, 'axis' | 'perp'>): THREE.Quaternion {
  const m = new THREE.Matrix4();
  m.makeBasis(
    new THREE.Vector3(cyl.perp.x, cyl.perp.y, cyl.perp.z),
    Z_AXIS,
    new THREE.Vector3(cyl.axis.x, cyl.axis.y, cyl.axis.z),
  );
  return new THREE.Quaternion().setFromRotationMatrix(m);
}

/** Position in bank-local coordinates (x=lateral v, y=world z, z=along bank axis u). */
export function bankLocalPos(cyl: Pick<CylinderLayout, 'axis' | 'perp'>, x: number, y: number, z: number): THREE.Vector3 {
  return new THREE.Vector3(
    cyl.perp.x * x + cyl.axis.x * z,
    cyl.perp.y * x + cyl.axis.y * z,
    y,
  );
}

/** Rotation.z for a part whose local +Y must point along the bank axis u. */
export function bankRollDeg(cyl: Pick<CylinderLayout, 'axis'>): number {
  // Rz(β)·(0,1,0) = (−sinβ, cosβ) must equal (u.x, u.y)
  return (-Math.atan2(cyl.axis.x, cyl.axis.y) * 180) / Math.PI;
}