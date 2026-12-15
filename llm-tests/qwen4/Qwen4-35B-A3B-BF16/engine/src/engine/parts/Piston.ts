// Piston: crown, ring belt with three rings, skirt, and wrist pin.
// Local frame: origin at the wrist-pin center, +Y points outward along the
// cylinder (bank) axis, pin axis along local Z (parallel to the crank axis).
// The assembly positions the group at the kinematically exact pin location.

import * as THREE from 'three';
import { SPEC } from '../../core/spec.ts';
import type { MaterialRegistry } from '../materials.ts';

export interface PistonParts {
  group: THREE.Group;
  /** Per-piston material clone (for cylinder-focus highlighting). */
  material: THREE.MeshStandardMaterial;
}

export function buildPiston(mats: MaterialRegistry): PistonParts {
  const group = new THREE.Group();
  group.name = 'piston';

  const material = mats.pistonAluminum.clone() as THREE.MeshStandardMaterial;

  const rBore = SPEC.boreRadius - 0.06; // running clearance
  const rSkirt = SPEC.boreRadius - 0.11;

  // Crown (top land) — top surface at +compressionHeight
  const crown = new THREE.Mesh(new THREE.CylinderGeometry(rBore, rBore, 1.1, 30), material);
  crown.position.y = SPEC.pistonCompressionHeight - 0.55;
  crown.castShadow = true;

  // Ring belt
  const belt = new THREE.Mesh(new THREE.CylinderGeometry(rSkirt, rSkirt, 1.25, 30), material);
  belt.position.y = 0.87;
  belt.castShadow = true;

  // Three rings (compression ×2 + oil ring), slight protrusion past the belt
  const ringGeo = new THREE.TorusGeometry(SPEC.boreRadius - 0.19, 0.17, 8, 34);
  ringGeo.rotateX(Math.PI / 2); // torus plane ⊥ Y
  for (const y of [0.5, 0.92, 1.34]) {
    const ring = new THREE.Mesh(ringGeo, mats.ringSteel);
    ring.position.y = y;
    group.add(ring);
  }

  // Skirt
  const skirt = new THREE.Mesh(new THREE.CylinderGeometry(rSkirt, rSkirt * 0.985, 3.7, 30), material);
  skirt.position.y = -1.55;
  skirt.castShadow = true;

  // Wrist pin (axis along local Z = crank axis direction)
  const pinGeo = new THREE.CylinderGeometry(SPEC.pistonPinRadius, SPEC.pistonPinRadius, 5.4, 16);
  pinGeo.rotateX(Math.PI / 2);
  const pin = new THREE.Mesh(pinGeo, mats.crankSteel);
  pin.castShadow = true;

  // Pin bosses
  const bossGeo = new THREE.CylinderGeometry(1.35, 1.35, 0.9, 14);
  bossGeo.rotateX(Math.PI / 2);
  for (const x of [-2.35, 2.35]) {
    const boss = new THREE.Mesh(bossGeo, material);
    boss.position.set(x, 0, 0);
    group.add(boss);
  }

  group.add(crown, belt, skirt, pin);
  return { group, material };
}