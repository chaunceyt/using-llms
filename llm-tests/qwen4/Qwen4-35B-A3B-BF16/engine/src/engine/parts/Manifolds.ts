// Intake and exhaust manifolds.
//
// Intake: valley plenum + 8 tubular runners landing on the intake port
// flanges (bank-local x = ±6.35·inwardSign, u = 22.2) + front throttle body.
// Exhaust: 4-into-1 tubular headers per bank merging into vertical
// collectors with tailpipes.
//
// Runner/header curves are built in the XY plane at z = 0 and shared per
// bank; each mesh is translated to its cylinder's z — geometries stay shared.

import * as THREE from 'three';
import { CYLINDERS } from '../../core/spec.ts';
import type { MaterialRegistry } from '../materials.ts';

export interface ManifoldParts {
  group: THREE.Group;
  intake: THREE.Group;
  exhaustL: THREE.Group;
  exhaustR: THREE.Group;
}

const S2 = Math.SQRT1_2; // sin/cos 45°

export function buildManifolds(mats: MaterialRegistry): ManifoldParts {
  const group = new THREE.Group();
  group.name = 'manifolds';

  // ----- intake -----
  const intake = new THREE.Group();
  intake.name = 'intake-manifold';

  const plenum = new THREE.Mesh(new THREE.BoxGeometry(10, 6.5, 34), mats.intakeAluminum);
  plenum.position.set(0, 23.75, 0);
  plenum.castShadow = true;
  intake.add(plenum);

  // runner end point = bank-local (±7.0, z, 22.2) mapped to world XY
  const runnerGeos = {} as Record<'L' | 'R', THREE.TubeGeometry>;
  for (const bank of ['L', 'R'] as const) {
    const s = bank === 'R' ? 1 : -1;
    // world end = v·7.0 + u·22.2. Right bank: v=(−S2,S2), u=(S2,S2);
    // left bank: v=(−S2,−S2), u=(−S2,S2) with local x = −7.0 — both give
    // ex = s·S2·15.2, ey = +S2·29.2.
    const ex = s * S2 * (22.2 - 7.0);
    const ey = S2 * (22.2 + 7.0);
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(s * 4.2, 23.0, 0),
      new THREE.Vector3(s * 7.2, 22.3, 0),
      new THREE.Vector3(s * 9.4, 21.4, 0),
      new THREE.Vector3(ex, ey, 0),
    ]);
    runnerGeos[bank] = new THREE.TubeGeometry(curve, 24, 1.05, 10, false);
  }
  for (const c of CYLINDERS) {
    const runner = new THREE.Mesh(runnerGeos[c.bank], mats.intakeAluminum);
    runner.position.z = c.z;
    runner.castShadow = true;
    intake.add(runner);
  }

  const throttle = new THREE.Mesh(new THREE.CylinderGeometry(2.2, 2.2, 3.4, 20), mats.intakeAluminum);
  throttle.geometry.rotateX(Math.PI / 2);
  throttle.position.set(0, 23.75, -18.2);
  throttle.castShadow = true;
  const coupler = new THREE.Mesh(new THREE.CylinderGeometry(2.45, 2.45, 0.5, 20), mats.rubberBlack);
  coupler.geometry.rotateX(Math.PI / 2);
  coupler.position.set(0, 23.75, -17.0);
  intake.add(throttle, coupler);

  group.add(intake);

  // ----- exhaust: 4-into-1 headers per bank -----
  const exhaustL = new THREE.Group();
  exhaustL.name = 'exhaust-manifold-L';
  const exhaustR = new THREE.Group();
  exhaustR.name = 'exhaust-manifold-R';
  for (const bank of ['L', 'R'] as const) {
    const s = bank === 'R' ? 1 : -1;
    const exhaust = bank === 'R' ? exhaustR : exhaustL;
    for (const c of CYLINDERS.filter((c) => c.bank === bank)) {
      const zc = c.z;
      const curve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(s * 20.5, 10.9, zc),
        new THREE.Vector3(s * 22.2, 8.6, zc * 0.75 + 2.5),
        new THREE.Vector3(s * 22.3, 4.8, zc * 0.4 + 4.5),
        new THREE.Vector3(s * 21.7, 2.3, 6.8 + (zc - 6.8) * 0.15),
      ]);
      const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 28, 1.0, 10, false), mats.exhaustIron);
      tube.castShadow = true;
      exhaust.add(tube);
    }
    const collector = new THREE.Mesh(new THREE.CylinderGeometry(1.9, 1.9, 5.5, 18), mats.exhaustIron);
    collector.position.set(s * 21.6, 0, 6.8);
    collector.castShadow = true;
    const tail = new THREE.Mesh(new THREE.CylinderGeometry(1.55, 1.55, 7, 18), mats.exhaustIron);
    tail.position.set(s * 21.6, -6.0, 6.8);
    tail.castShadow = true;
    exhaust.add(collector, tail);
  }
  group.add(exhaustL, exhaustR);

  return { group, intake, exhaustL, exhaustR };
}