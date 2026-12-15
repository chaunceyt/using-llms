// Cross-plane V8 crankshaft: 5 main journals, 4 crank pins (each shared by one
// left + one right cylinder), 8 webs with counterweights, flywheel and pulley.
//
// The whole shaft lives in one group rotating about world Z; local pin
// directions are baked at angle φ (pinAngleDeg) so that world pin direction
// at crank angle θ is exactly θ + φ — matching core/kinematics.ts.

import * as THREE from 'three';
import { DEG, SPEC } from '../../core/spec.ts';
import type { MaterialRegistry } from '../materials.ts';

export interface CrankshaftParts {
  group: THREE.Group;
  update: (crankThetaDeg: number) => void;
}

const PAIR_Z = [-1.5, -0.5, 0.5, 1.5].map((k) => k * SPEC.cylinderPairSpacing); // -15.6 .. 15.6
// Throw pin phases (derived from firing order; see tests — 4 pins at 90°):
// throw0 (cyl 1/2): 135°, throw1 (3/4): 225°, throw2 (5/6): 45°, throw3 (7/8): 315°
const THROW_PHASES = [135, 225, 45, 315];

const MAIN_R = 2.35;
const PIN_R = 1.85;
const PIN_HALF_LEN = 3.0;
const WEB_T = 0.8; // web thickness (along Z)
const WEB_OFFSET = PIN_HALF_LEN + WEB_T / 2; // web center offset from pin center

export function buildCrankshaft(mats: MaterialRegistry): CrankshaftParts {
  const group = new THREE.Group();
  group.name = 'crankshaft';

  const cylZ = (r: number, len: number, seg = 22) => {
    const g = new THREE.CylinderGeometry(r, r, len, seg);
    g.rotateX(Math.PI / 2); // axis → Z
    return g;
  };

  // ----- main journals -----
  const mainGeo = cylZ(MAIN_R, 2.0);
  for (const zm of [-19.0, -9.6, 0, 9.6, 19.0]) {
    const m = new THREE.Mesh(mainGeo, mats.crankSteel);
    m.position.z = zm;
    m.castShadow = true;
    group.add(m);
  }

  // ----- webs with counterweights (shared geometry) -----
  // Web local frame: pin direction = +Y.
  const armGeo = new THREE.BoxGeometry(4.6, SPEC.crankRadius + 2.9, WEB_T);
  armGeo.translate(0, (SPEC.crankRadius + 2.9) / 2 - 1.5, 0); // spans y −1.5 .. r+1.4

  // counterweight: 144° sector centered on −Y (opposite the pin).
  // Radius stays below SPEC.bankBottom (6.0) so the sweep never cuts the
  // bank slabs at BDC.
  const cwShape = new THREE.Shape();
  const cwR = 5.9;
  const a0 = (270 - 72) * DEG;
  const a1 = (270 + 72) * DEG;
  cwShape.moveTo(0, 0);
  cwShape.lineTo(cwR * Math.cos(a0), cwR * Math.sin(a0));
  cwShape.absarc(0, 0, cwR, a0, a1, false);
  cwShape.lineTo(0, 0);
  const cwGeo = new THREE.ExtrudeGeometry(cwShape, { depth: WEB_T, bevelEnabled: false, curveSegments: 18 });
  cwGeo.translate(0, 0, -WEB_T / 2);

  const pinGeo = cylZ(PIN_R, PIN_HALF_LEN * 2, 20);

  for (let t = 0; t < 4; t++) {
    const phi = THROW_PHASES[t];
    const a = phi * DEG;
    const pz = PAIR_Z[t];

    for (const side of [-1, 1]) {
      const web = new THREE.Group();
      web.position.z = pz + side * WEB_OFFSET;
      web.rotation.z = a - Math.PI / 2; // local +Y → pin direction φ
      const arm = new THREE.Mesh(armGeo, mats.crankSteel);
      arm.castShadow = true;
      const cw = new THREE.Mesh(cwGeo, mats.crankSteel);
      cw.castShadow = true;
      web.add(arm, cw);
      group.add(web);
    }

    const pin = new THREE.Mesh(pinGeo, mats.crankSteel);
    pin.position.set(SPEC.crankRadius * Math.cos(a), SPEC.crankRadius * Math.sin(a), pz);
    pin.castShadow = true;
    group.add(pin);
  }

  // ----- front snout + rear journal/flange -----
  const snout = new THREE.Mesh(cylZ(1.7, 3.4), mats.crankSteel);
  snout.position.z = -21.6;
  group.add(snout);
  const rearJournal = new THREE.Mesh(cylZ(1.9, 2.6), mats.crankSteel);
  rearJournal.position.z = 21.0;
  group.add(rearJournal);
  const flange = new THREE.Mesh(cylZ(3.6, 0.8), mats.crankSteel);
  flange.position.z = 22.35;
  group.add(flange);

  // ----- flywheel (rear) -----
  const flywheel = new THREE.Group();
  flywheel.position.z = 23.1;
  const disc = new THREE.Mesh(cylZ(12.4, 1.3, 48), mats.flywheelSteel);
  disc.castShadow = true;
  const ringGear = new THREE.Mesh(new THREE.TorusGeometry(12.9, 0.42, 8, 72), mats.ringSteel);
  const friction = new THREE.Mesh(cylZ(10.6, 0.25, 48), mats.crankSteel);
  friction.position.z = 0.8;
  const boltGeo = cylZ(0.42, 0.5, 10);
  for (let i = 0; i < 8; i++) {
    const b = new THREE.Mesh(boltGeo, mats.ringSteel);
    const a = (i / 8) * Math.PI * 2;
    b.position.set(5.4 * Math.cos(a), 5.4 * Math.sin(a), 0.8);
    flywheel.add(b);
  }
  flywheel.add(disc, ringGear, friction);
  group.add(flywheel);

  // ----- crank pulley / damper (front) -----
  const pulley = new THREE.Group();
  pulley.position.z = -23.6;
  const pDisc = new THREE.Mesh(cylZ(6.3, 1.9, 36), mats.rubberBlack);
  pDisc.castShadow = true;
  const grooveGeo = new THREE.TorusGeometry(6.3, 0.16, 8, 44);
  const g1 = new THREE.Mesh(grooveGeo, mats.ringSteel);
  g1.position.z = -0.5;
  const g2 = new THREE.Mesh(grooveGeo, mats.ringSteel);
  g2.position.z = 0.5;
  const hub = new THREE.Mesh(cylZ(2.7, 1.4, 24), mats.crankSteel);
  hub.position.z = -0.9;
  pulley.add(pDisc, g1, g2, hub);
  group.add(pulley);

  const update = (crankThetaDeg: number) => {
    group.rotation.z = crankThetaDeg * DEG;
  };

  return { group, update };
}