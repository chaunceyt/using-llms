// SOHC finger-follower valvetrain — one camshaft per bank (exactly half crank
// speed), two valves per cylinder (16 total), each with spring, retainer,
// pivot post and finger follower. Every motion is a pure function of θ:
//
//   cam rotation    = θ/2                                    (half crank speed)
//   lobe phase ψ    = 90° − (FiringAngle + peakγ)/2          (nose aims at the
//                                                             shoe at peak lift)
//   valve lift      = liftFraction(γ) · 0.85                 (Hann window, ±125° crank)
//   finger rotation = −inwardSign · (0.85 / lever) · liftFraction
//   spring length   = 1.35 − lift                            (compresses with valve)
//
// The lobe profile uses the same Hann shape as the lift window (±62.5° cam =
// ±125° crank), so the shoe stays in contact with the lobe flank at every
// angle — the cam visually "drives" the valve exactly.
//
// Bank-local frame (x = lateral v, y = crank axis, z = bank axis u):
//   head top 24.4 · spring 24.5..25.85 · stem top 26.1
//   finger beam 26.3..26.7 · cam shoe top 26.95 (= 27.9 − lobe base 0.95)
//   cam axis 27.9 · intake lobe tip radius 2.457 (reaches 30.36 < 30.6 cover)
//
// Intake/exhaust valves are staggered ±1.3 along the crank axis so both
// fingers of a cylinder can reach the single central camshaft without
// colliding. Fingers pivot on posts at x = 4.7·s (valley side); the cam
// contacts each finger 4.7 from its pivot, the valve 2.65 (intake) / 6.75
// (exhaust) — giving lever ratios 0.564 / 0.393 and lobe noses 1.507 / 0.592.

import * as THREE from 'three';
import { CYLINDERS, SPEC, mod360, mod720, type CylinderLayout } from '../../core/spec.ts';
import { DEG, cycleAngle, valveLiftFractions } from '../../core/kinematics.ts';
import { bankQuaternion } from '../orient.ts';
import type { MaterialRegistry } from '../materials.ts';

const CAM_Z = SPEC.camAxisHeight; // 27.9
const PIVOT_X = 4.7; // pivot posts sit on the valley side of each bank
const VALVE_X = SPEC.valveLateralOffset; // 2.05
const Y_STAGGER = 1.3; // intake −1.3, exhaust +1.3 along the crank axis
const LIFT = SPEC.maxValveLift; // 0.85
const LOBE_BASE = 0.95;
const LOBE_HALF_WIN = 62.5; // cam degrees; matches the 250°-crank lift window
const SPRING_BASE = 24.5;
const SPRING_LEN = 1.35;
const LEVER_IN = PIVOT_X - VALVE_X; // 2.65
const LEVER_EX = PIVOT_X + VALVE_X; // 6.75
const NOSE_IN = (LIFT * PIVOT_X) / LEVER_IN; // 1.5066
const NOSE_EX = (LIFT * PIVOT_X) / LEVER_EX; // 0.5920

/** Cam lobe: Hann-matched egg profile, nose along +X, extruded along +Y. */
function lobeGeometry(noseH: number): THREE.ExtrudeGeometry {
  const shape = new THREE.Shape();
  const N = 120;
  for (let i = 0; i <= N; i++) {
    const b = -Math.PI + (2 * Math.PI * i) / N;
    const deg = Math.abs(b / DEG);
    const h = deg <= LOBE_HALF_WIN ? 0.5 * (1 + Math.cos((Math.PI * deg) / LOBE_HALF_WIN)) : 0;
    const r = LOBE_BASE + noseH * h;
    const x = r * Math.cos(b);
    const y = r * Math.sin(b);
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  }
  const geo = new THREE.ExtrudeGeometry(shape, { depth: 1.0, bevelEnabled: false });
  geo.rotateX(-Math.PI / 2); // extrusion → +Y (cam axis), nose stays +X
  geo.translate(0, -0.5, 0);
  return geo;
}

function springGeometry(): THREE.TubeGeometry {
  const turns = 4.5;
  const pts: THREE.Vector3[] = [];
  const N = 64;
  for (let i = 0; i <= N; i++) {
    const t = (i / N) * turns * Math.PI * 2;
    pts.push(new THREE.Vector3(0.8 * Math.cos(t), 0.8 * Math.sin(t), (SPRING_LEN * i) / N));
  }
  return new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), N, 0.15, 6, false);
}

export interface ValveRig {
  cyl: CylinderLayout;
  side: 1 | -1; // +1 intake, −1 exhaust
  s: number; // bank inward sign (R +1, L −1)
  lever: number; // pivot → valve-shoe distance
  valve: THREE.Group;
  spring: THREE.Mesh;
  finger: THREE.Group;
  post: THREE.Mesh;
  pin: THREE.Mesh;
}

export interface ValvetrainParts {
  group: THREE.Group;
  update: (crankThetaDeg: number) => void;
  camGroups: THREE.Group[];
  bankGroups: THREE.Group[];
  rigs: ValveRig[];
}

export function buildValvetrain(mats: MaterialRegistry): ValvetrainParts {
  const group = new THREE.Group();
  group.name = 'valvetrain';

  // ----- shared geometries -----
  const lobeIntake = lobeGeometry(NOSE_IN);
  const lobeExhaust = lobeGeometry(NOSE_EX);
  const springGeo = springGeometry();
  const journalGeo = new THREE.CylinderGeometry(0.75, 0.75, 43.4, 16);
  const sprocketGeo = new THREE.CylinderGeometry(4.6, 4.6, 0.7, 28);
  const stemGeo = new THREE.CylinderGeometry(SPEC.valveStemRadius, SPEC.valveStemRadius, 5.1, 10);
  stemGeo.rotateX(Math.PI / 2);
  const headGeo = new THREE.CylinderGeometry(SPEC.valveHeadRadius, 1.25, 0.55, 20);
  headGeo.rotateX(Math.PI / 2);
  const retainerGeo = new THREE.CylinderGeometry(0.9, 0.9, 0.18, 14);
  retainerGeo.rotateX(Math.PI / 2);
  const postGeo = new THREE.CylinderGeometry(0.42, 0.42, 1.88, 12);
  postGeo.rotateX(Math.PI / 2);
  const pinGeo = new THREE.CylinderGeometry(0.2, 0.2, 1.3, 10);
  const shoeGeo = new THREE.BoxGeometry(0.9, 1.0, 0.25);
  const valveShoeGeo = new THREE.BoxGeometry(0.7, 0.9, 0.2);
  const beamInGeo = new THREE.BoxGeometry(LEVER_IN + 2.15, 1.0, 0.4); // 4.8
  const beamExGeo = new THREE.BoxGeometry(LEVER_EX + 0.15, 1.0, 0.4); // 6.9

  const camGroups: THREE.Group[] = [];
  const bankGroups: THREE.Group[] = [];
  const rigs: ValveRig[] = [];

  for (const bank of ['L', 'R'] as const) {
    const rep = CYLINDERS.find((c) => c.bank === bank)!;
    const s = bank === 'R' ? 1 : -1;

    const bankG = new THREE.Group();
    bankG.name = `valvetrain-${bank}`;
    bankG.quaternion.copy(bankQuaternion(rep));

    // ----- camshaft (child rotation.y = θ/2) -----
    const cam = new THREE.Group();
    cam.name = `camshaft-${bank}`;
    cam.position.set(0, 0, CAM_Z);
    cam.add(new THREE.Mesh(journalGeo, mats.camSteel));
    const sprocket = new THREE.Mesh(sprocketGeo, mats.camSteel);
    sprocket.position.y = -22.6;
    cam.add(sprocket);

    for (const c of CYLINDERS.filter((c) => c.bank === bank)) {
      for (const side of [1, -1] as const) {
        const yV = c.z - side * Y_STAGGER;
        const xV = side * VALVE_X * s;
        const lever = side === 1 ? LEVER_IN : LEVER_EX;
        const peak = side === 1 ? 450 : 270;
        // nose points at the shoe (−Z) when cam angle = 90° at peak lift
        const psi = mod360(90 - (c.firingAngleDeg + peak) / 2);

        const lobeHolder = new THREE.Group();
        lobeHolder.position.set(0, yV, 0);
        lobeHolder.rotation.y = psi * DEG;
        const lobe = new THREE.Mesh(side === 1 ? lobeIntake : lobeExhaust, mats.camSteel);
        lobe.castShadow = true;
        lobeHolder.add(lobe);
        cam.add(lobeHolder);

        // ----- valve (slides along −Z by lift) -----
        const valve = new THREE.Group();
        valve.name = `valve-${c.id}-${side === 1 ? 'I' : 'E'}`;
        valve.position.set(xV, yV, 0);
        const stemMat = side === 1 ? mats.valveSteel : mats.exhaustValveSteel;
        const stem = new THREE.Mesh(stemGeo, stemMat);
        stem.position.z = 23.55; // 21.0 .. 26.1
        const headDisc = new THREE.Mesh(headGeo, stemMat);
        headDisc.position.z = 20.78; // seats in the throat (20.4 .. 21.06)
        const retainer = new THREE.Mesh(retainerGeo, mats.ringSteel);
        retainer.position.z = 25.94;
        valve.add(stem, headDisc, retainer);

        // ----- spring (compresses by scaling Z from its base) -----
        const spring = new THREE.Mesh(springGeo, mats.springSteel);
        spring.position.set(xV, yV, SPRING_BASE);

        // ----- finger follower (rotates about the pivot post) -----
        const finger = new THREE.Group();
        finger.position.set(s * PIVOT_X, yV, 26.5);
        const beamLen = side === 1 ? LEVER_IN + 2.15 : LEVER_EX + 0.15;
        const beam = new THREE.Mesh(side === 1 ? beamInGeo : beamExGeo, mats.rodSteel);
        beam.position.set(-s * (0.1 + beamLen / 2), 0, 0);
        beam.castShadow = true;
        const camShoe = new THREE.Mesh(shoeGeo, mats.bearingBronze);
        camShoe.position.set(-s * PIVOT_X, 0, 0.325); // top at 26.95 = lobe base circle
        const valveShoe = new THREE.Mesh(valveShoeGeo, mats.bearingBronze);
        valveShoe.position.set(-s * lever, 0, -0.3); // bottom at 26.1 = stem top
        finger.add(beam, camShoe, valveShoe);

        const post = new THREE.Mesh(postGeo, mats.castAluminum);
        post.position.set(s * PIVOT_X, yV, 25.34);
        const pin = new THREE.Mesh(pinGeo, mats.ringSteel);
        pin.position.set(s * PIVOT_X, yV, 26.5);

        bankG.add(valve, spring, finger, post, pin);
        rigs.push({ cyl: c, side, s, lever, valve, spring, finger, post, pin });
      }
    }

    bankG.add(cam);
    camGroups.push(cam);
    bankGroups.push(bankG);
    group.add(bankG);
  }

  const update = (crankThetaDeg: number) => {
    const cyc = mod720(crankThetaDeg);
    const camRot = (crankThetaDeg / 2) * DEG;
    for (const cam of camGroups) cam.rotation.y = camRot;
    for (const r of rigs) {
      const f = valveLiftFractions(cycleAngle(r.cyl, cyc))[r.side === 1 ? 'intake' : 'exhaust'];
      const lift = f * LIFT;
      r.valve.position.z = -lift;
      r.spring.scale.z = (SPRING_LEN - lift) / SPRING_LEN;
      r.finger.rotation.y = -r.s * (LIFT / r.lever) * f;
    }
  };

  return { group, update, camGroups, bankGroups, rigs };
}