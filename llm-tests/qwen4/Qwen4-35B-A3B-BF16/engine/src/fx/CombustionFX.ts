// Four-stroke cycle visualization: per-cylinder combustion glow (additive
// orange), compression glow (amber), and particle streams — blue intake
// charges drawn in through the runner, gray exhaust pushed out toward the
// header. Everything is a pure function of crank angle (plus wall time for
// particle drift), so pausing freezes the effects exactly.
//
// Chamber anchor: midpoint between the piston crown (s + compressionHeight)
// and the deck, along the bank axis — the glow tracks the flame front down
// the bore during the power stroke.

import * as THREE from 'three';
import { CYLINDERS, mod720 } from '../core/spec.ts';
import {
  combustionIntensity,
  compressionGlow,
  cycleAngle,
  strokeOf,
  type PistonState,
} from '../core/kinematics.ts';
import type { MaterialRegistry } from '../engine/materials.ts';

const S2 = Math.SQRT1_2;
const N_PARTICLES = 22;
const PARTICLE_SPEED = 0.9; // path traversals per second

interface Stream {
  points: THREE.Points;
  material: THREE.PointsMaterial;
  geometry: THREE.BufferGeometry;
  positions: Float32Array;
  jitter: Float32Array;
}

export interface CombustionFXParts {
  group: THREE.Group;
  /** states[i] is the PistonState of CYLINDERS[i] at this crank angle. */
  update: (crankThetaDeg: number, timeSec: number, states: PistonState[]) => void;
  setVisible: (v: boolean) => void;
}

function makeStream(color: number, additive: boolean): Stream {
  const geometry = new THREE.BufferGeometry();
  const positions = new Float32Array(N_PARTICLES * 3);
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const material = new THREE.PointsMaterial({
    color,
    size: 0.62,
    transparent: true,
    opacity: 0,
    depthWrite: false,
    blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
    sizeAttenuation: true,
  });
  const points = new THREE.Points(geometry, material);
  points.frustumCulled = false;
  points.visible = false;
  const jitter = new Float32Array(N_PARTICLES * 3);
  for (let j = 0; j < jitter.length; j++) jitter[j] = Math.random() - 0.5;
  return { points, material, geometry, positions, jitter };
}

export function buildCombustionFX(mats: MaterialRegistry): CombustionFXParts {
  const group = new THREE.Group();
  group.name = 'combustion-fx';

  // ----- per-cylinder glow (own material clone → independent opacity) -----
  const glowGeo = new THREE.IcosahedronGeometry(1, 1);
  const glows: { mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial }[] = [];

  // ----- per-cylinder particle streams + fixed path anchors -----
  const streamsIn: Stream[] = [];
  const streamsEx: Stream[] = [];
  const inAnchors: THREE.Vector3[] = []; // runner mouth (world)
  const exAnchors: THREE.Vector3[] = []; // header primary inlet (world)

  for (const c of CYLINDERS) {
    const mat = mats.flame.clone() as THREE.MeshBasicMaterial;
    const mesh = new THREE.Mesh(glowGeo, mat);
    mesh.visible = false;
    group.add(mesh);
    glows.push({ mesh, mat });

    const s = c.bank === 'R' ? 1 : -1;
    // intake flange bank-local (s·6.35, c.z, 22.2) → world via (v, ẑ, u);
    // use 7.0 so the stream starts just inside the runner mouth.
    inAnchors.push(new THREE.Vector3(s * S2 * (22.2 - 7.0), S2 * (22.2 + 7.0), c.z));
    exAnchors.push(new THREE.Vector3(s * 20.5, 10.9, c.z));

    const si = makeStream(0x3b82f6, true);
    const se = makeStream(0x9ca3af, false);
    group.add(si.points, se.points);
    streamsIn.push(si);
    streamsEx.push(se);
  }

  let fxVisible = true;
  const setVisible = (v: boolean) => {
    fxVisible = v;
  };

  const chamber = new THREE.Vector3();

  function updateStream(
    stream: Stream,
    from: THREE.Vector3,
    to: THREE.Vector3,
    timeSec: number,
    opacity: number,
  ) {
    if (opacity <= 0.012) {
      stream.points.visible = false;
      return;
    }
    stream.points.visible = true;
    stream.material.opacity = opacity;
    const p = stream.positions;
    for (let j = 0; j < N_PARTICLES; j++) {
      const t = (j / N_PARTICLES + timeSec * PARTICLE_SPEED) % 1;
      const taper = Math.sin(Math.PI * t);
      p[j * 3] = from.x + (to.x - from.x) * t + stream.jitter[j * 3] * taper * 1.1;
      p[j * 3 + 1] = from.y + (to.y - from.y) * t + stream.jitter[j * 3 + 1] * taper * 1.1;
      p[j * 3 + 2] = from.z + (to.z - from.z) * t + stream.jitter[j * 3 + 2] * taper * 1.7;
    }
    (stream.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
  }

  const update = (crankThetaDeg: number, timeSec: number, states: PistonState[]) => {
    const cyc = mod720(crankThetaDeg);
    for (let i = 0; i < CYLINDERS.length; i++) {
      const c = CYLINDERS[i];
      const g = cycleAngle(c, cyc);
      const st = strokeOf(g);

      // chamber anchor: midpoint of crown top and deck, along the bank axis
      const h = (states[i].s + 22.8) / 2;
      chamber.set(c.axis.x * h, c.axis.y * h, c.z);

      // glow
      const comb = combustionIntensity(g);
      const comp = compressionGlow(g);
      const op = Math.max(comb * 0.9, comp * 0.5);
      const glow = glows[i];
      if (fxVisible && op > 0.012) {
        glow.mesh.visible = true;
        glow.mesh.position.copy(chamber);
        const sc = 1.55 + 2.5 * comb;
        glow.mesh.scale.set(sc, sc, sc);
        glow.mat.opacity = op;
        glow.mat.color.setHex(comb > 0.04 ? 0xff5a1e : 0xffc46b);
      } else {
        glow.mesh.visible = false;
      }

      // particle streams (stroke-gated, fades in/out across the stroke)
      const inOp = fxVisible && st === 'intake' ? Math.sin((Math.PI * (g - 360)) / 180) * 0.85 : 0;
      const exOp = fxVisible && st === 'exhaust' ? Math.sin((Math.PI * (g - 180)) / 180) * 0.85 : 0;
      updateStream(streamsIn[i], inAnchors[i], chamber, timeSec, inOp);
      updateStream(streamsEx[i], chamber, exAnchors[i], timeSec, exOp);
    }
  };

  return { group, update, setVisible };
}