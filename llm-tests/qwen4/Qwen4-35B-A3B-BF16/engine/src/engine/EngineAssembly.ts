// EngineAssembly — composition root. Builds every part module into one scene
// graph and exposes a single update(state, dt) entry point. All mechanical
// motion is a pure function of the crank angle (core/kinematics.ts); the
// assembly only adds presentation layers on top: visibility toggles,
// exterior opacity / x-ray, cylinder focus, geometric section clipping, and
// the exploded view.
//
// Exploded view (offsets at t = 1, eased exponentially toward the target):
//   oil pan      −Y·20          crank          −Y·12 (hangs below the case)
//   piston + rod +u·26 (as one unit — their relative pose stays exact)
//   head         +u·27          valvetrain     +u·28 (valve heads stay in
//   valve cover  +u·35 total    (child of head, local +8)   the throat holes)
//   intake       +Y·18          exhaust L/R    ∓X·16
// The stack was checked for solid intersections: at +26u the rod big end only
// ever dips into the slab where it is laterally inside the bore hole.

import * as THREE from 'three';
import { CYLINDERS, SPEC } from '../core/spec.ts';
import {
  crankPinAtCylinderZ,
  pistonPinPosition,
  pistonState,
  type PistonState,
} from '../core/kinematics.ts';
import type { EngineState } from '../core/EngineState.ts';
import { bankRollDeg } from './orient.ts';
import { createMaterials, EXTERIOR_CHANNELS, type MaterialRegistry } from './materials.ts';
import { buildCrankshaft } from './parts/Crankshaft.ts';
import { buildPiston } from './parts/Piston.ts';
import { buildConnectingRod } from './parts/ConnectingRod.ts';
import { buildCylinderBlock } from './parts/CylinderBlock.ts';
import { buildCylinderHead } from './parts/CylinderHead.ts';
import { buildValvetrain } from './parts/Valvetrain.ts';
import { buildManifolds } from './parts/Manifolds.ts';
import { buildCombustionFX } from '../fx/CombustionFX.ts';

const DEG = Math.PI / 180;

export type VisibilityKey =
  | 'block'
  | 'heads'
  | 'pistons'
  | 'rods'
  | 'crank'
  | 'cams'
  | 'valves'
  | 'fx'
  | 'intake'
  | 'exhaust';

const EXPLATE_TAU = 0.35; // s
const XRAY_OPACITY = 0.16;

export class EngineAssembly {
  readonly root = new THREE.Group();
  readonly mats: MaterialRegistry = createMaterials();

  readonly visibility: Record<VisibilityKey, boolean> = {
    block: true,
    heads: true,
    pistons: true,
    rods: true,
    crank: true,
    cams: true,
    valves: true,
    fx: true,
    intake: true,
    exhaust: true,
  };

  private crank = buildCrankshaft(this.mats);
  private block = buildCylinderBlock(this.mats);
  private heads = [buildCylinderHead('L', this.mats), buildCylinderHead('R', this.mats)];
  private valvetrain = buildValvetrain(this.mats);
  private manifolds = buildManifolds(this.mats);
  private fx = buildCombustionFX(this.mats);
  private pistonGroups: THREE.Group[] = [];
  private rodGroups: THREE.Group[] = [];
  private pistonMats: THREE.MeshStandardMaterial[] = [];
  private rodMats: THREE.MeshStandardMaterial[] = [];

  private explodeT = 0;
  private explodeTarget = 0;
  private timeSec = 0;
  private sliderOpacity = 1;
  private xray = false;
  // keep z ≤ 0 → the cut face at z = 0 looks toward the default (+Z) camera,
  // slicing cleanly between the z = −2.8 and z = +2.8 cylinder pairs
  private sectionPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
  private clipMaterials: THREE.Material[] = [];
  private sectionOn = false;

  constructor() {
    this.root.name = 'engine';

    for (let i = 0; i < CYLINDERS.length; i++) {
      const piston = buildPiston(this.mats);
      const rod = buildConnectingRod(this.mats);
      this.pistonGroups.push(piston.group);
      this.rodGroups.push(rod.group);
      this.pistonMats.push(piston.material);
      this.rodMats.push(rod.material);
      this.root.add(piston.group, rod.group);
    }

    this.root.add(
      this.crank.group,
      this.block.group,
      this.heads[0].group,
      this.heads[1].group,
      this.valvetrain.group,
      this.manifolds.group,
      this.fx.group,
    );

    // collect every material once for section clipping
    const seen = new Set<THREE.Material>();
    this.root.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh && !(o as THREE.Points).isPoints) return;
      const m = mesh.material;
      if (Array.isArray(m)) m.forEach((x) => seen.add(x));
      else seen.add(m);
    });
    this.clipMaterials = [...seen];
  }

  // ------------------------------------------------------------------ update

  update(state: EngineState, dtSec: number): void {
    // ease the explode factor toward its target (exact return when settled)
    this.explodeT += (this.explodeTarget - this.explodeT) * (1 - Math.exp(-dtSec / EXPLATE_TAU));
    if (Math.abs(this.explodeTarget - this.explodeT) < 0.0015) this.explodeT = this.explodeTarget;
    const t = this.explodeT;

    const theta = state.crankAngleDeg;

    // exploded-view offsets
    this.block.oilPan.position.y = -20 * t;
    this.crank.group.position.y = -12 * t;
    this.manifolds.intake.position.y = 18 * t;
    this.manifolds.exhaustL.position.x = -16 * t;
    this.manifolds.exhaustR.position.x = 16 * t;
    for (let i = 0; i < 2; i++) {
      this.heads[i].group.position.z = 27 * t; // bank-local +u
      this.heads[i].cover.position.z = 8 * t; // child of head → 35 total
      this.valvetrain.bankGroups[i].position.z = 28 * t;
    }

    this.crank.update(theta);
    this.valvetrain.update(theta);

    const states: PistonState[] = [];
    for (let i = 0; i < CYLINDERS.length; i++) {
      const c = CYLINDERS[i];
      const st = pistonState(theta, c, SPEC.crankRadius, SPEC.rodLength);
      states.push(st);

      const p = pistonPinPosition(theta, c, SPEC.crankRadius, SPEC.rodLength);
      const q = crankPinAtCylinderZ(theta, c, SPEC.crankRadius);
      const lift = 26 * t; // piston + rod rise together along u

      this.pistonGroups[i].position.set(
        p.x + c.axis.x * lift,
        p.y + c.axis.y * lift,
        p.z,
      );
      this.pistonGroups[i].rotation.z = bankRollDeg(c) * DEG;

      this.rodGroups[i].position.set(
        q.x + c.axis.x * lift,
        q.y + c.axis.y * lift,
        q.z,
      );
      this.rodGroups[i].rotation.z = Math.atan2(p.y - q.y, p.x - q.x) - Math.PI / 2;
    }

    this.fx.setVisible(this.visibility.fx && t <= 0.02);
    this.fx.update(theta, this.timeSec, states);
    this.timeSec += dtSec;
  }

  setExploded(on: boolean): void {
    this.explodeTarget = on ? 1 : 0;
  }

  /** Current explode interpolation factor 0..1 (1 = fully exploded). */
  get explodeAmount(): number {
    return this.explodeT;
  }

  // ------------------------------------------------------------- inspection

  setVisibility(key: VisibilityKey, on: boolean): void {
    this.visibility[key] = on;
    switch (key) {
      case 'block':
        this.block.group.visible = on;
        break;
      case 'heads':
        this.heads[0].group.visible = on;
        this.heads[1].group.visible = on;
        break;
      case 'pistons':
        for (const g of this.pistonGroups) g.visible = on;
        break;
      case 'rods':
        for (const g of this.rodGroups) g.visible = on;
        break;
      case 'crank':
        this.crank.group.visible = on;
        break;
      case 'cams':
        for (const g of this.valvetrain.camGroups) g.visible = on;
        break;
      case 'valves':
        for (const r of this.valvetrain.rigs) {
          r.valve.visible = on;
          r.spring.visible = on;
          r.finger.visible = on;
          r.post.visible = on;
          r.pin.visible = on;
        }
        break;
      case 'fx':
        this.fx.setVisible(on && this.explodeT <= 0.02);
        break;
      case 'intake':
        this.manifolds.intake.visible = on;
        break;
      case 'exhaust':
        this.manifolds.exhaustL.visible = on;
        this.manifolds.exhaustR.visible = on;
        break;
    }
  }

  /** Exterior channels (block, pan, covers, manifolds, gaskets) opacity. */
  setExteriorOpacity(a: number): void {
    this.sliderOpacity = a;
    this.applyExteriorOpacity(this.xray ? XRAY_OPACITY : a);
  }

  setXray(on: boolean): void {
    this.xray = on;
    this.applyExteriorOpacity(on ? XRAY_OPACITY : this.sliderOpacity);
  }

  private applyExteriorOpacity(a: number): void {
    for (const ch of EXTERIOR_CHANNELS) {
      const m = this.mats[ch] as THREE.MeshStandardMaterial;
      m.transparent = a < 0.999;
      m.opacity = a;
      m.depthWrite = a > 0.6;
      m.needsUpdate = true;
    }
  }

  /** Highlight one cylinder (piston + rod); dim the rest. null = reset. */
  setFocus(id: number | null): void {
    for (let i = 0; i < CYLINDERS.length; i++) {
      const focused = id !== null && CYLINDERS[i].id === id;
      const dimmed = id !== null && !focused;
      for (const m of [this.pistonMats[i], this.rodMats[i]]) {
        m.emissive.setHex(focused ? 0x2f6fb2 : 0x000000);
        m.emissiveIntensity = focused ? 0.85 : 1;
        m.transparent = dimmed;
        m.opacity = dimmed ? 0.28 : 1;
        m.depthWrite = !dimmed;
        m.needsUpdate = true;
      }
    }
  }

  /** Geometric section: clip the z > 0 half away (cut face toward default camera). */
  setSection(on: boolean): void {
    this.sectionOn = on;
    for (const m of this.clipMaterials) {
      m.clippingPlanes = on ? [this.sectionPlane] : null;
      m.needsUpdate = true;
    }
  }

  get isSectioned(): boolean {
    return this.sectionOn;
  }
}