// Assembly-level integration tests: build the whole scene graph headlessly
// (no WebGL needed — three.js scene code runs fine in Node) and verify the
// wiring against the pure kinematics: rods stay on the crank pins at exact
// rod length, pistons sit on the kinematic pin positions, cams turn at exactly
// half crank speed, valves reach full lift at the cycle-angle peaks, and the
// exploded view returns to the exact assembled pose.

import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { EngineAssembly } from '../src/engine/EngineAssembly.ts';
import { EngineState } from '../src/core/EngineState.ts';
import { CYLINDERS, DEG, SPEC } from '../src/core/spec.ts';
import { crankPinAtCylinderZ, pistonPinPosition } from '../src/core/kinematics.ts';

const EPS = 1e-9;

function collect(root: THREE.Object3D, name: string): THREE.Object3D[] {
  const out: THREE.Object3D[] = [];
  root.traverse((o) => {
    if (o.name === name) out.push(o);
  });
  return out;
}

function settleExplode(asm: EngineAssembly, state: EngineState, frames = 300): void {
  for (let i = 0; i < frames; i++) asm.update(state, 1 / 60);
}

test('assembly: pistons and rods follow the exact kinematics at a fixed angle', () => {
  const state = new EngineState();
  const asm = new EngineAssembly();
  state.setManualAngle(123.4);
  asm.update(state, 1 / 60);

  const pistons = collect(asm.root, 'piston');
  const rods = collect(asm.root, 'connecting-rod');
  assert.equal(pistons.length, 8);
  assert.equal(rods.length, 8);

  for (let i = 0; i < 8; i++) {
    const c = CYLINDERS[i];
    const p = pistonPinPosition(state.crankAngleDeg, c, SPEC.crankRadius, SPEC.rodLength);
    const q = crankPinAtCylinderZ(state.crankAngleDeg, c, SPEC.crankRadius);

    assert.ok(pistons[i].position.distanceTo(new THREE.Vector3(p.x, p.y, p.z)) < EPS);
    assert.ok(rods[i].position.distanceTo(new THREE.Vector3(q.x, q.y, q.z)) < EPS);

    // rod local +Y must point from big end to small end (piston pin)
    const dir = new THREE.Vector3(0, 1, 0).applyAxisAngle(
      new THREE.Vector3(0, 0, 1),
      rods[i].rotation.z,
    );
    const want = new THREE.Vector3(p.x - q.x, p.y - q.y, 0).normalize();
    assert.ok(dir.distanceTo(want) < 1e-12, `rod ${c.id} orientation`);

    // rod length preserved exactly between the two placed ends
    const len = pistons[i].position.distanceTo(rods[i].position);
    assert.ok(Math.abs(len - SPEC.rodLength) < 1e-9, `rod ${c.id} length ${len}`);
  }
});

test('assembly: rod–pin distance stays exactly L across a full crank revolution', () => {
  const state = new EngineState();
  const asm = new EngineAssembly();
  for (let step = 0; step <= 72; step++) {
    state.setManualAngle(step * 10);
    asm.update(state, 1 / 60);
    const rods = collect(asm.root, 'connecting-rod');
    const pistons = collect(asm.root, 'piston');
    for (let i = 0; i < 8; i++) {
      const d = pistons[i].position.distanceTo(rods[i].position);
      assert.ok(Math.abs(d - SPEC.rodLength) < 1e-9, `θ=${step * 10} cyl ${i}: ${d}`);
    }
  }
});

test('assembly: camshafts rotate at exactly half crank speed', () => {
  const state = new EngineState();
  const asm = new EngineAssembly();
  state.setManualAngle(300);
  asm.update(state, 1 / 60);
  const cams = [...collect(asm.root, 'camshaft-L'), ...collect(asm.root, 'camshaft-R')];
  assert.equal(cams.length, 2);
  for (const cam of cams) {
    assert.ok(Math.abs(cam.rotation.y - 150 * DEG) < 1e-12);
  }
});

test('assembly: valves reach full lift at their cycle-angle peaks', () => {
  const state = new EngineState();
  const asm = new EngineAssembly();

  // cylinder 1 fires at γ=0 → intake peak (γ=450) at θ=450, exhaust peak (γ=270) at θ=270
  state.setManualAngle(450);
  asm.update(state, 1 / 60);
  const vIn = collect(asm.root, 'valve-1-I')[0];
  assert.ok(Math.abs(vIn.position.z + SPEC.maxValveLift) < 1e-12, 'intake peak lift');

  state.setManualAngle(270);
  asm.update(state, 1 / 60);
  const vEx = collect(asm.root, 'valve-1-E')[0];
  assert.ok(Math.abs(vEx.position.z + SPEC.maxValveLift) < 1e-12, 'exhaust peak lift');

  // mid-stroke: no lift
  state.setManualAngle(90);
  asm.update(state, 1 / 60);
  assert.ok(Math.abs(collect(asm.root, 'valve-1-I')[0].position.z) < EPS);
  assert.ok(Math.abs(collect(asm.root, 'valve-1-E')[0].position.z) < EPS);
});

test('assembly: exploded view separates parts and returns to the exact pose', () => {
  const state = new EngineState();
  const asm = new EngineAssembly();
  state.setManualAngle(45);

  asm.setExploded(true);
  settleExplode(asm, state);
  assert.equal(asm.explodeAmount, 1);

  const pan = collect(asm.root, 'oil-pan')[0];
  const crank = collect(asm.root, 'crankshaft')[0];
  const intake = collect(asm.root, 'intake-manifold')[0];
  const exR = collect(asm.root, 'exhaust-manifold-R')[0];
  const headL = collect(asm.root, 'head-L')[0];
  const coverL = collect(asm.root, 'valve-cover-L')[0];
  const vtL = collect(asm.root, 'valvetrain-L')[0];
  assert.equal(pan.position.y, -20);
  assert.equal(crank.position.y, -12);
  assert.equal(intake.position.y, 18);
  assert.equal(exR.position.x, 16);
  assert.equal(headL.position.z, 27); // bank-local +u
  assert.equal(coverL.position.z, 8); // + head → 35 total
  assert.equal(vtL.position.z, 28);

  // combustion FX must be hidden while exploded
  const fx = collect(asm.root, 'combustion-fx')[0];
  let anyVisible = false;
  fx.traverse((o) => {
    if ((o as THREE.Mesh).isMesh || (o as THREE.Points).isPoints) anyVisible ||= o.visible;
  });
  assert.equal(anyVisible, false, 'FX hidden when exploded');

  asm.setExploded(false);
  settleExplode(asm, state);
  assert.equal(asm.explodeAmount, 0);
  // exact return: every offset back to zero (−0 accepted, geometry identical)
  assert.ok(Math.abs(pan.position.y) < EPS);
  assert.ok(Math.abs(crank.position.y) < EPS);
  assert.ok(Math.abs(intake.position.y) < EPS);
  assert.ok(Math.abs(exR.position.x) < EPS);
  assert.ok(Math.abs(headL.position.z) < EPS);
  assert.ok(Math.abs(coverL.position.z) < EPS);
  assert.ok(Math.abs(vtL.position.z) < EPS);

  // pistons back on the exact kinematic positions
  const pistons = collect(asm.root, 'piston');
  const p = pistonPinPosition(state.crankAngleDeg, CYLINDERS[0], SPEC.crankRadius, SPEC.rodLength);
  assert.ok(pistons[0].position.distanceTo(new THREE.Vector3(p.x, p.y, p.z)) < EPS);
});

test('assembly: inspection modes (section, x-ray, opacity, focus) apply and revert', () => {
  const state = new EngineState();
  const asm = new EngineAssembly();
  asm.update(state, 1 / 60);

  asm.setSection(true);
  assert.ok(asm.mats.blockAluminum.clippingPlanes?.length === 1);
  asm.setSection(false);
  assert.equal(asm.mats.blockAluminum.clippingPlanes, null);

  asm.setXray(true);
  assert.ok(Math.abs((asm.mats.blockAluminum as THREE.MeshStandardMaterial).opacity - 0.16) < EPS);
  asm.setXray(false);
  assert.equal((asm.mats.blockAluminum as THREE.MeshStandardMaterial).opacity, 1);

  asm.setExteriorOpacity(0.5);
  const pan = asm.mats.castAluminum as THREE.MeshStandardMaterial;
  assert.equal(pan.opacity, 0.5);
  assert.equal(pan.transparent, true);
  asm.setExteriorOpacity(1);
  assert.equal(pan.transparent, false);

  // focus cylinder 3 → its piston material highlights, others dim
  const internals = asm as unknown as {
    pistonMats: THREE.MeshStandardMaterial[];
  };
  asm.setFocus(3);
  assert.notEqual(internals.pistonMats[2].emissive.getHex(), 0x000000);
  assert.ok(internals.pistonMats[0].transparent && internals.pistonMats[0].opacity < 0.5);
  asm.setFocus(null);
  assert.equal(internals.pistonMats[2].emissive.getHex(), 0x000000);
  assert.equal(internals.pistonMats[0].transparent, false);
});

test('assembly: visibility toggles hide/show their subtrees', () => {
  const asm = new EngineAssembly();
  asm.setVisibility('crank', false);
  assert.equal(collect(asm.root, 'crankshaft')[0].visible, false);
  asm.setVisibility('cams', false);
  for (const cam of [...collect(asm.root, 'camshaft-L'), ...collect(asm.root, 'camshaft-R')]) {
    assert.equal(cam.visible, false);
  }
  asm.setVisibility('valves', false);
  for (const v of collect(asm.root, 'valve-1-I')) assert.equal(v.visible, false);
  asm.setVisibility('crank', true);
  asm.setVisibility('cams', true);
  asm.setVisibility('valves', true);
  assert.equal(collect(asm.root, 'crankshaft')[0].visible, true);
});