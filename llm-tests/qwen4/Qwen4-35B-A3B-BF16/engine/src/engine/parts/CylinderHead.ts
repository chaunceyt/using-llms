// Cylinder head + valve cover for one bank, built in the bank-local frame
// (x = lateral v, y = world Z, z = along bank axis u; group carries the
// bankQuaternion so children use plain local coordinates).
//
//   gasket   u 20.2 .. 20.4   (deck face, throat holes)
//   head     u 20.4 .. 24.4   (throat holes r 4.05 keep the valvetrain visible)
//   cover    u 24.4 .. 28.8   (hollow: top plate + side/end walls + ribs)
//
// Port flanges sit on the head sides at u = 22.2: intake on the valley side,
// exhaust on the outer side — manifolds attach there.

import * as THREE from 'three';
import { CYLINDERS, SPEC, type CylinderLayout } from '../../core/spec.ts';
import { bankQuaternion } from '../orient.ts';
import type { MaterialRegistry } from '../materials.ts';
import type { Bank } from '../../core/spec.ts';

const SLAB_W = 11.6;
const SLAB_L = 43.4;
const CORNER_R = 1.0;
const THROAT_R = 4.05;
const GASKET_HOLE_R = 4.2;

function roundedRect(w: number, h: number, r: number): THREE.Shape {
  const s = new THREE.Shape();
  const x = w / 2;
  const y = h / 2;
  s.moveTo(-x + r, -y);
  s.lineTo(x - r, -y);
  s.quadraticCurveTo(x, -y, x, -y + r);
  s.lineTo(x, y - r);
  s.quadraticCurveTo(x, y, x - r, y);
  s.lineTo(-x + r, y);
  s.quadraticCurveTo(-x, y, -x, y - r);
  s.lineTo(-x, -y + r);
  s.quadraticCurveTo(-x, -y, -x + r, -y);
  return s;
}

function holedSlab(w: number, holeR: number, boreZ: number[], depth: number): THREE.ExtrudeGeometry {
  const shape = roundedRect(w, SLAB_L, CORNER_R);
  for (const z of boreZ) {
    const hole = new THREE.Path();
    hole.absarc(0, z, holeR, 0, Math.PI * 2, true);
    shape.holes.push(hole);
  }
  return new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, curveSegments: 18 });
}

export interface CylinderHeadParts {
  group: THREE.Group; // everything for this bank
  cover: THREE.Group; // valve cover only (for explode / separate handling)
}

export function buildCylinderHead(bank: Bank, mats: MaterialRegistry): CylinderHeadParts {
  const rep = CYLINDERS.find((c) => c.bank === bank)!;
  const cyls: CylinderLayout[] = CYLINDERS.filter((c) => c.bank === bank);
  const inwardSign = bank === 'R' ? 1 : -1; // intake side is +inwardSign·v

  const group = new THREE.Group();
  group.name = `head-${bank}`;
  group.quaternion.copy(bankQuaternion(rep));

  // ----- head gasket -----
  const gasket = new THREE.Mesh(holedSlab(11.8, GASKET_HOLE_R, cyls.map((c) => c.z), 0.2), mats.gasketDark);
  gasket.position.z = SPEC.deckHeight; // 20.2

  // ----- head slab -----
  const head = new THREE.Mesh(holedSlab(SLAB_W, THROAT_R, cyls.map((c) => c.z), SPEC.headTop - 20.4), mats.blockAluminum);
  head.position.z = 20.4;
  head.castShadow = true;
  head.receiveShadow = true;

  // ----- port flanges (intake inward, exhaust outward) -----
  const flangeGeo = new THREE.BoxGeometry(1.5, 3.4, 3.0);
  const intakeFlanges: THREE.Mesh[] = [];
  const exhaustFlanges: THREE.Mesh[] = [];
  for (const c of cyls) {
    const fi = new THREE.Mesh(flangeGeo, mats.intakeAluminum);
    fi.position.set(inwardSign * 6.35, c.z, 22.2);
    fi.castShadow = true;
    const fe = new THREE.Mesh(flangeGeo, mats.exhaustIron);
    fe.position.set(-inwardSign * 6.35, c.z, 22.2);
    fe.castShadow = true;
    intakeFlanges.push(fi);
    exhaustFlanges.push(fe);
  }

  group.add(gasket, head, ...intakeFlanges, ...exhaustFlanges);

  // ----- hollow valve cover -----
  const cover = new THREE.Group();
  cover.name = `valve-cover-${bank}`;
  const coverH = SPEC.coverTop - SPEC.headTop; // 4.4
  const coverMid = (SPEC.headTop + SPEC.coverTop) / 2; // 26.6

  const top = new THREE.Mesh(new THREE.BoxGeometry(9.8, 41.8, 0.4), mats.coverPaint);
  top.position.set(0, 0, SPEC.coverTop - 0.2);
  top.castShadow = true;
  const sideGeo = new THREE.BoxGeometry(0.4, 41.8, coverH);
  const s1 = new THREE.Mesh(sideGeo, mats.coverPaint);
  s1.position.set(4.7, 0, coverMid);
  const s2 = new THREE.Mesh(sideGeo, mats.coverPaint);
  s2.position.set(-4.7, 0, coverMid);
  const endGeo = new THREE.BoxGeometry(9.8, 0.4, coverH);
  const e1 = new THREE.Mesh(endGeo, mats.coverPaint);
  e1.position.set(0, 20.7, coverMid);
  const e2 = new THREE.Mesh(endGeo, mats.coverPaint);
  e2.position.set(0, -20.7, coverMid);
  s1.castShadow = s2.castShadow = e1.castShadow = e2.castShadow = true;

  const ribGeo = new THREE.BoxGeometry(0.55, 30, 0.45);
  for (const rx of [-2.8, 0, 2.8]) {
    const rib = new THREE.Mesh(ribGeo, mats.coverPaint);
    rib.position.set(rx, 3, SPEC.coverTop + 0.2);
    cover.add(rib);
  }

  // oil filler cap on the exhaust side, front end
  const fillerGeo = new THREE.CylinderGeometry(1.05, 1.05, 1.6, 16);
  fillerGeo.rotateX(Math.PI / 2);
  const filler = new THREE.Mesh(fillerGeo, mats.coverPaint);
  filler.position.set(-inwardSign * 2.8, -17.5, SPEC.coverTop - 0.2);
  const fillerCap = new THREE.Mesh(new THREE.CylinderGeometry(1.3, 1.3, 0.45, 16), mats.rubberBlack);
  fillerCap.geometry.rotateX(Math.PI / 2);
  fillerCap.position.set(-inwardSign * 2.8, -17.5, SPEC.coverTop + 0.75);

  cover.add(top, s1, s2, e1, e2, filler, fillerCap);
  group.add(cover);

  return { group, cover };
}