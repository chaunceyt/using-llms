import * as THREE from '/node_modules/three/build/three.module.js';
import { CYLINDERS, SPEC } from '../../core/spec.js';
import { bankQuaternion } from '../orient.js';
const SLAB_W = 11.6;
const SLAB_L = 43.4;
const CORNER_R = 1.0;
const THROAT_R = 4.05;
const GASKET_HOLE_R = 4.2;
function roundedRect(w, h, r) {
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
function holedSlab(w, holeR, boreZ, depth) {
    const shape = roundedRect(w, SLAB_L, CORNER_R);
    for (const z of boreZ){
        const hole = new THREE.Path();
        hole.absarc(0, z, holeR, 0, Math.PI * 2, true);
        shape.holes.push(hole);
    }
    return new THREE.ExtrudeGeometry(shape, {
        depth,
        bevelEnabled: false,
        curveSegments: 18
    });
}
export function buildCylinderHead(bank, mats) {
    const rep = CYLINDERS.find((c)=>c.bank === bank);
    const cyls = CYLINDERS.filter((c)=>c.bank === bank);
    const inwardSign = bank === 'R' ? 1 : -1;
    const group = new THREE.Group();
    group.name = `head-${bank}`;
    group.quaternion.copy(bankQuaternion(rep));
    const gasket = new THREE.Mesh(holedSlab(11.8, GASKET_HOLE_R, cyls.map((c)=>c.z), 0.2), mats.gasketDark);
    gasket.position.z = SPEC.deckHeight;
    const head = new THREE.Mesh(holedSlab(SLAB_W, THROAT_R, cyls.map((c)=>c.z), SPEC.headTop - 20.4), mats.blockAluminum);
    head.position.z = 20.4;
    head.castShadow = true;
    head.receiveShadow = true;
    const flangeGeo = new THREE.BoxGeometry(1.5, 3.4, 3.0);
    const intakeFlanges = [];
    const exhaustFlanges = [];
    for (const c of cyls){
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
    const cover = new THREE.Group();
    cover.name = `valve-cover-${bank}`;
    const coverH = SPEC.coverTop - SPEC.headTop;
    const coverMid = (SPEC.headTop + SPEC.coverTop) / 2;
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
    for (const rx of [
        -2.8,
        0,
        2.8
    ]){
        const rib = new THREE.Mesh(ribGeo, mats.coverPaint);
        rib.position.set(rx, 3, SPEC.coverTop + 0.2);
        cover.add(rib);
    }
    const fillerGeo = new THREE.CylinderGeometry(1.05, 1.05, 1.6, 16);
    fillerGeo.rotateX(Math.PI / 2);
    const filler = new THREE.Mesh(fillerGeo, mats.coverPaint);
    filler.position.set(-inwardSign * 2.8, -17.5, SPEC.coverTop - 0.2);
    const fillerCap = new THREE.Mesh(new THREE.CylinderGeometry(1.3, 1.3, 0.45, 16), mats.rubberBlack);
    fillerCap.geometry.rotateX(Math.PI / 2);
    fillerCap.position.set(-inwardSign * 2.8, -17.5, SPEC.coverTop + 0.75);
    cover.add(top, s1, s2, e1, e2, filler, fillerCap);
    group.add(cover);
    return {
        group,
        cover
    };
}
