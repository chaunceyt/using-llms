import * as THREE from '/node_modules/three/build/three.module.js';
import { CYLINDERS, SPEC } from '../../core/spec.js';
import { bankQuaternion, bankLocalPos } from '../orient.js';
const SLAB_W = 11.6;
const SLAB_L = 43.4;
const SLAB_DEPTH = SPEC.deckHeight - SPEC.bankBottom;
const CORNER_R = 1.0;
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
function bankSlabGeometry(boreZ) {
    const shape = roundedRect(SLAB_W, SLAB_L, CORNER_R);
    for (const z of boreZ){
        const hole = new THREE.Path();
        hole.absarc(0, z, SPEC.boreRadius, 0, Math.PI * 2, true);
        shape.holes.push(hole);
    }
    return new THREE.ExtrudeGeometry(shape, {
        depth: SLAB_DEPTH,
        bevelEnabled: false,
        curveSegments: 18
    });
}
export function buildCylinderBlock(mats) {
    const group = new THREE.Group();
    group.name = 'cylinder-block';
    const bankL = new THREE.Group();
    bankL.name = 'bank-L';
    const bankR = new THREE.Group();
    bankR.name = 'bank-R';
    for (const [bank, g] of [
        [
            'L',
            bankL
        ],
        [
            'R',
            bankR
        ]
    ]){
        const cyls = CYLINDERS.filter((c)=>c.bank === bank);
        const slab = new THREE.Mesh(bankSlabGeometry(cyls.map((c)=>c.z)), mats.blockAluminum);
        const rep = cyls[0];
        slab.quaternion.copy(bankQuaternion(rep));
        slab.position.copy(bankLocalPos(rep, 0, 0, SPEC.bankBottom));
        slab.castShadow = true;
        slab.receiveShadow = true;
        g.add(slab);
        group.add(g);
    }
    const crankcase = new THREE.Group();
    crankcase.name = 'crankcase';
    const sideGeo = new THREE.BoxGeometry(1.3, 13, SLAB_L);
    for (const sx of [
        -1,
        1
    ]){
        const wall = new THREE.Mesh(sideGeo, mats.blockAluminum);
        wall.position.set(sx * 9.95, -1.5, 0);
        wall.castShadow = true;
        wall.receiveShadow = true;
        crankcase.add(wall);
    }
    const endGeo = new THREE.BoxGeometry(18.6, 13, 1.4);
    for (const sz of [
        -1,
        1
    ]){
        const wall = new THREE.Mesh(endGeo, mats.blockAluminum);
        wall.position.set(0, -1.5, sz * 21.4);
        wall.castShadow = true;
        wall.receiveShadow = true;
        crankcase.add(wall);
    }
    group.add(crankcase);
    const oilPan = new THREE.Group();
    oilPan.name = 'oil-pan';
    const rail = new THREE.Mesh(new THREE.BoxGeometry(22.4, 0.5, 44.2), mats.castAluminum);
    rail.position.y = -8.1;
    const upper = new THREE.Mesh(new THREE.BoxGeometry(21.2, 2.6, SLAB_L), mats.castAluminum);
    upper.position.y = -9.3;
    upper.castShadow = true;
    const sump = new THREE.Mesh(new THREE.BoxGeometry(13, 4.4, 17), mats.castAluminum);
    sump.position.set(0, -12.6, 5);
    sump.castShadow = true;
    const drain = new THREE.Mesh(new THREE.CylinderGeometry(0.7, 0.7, 0.5, 12), mats.ringSteel);
    drain.position.set(0, -14.95, 5);
    oilPan.add(rail, upper, sump, drain);
    group.add(oilPan);
    return {
        group,
        bankL,
        bankR,
        crankcase,
        oilPan
    };
}
