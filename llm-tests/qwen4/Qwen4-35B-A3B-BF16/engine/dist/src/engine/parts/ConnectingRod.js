import * as THREE from '/node_modules/three/build/three.module.js';
import { SPEC } from '../../core/spec.js';
function ringGeometry(outerR, innerR, depth) {
    const shape = new THREE.Shape();
    shape.absarc(0, 0, outerR, 0, Math.PI * 2, false);
    const hole = new THREE.Path();
    hole.absarc(0, 0, innerR, 0, Math.PI * 2, true);
    shape.holes.push(hole);
    const geo = new THREE.ExtrudeGeometry(shape, {
        depth,
        bevelEnabled: false,
        curveSegments: 24
    });
    geo.translate(0, 0, -depth / 2);
    return geo;
}
export function buildConnectingRod(mats) {
    const group = new THREE.Group();
    group.name = 'connecting-rod';
    const material = mats.rodSteel.clone();
    const L = SPEC.rodLength;
    const bigEnd = new THREE.Mesh(ringGeometry(2.75, 1.9, 1.7), material);
    bigEnd.castShadow = true;
    const bigLiner = new THREE.Mesh(new THREE.CylinderGeometry(1.9, 1.9, 1.72, 22, 1, true), mats.bearingBronze);
    bigLiner.geometry.rotateX(Math.PI / 2);
    const boltGeo = new THREE.CylinderGeometry(0.3, 0.3, 2.9, 10);
    for (const x of [
        -2.34,
        2.34
    ]){
        const bolt = new THREE.Mesh(boltGeo, mats.ringSteel);
        bolt.position.set(x, -0.35, 0);
        group.add(bolt);
    }
    const shankLen = L - 2.6 - 1.35;
    const shankY = 2.6 + shankLen / 2;
    const flangeGeo = new THREE.BoxGeometry(1.62, shankLen, 0.26);
    const f1 = new THREE.Mesh(flangeGeo, material);
    f1.position.set(0, shankY, 0.37);
    const f2 = new THREE.Mesh(flangeGeo, material);
    f2.position.set(0, shankY, -0.37);
    const webGeo = new THREE.BoxGeometry(0.52, shankLen, 0.5);
    const web = new THREE.Mesh(webGeo, material);
    web.position.set(0, shankY, 0);
    f1.castShadow = f2.castShadow = web.castShadow = true;
    const smallEnd = new THREE.Mesh(ringGeometry(1.45, 0.92, 1.5), material);
    smallEnd.position.y = L;
    smallEnd.castShadow = true;
    const smallLiner = new THREE.Mesh(new THREE.CylinderGeometry(0.92, 0.92, 1.52, 18, 1, true), mats.bearingBronze);
    smallLiner.geometry.rotateX(Math.PI / 2);
    smallLiner.position.y = L;
    group.add(bigEnd, bigLiner, f1, f2, web, smallEnd, smallLiner);
    return {
        group,
        material
    };
}
