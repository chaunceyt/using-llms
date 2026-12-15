import * as THREE from '/node_modules/three/build/three.module.js';
import { SPEC } from '../../core/spec.js';
export function buildPiston(mats) {
    const group = new THREE.Group();
    group.name = 'piston';
    const material = mats.pistonAluminum.clone();
    const rBore = SPEC.boreRadius - 0.06;
    const rSkirt = SPEC.boreRadius - 0.11;
    const crown = new THREE.Mesh(new THREE.CylinderGeometry(rBore, rBore, 1.1, 30), material);
    crown.position.y = SPEC.pistonCompressionHeight - 0.55;
    crown.castShadow = true;
    const belt = new THREE.Mesh(new THREE.CylinderGeometry(rSkirt, rSkirt, 1.25, 30), material);
    belt.position.y = 0.87;
    belt.castShadow = true;
    const ringGeo = new THREE.TorusGeometry(SPEC.boreRadius - 0.19, 0.17, 8, 34);
    ringGeo.rotateX(Math.PI / 2);
    for (const y of [
        0.5,
        0.92,
        1.34
    ]){
        const ring = new THREE.Mesh(ringGeo, mats.ringSteel);
        ring.position.y = y;
        group.add(ring);
    }
    const skirt = new THREE.Mesh(new THREE.CylinderGeometry(rSkirt, rSkirt * 0.985, 3.7, 30), material);
    skirt.position.y = -1.55;
    skirt.castShadow = true;
    const pinGeo = new THREE.CylinderGeometry(SPEC.pistonPinRadius, SPEC.pistonPinRadius, 5.4, 16);
    pinGeo.rotateX(Math.PI / 2);
    const pin = new THREE.Mesh(pinGeo, mats.crankSteel);
    pin.castShadow = true;
    const bossGeo = new THREE.CylinderGeometry(1.35, 1.35, 0.9, 14);
    bossGeo.rotateX(Math.PI / 2);
    for (const x of [
        -2.35,
        2.35
    ]){
        const boss = new THREE.Mesh(bossGeo, material);
        boss.position.set(x, 0, 0);
        group.add(boss);
    }
    group.add(crown, belt, skirt, pin);
    return {
        group,
        material
    };
}
