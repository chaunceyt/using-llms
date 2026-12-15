import * as THREE from '/node_modules/three/build/three.module.js';
const Z_AXIS = new THREE.Vector3(0, 0, 1);
export function bankQuaternion(cyl) {
    const m = new THREE.Matrix4();
    m.makeBasis(new THREE.Vector3(cyl.perp.x, cyl.perp.y, cyl.perp.z), Z_AXIS, new THREE.Vector3(cyl.axis.x, cyl.axis.y, cyl.axis.z));
    return new THREE.Quaternion().setFromRotationMatrix(m);
}
export function bankLocalPos(cyl, x, y, z) {
    return new THREE.Vector3(cyl.perp.x * x + cyl.axis.x * z, cyl.perp.y * x + cyl.axis.y * z, y);
}
export function bankRollDeg(cyl) {
    return -Math.atan2(cyl.axis.x, cyl.axis.y) * 180 / Math.PI;
}
