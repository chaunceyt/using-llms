import * as THREE from '/node_modules/three/build/three.module.js';
import { OrbitControls } from '/node_modules/three/examples/jsm/controls/OrbitControls.js';
import { CYLINDERS, SPEC, mod720 } from '../core/spec.js';
import { cycleAngle, pistonPinPosition } from '../core/kinematics.js';
const PRESETS = {
    full: {
        pos: [
            50,
            32,
            58
        ],
        target: [
            0,
            6,
            0
        ]
    },
    front: {
        pos: [
            0,
            14,
            -82
        ],
        target: [
            0,
            8,
            0
        ]
    },
    side: {
        pos: [
            88,
            12,
            0
        ],
        target: [
            0,
            8,
            0
        ]
    },
    top: {
        pos: [
            0,
            94,
            0.02
        ],
        target: [
            0,
            6,
            0
        ]
    },
    crank: {
        pos: [
            21,
            3,
            -37
        ],
        target: [
            0,
            -1,
            -10
        ]
    },
    exploded: {
        pos: [
            86,
            58,
            94
        ],
        target: [
            0,
            24,
            0
        ]
    }
};
const TRANSITION_S = 0.9;
function easeInOutCubic(t) {
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}
export function firingCylinderAt(thetaDeg) {
    let best = 1;
    let bestG = Infinity;
    for (const c of CYLINDERS){
        const g = cycleAngle(c, mod720(thetaDeg));
        if (g < bestG) {
            bestG = g;
            best = c.id;
        }
    }
    return best;
}
export class CameraRig {
    camera;
    controls;
    preset = 'full';
    trackCyl = null;
    lastTrackPos = new THREE.Vector3();
    transition = null;
    constructor(dom, aspect){
        this.camera = new THREE.PerspectiveCamera(50, aspect, 0.1, 1200);
        this.camera.position.set(...PRESETS.full.pos);
        this.controls = new OrbitControls(this.camera, dom);
        this.controls.target.set(...PRESETS.full.target);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.08;
        this.controls.minDistance = 8;
        this.controls.maxDistance = 300;
        this.controls.autoRotateSpeed = 1.1;
        this.controls.update();
    }
    trackPose(cyl, thetaDeg) {
        const p = pistonPinPosition(thetaDeg, cyl, SPEC.crankRadius, SPEC.rodLength);
        const s = cyl.bank === 'R' ? 1 : -1;
        const target = new THREE.Vector3(p.x, p.y, p.z);
        const pos = new THREE.Vector3(p.x + cyl.axis.x * 20 + cyl.perp.x * s * 6, p.y + cyl.axis.y * 20 + cyl.perp.y * s * 6, p.z + 9);
        return {
            pos,
            target
        };
    }
    goTo(name, thetaDeg = 0, cylinderId) {
        this.preset = name;
        let toPos;
        let toTarget;
        if (name === 'track') {
            const id = cylinderId ?? firingCylinderAt(thetaDeg);
            const cyl = CYLINDERS.find((c)=>c.id === id);
            this.trackCyl = cyl;
            const pose = this.trackPose(cyl, thetaDeg);
            toPos = pose.pos;
            toTarget = pose.target;
            this.lastTrackPos.copy(pose.target);
        } else {
            this.trackCyl = null;
            const def = PRESETS[name];
            toPos = new THREE.Vector3(...def.pos);
            toTarget = new THREE.Vector3(...def.target);
        }
        this.transition = {
            fromPos: this.camera.position.clone(),
            toPos,
            fromTarget: this.controls.target.clone(),
            toTarget,
            t: 0
        };
        this.controls.enabled = false;
    }
    update(dt, state) {
        if (this.transition) {
            const tr = this.transition;
            tr.t = Math.min(1, tr.t + dt / TRANSITION_S);
            const e = easeInOutCubic(tr.t);
            this.camera.position.lerpVectors(tr.fromPos, tr.toPos, e);
            this.controls.target.lerpVectors(tr.fromTarget, tr.toTarget, e);
            if (tr.t >= 1) {
                this.transition = null;
                this.controls.enabled = true;
            }
        } else if (this.trackCyl) {
            const p = pistonPinPosition(state.crankAngleDeg, this.trackCyl, SPEC.crankRadius, SPEC.rodLength);
            const delta = new THREE.Vector3(p.x, p.y, p.z).sub(this.lastTrackPos);
            this.camera.position.add(delta);
            this.controls.target.add(delta);
            this.lastTrackPos.set(p.x, p.y, p.z);
        }
        this.controls.update();
    }
    setAutoRotate(on) {
        this.controls.autoRotate = on;
    }
    resize(aspect) {
        this.camera.aspect = aspect;
        this.camera.updateProjectionMatrix();
    }
}
