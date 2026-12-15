import * as THREE from '/node_modules/three/build/three.module.js';
import { CYLINDERS, mod720 } from '../core/spec.js';
import { combustionIntensity, compressionGlow, cycleAngle, strokeOf } from '../core/kinematics.js';
const S2 = Math.SQRT1_2;
const N_PARTICLES = 22;
const PARTICLE_SPEED = 0.9;
function makeStream(color, additive) {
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
        sizeAttenuation: true
    });
    const points = new THREE.Points(geometry, material);
    points.frustumCulled = false;
    points.visible = false;
    const jitter = new Float32Array(N_PARTICLES * 3);
    for(let j = 0; j < jitter.length; j++)jitter[j] = Math.random() - 0.5;
    return {
        points,
        material,
        geometry,
        positions,
        jitter
    };
}
export function buildCombustionFX(mats) {
    const group = new THREE.Group();
    group.name = 'combustion-fx';
    const glowGeo = new THREE.IcosahedronGeometry(1, 1);
    const glows = [];
    const streamsIn = [];
    const streamsEx = [];
    const inAnchors = [];
    const exAnchors = [];
    for (const c of CYLINDERS){
        const mat = mats.flame.clone();
        const mesh = new THREE.Mesh(glowGeo, mat);
        mesh.visible = false;
        group.add(mesh);
        glows.push({
            mesh,
            mat
        });
        const s = c.bank === 'R' ? 1 : -1;
        inAnchors.push(new THREE.Vector3(s * S2 * (22.2 - 7.0), S2 * (22.2 + 7.0), c.z));
        exAnchors.push(new THREE.Vector3(s * 20.5, 10.9, c.z));
        const si = makeStream(0x3b82f6, true);
        const se = makeStream(0x9ca3af, false);
        group.add(si.points, se.points);
        streamsIn.push(si);
        streamsEx.push(se);
    }
    let fxVisible = true;
    const setVisible = (v)=>{
        fxVisible = v;
    };
    const chamber = new THREE.Vector3();
    function updateStream(stream, from, to, timeSec, opacity) {
        if (opacity <= 0.012) {
            stream.points.visible = false;
            return;
        }
        stream.points.visible = true;
        stream.material.opacity = opacity;
        const p = stream.positions;
        for(let j = 0; j < N_PARTICLES; j++){
            const t = (j / N_PARTICLES + timeSec * PARTICLE_SPEED) % 1;
            const taper = Math.sin(Math.PI * t);
            p[j * 3] = from.x + (to.x - from.x) * t + stream.jitter[j * 3] * taper * 1.1;
            p[j * 3 + 1] = from.y + (to.y - from.y) * t + stream.jitter[j * 3 + 1] * taper * 1.1;
            p[j * 3 + 2] = from.z + (to.z - from.z) * t + stream.jitter[j * 3 + 2] * taper * 1.7;
        }
        stream.geometry.getAttribute('position').needsUpdate = true;
    }
    const update = (crankThetaDeg, timeSec, states)=>{
        const cyc = mod720(crankThetaDeg);
        for(let i = 0; i < CYLINDERS.length; i++){
            const c = CYLINDERS[i];
            const g = cycleAngle(c, cyc);
            const st = strokeOf(g);
            const h = (states[i].s + 22.8) / 2;
            chamber.set(c.axis.x * h, c.axis.y * h, c.z);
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
            const inOp = fxVisible && st === 'intake' ? Math.sin(Math.PI * (g - 360) / 180) * 0.85 : 0;
            const exOp = fxVisible && st === 'exhaust' ? Math.sin(Math.PI * (g - 180) / 180) * 0.85 : 0;
            updateStream(streamsIn[i], inAnchors[i], chamber, timeSec, inOp);
            updateStream(streamsEx[i], chamber, exAnchors[i], timeSec, exOp);
        }
    };
    return {
        group,
        update,
        setVisible
    };
}
