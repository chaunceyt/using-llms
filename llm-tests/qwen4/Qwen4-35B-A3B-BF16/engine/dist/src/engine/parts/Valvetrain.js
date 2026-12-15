import * as THREE from '/node_modules/three/build/three.module.js';
import { CYLINDERS, SPEC, mod360, mod720 } from '../../core/spec.js';
import { DEG, cycleAngle, valveLiftFractions } from '../../core/kinematics.js';
import { bankQuaternion } from '../orient.js';
const CAM_Z = SPEC.camAxisHeight;
const PIVOT_X = 4.7;
const VALVE_X = SPEC.valveLateralOffset;
const Y_STAGGER = 1.3;
const LIFT = SPEC.maxValveLift;
const LOBE_BASE = 0.95;
const LOBE_HALF_WIN = 62.5;
const SPRING_BASE = 24.5;
const SPRING_LEN = 1.35;
const LEVER_IN = PIVOT_X - VALVE_X;
const LEVER_EX = PIVOT_X + VALVE_X;
const NOSE_IN = LIFT * PIVOT_X / LEVER_IN;
const NOSE_EX = LIFT * PIVOT_X / LEVER_EX;
function lobeGeometry(noseH) {
    const shape = new THREE.Shape();
    const N = 120;
    for(let i = 0; i <= N; i++){
        const b = -Math.PI + 2 * Math.PI * i / N;
        const deg = Math.abs(b / DEG);
        const h = deg <= LOBE_HALF_WIN ? 0.5 * (1 + Math.cos(Math.PI * deg / LOBE_HALF_WIN)) : 0;
        const r = LOBE_BASE + noseH * h;
        const x = r * Math.cos(b);
        const y = r * Math.sin(b);
        if (i === 0) shape.moveTo(x, y);
        else shape.lineTo(x, y);
    }
    const geo = new THREE.ExtrudeGeometry(shape, {
        depth: 1.0,
        bevelEnabled: false
    });
    geo.rotateX(-Math.PI / 2);
    geo.translate(0, -0.5, 0);
    return geo;
}
function springGeometry() {
    const turns = 4.5;
    const pts = [];
    const N = 64;
    for(let i = 0; i <= N; i++){
        const t = i / N * turns * Math.PI * 2;
        pts.push(new THREE.Vector3(0.8 * Math.cos(t), 0.8 * Math.sin(t), SPRING_LEN * i / N));
    }
    return new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), N, 0.15, 6, false);
}
export function buildValvetrain(mats) {
    const group = new THREE.Group();
    group.name = 'valvetrain';
    const lobeIntake = lobeGeometry(NOSE_IN);
    const lobeExhaust = lobeGeometry(NOSE_EX);
    const springGeo = springGeometry();
    const journalGeo = new THREE.CylinderGeometry(0.75, 0.75, 43.4, 16);
    const sprocketGeo = new THREE.CylinderGeometry(4.6, 4.6, 0.7, 28);
    const stemGeo = new THREE.CylinderGeometry(SPEC.valveStemRadius, SPEC.valveStemRadius, 5.1, 10);
    stemGeo.rotateX(Math.PI / 2);
    const headGeo = new THREE.CylinderGeometry(SPEC.valveHeadRadius, 1.25, 0.55, 20);
    headGeo.rotateX(Math.PI / 2);
    const retainerGeo = new THREE.CylinderGeometry(0.9, 0.9, 0.18, 14);
    retainerGeo.rotateX(Math.PI / 2);
    const postGeo = new THREE.CylinderGeometry(0.42, 0.42, 1.88, 12);
    postGeo.rotateX(Math.PI / 2);
    const pinGeo = new THREE.CylinderGeometry(0.2, 0.2, 1.3, 10);
    const shoeGeo = new THREE.BoxGeometry(0.9, 1.0, 0.25);
    const valveShoeGeo = new THREE.BoxGeometry(0.7, 0.9, 0.2);
    const beamInGeo = new THREE.BoxGeometry(LEVER_IN + 2.15, 1.0, 0.4);
    const beamExGeo = new THREE.BoxGeometry(LEVER_EX + 0.15, 1.0, 0.4);
    const camGroups = [];
    const bankGroups = [];
    const rigs = [];
    for (const bank of [
        'L',
        'R'
    ]){
        const rep = CYLINDERS.find((c)=>c.bank === bank);
        const s = bank === 'R' ? 1 : -1;
        const bankG = new THREE.Group();
        bankG.name = `valvetrain-${bank}`;
        bankG.quaternion.copy(bankQuaternion(rep));
        const cam = new THREE.Group();
        cam.name = `camshaft-${bank}`;
        cam.position.set(0, 0, CAM_Z);
        cam.add(new THREE.Mesh(journalGeo, mats.camSteel));
        const sprocket = new THREE.Mesh(sprocketGeo, mats.camSteel);
        sprocket.position.y = -22.6;
        cam.add(sprocket);
        for (const c of CYLINDERS.filter((c)=>c.bank === bank)){
            for (const side of [
                1,
                -1
            ]){
                const yV = c.z - side * Y_STAGGER;
                const xV = side * VALVE_X * s;
                const lever = side === 1 ? LEVER_IN : LEVER_EX;
                const peak = side === 1 ? 450 : 270;
                const psi = mod360(90 - (c.firingAngleDeg + peak) / 2);
                const lobeHolder = new THREE.Group();
                lobeHolder.position.set(0, yV, 0);
                lobeHolder.rotation.y = psi * DEG;
                const lobe = new THREE.Mesh(side === 1 ? lobeIntake : lobeExhaust, mats.camSteel);
                lobe.castShadow = true;
                lobeHolder.add(lobe);
                cam.add(lobeHolder);
                const valve = new THREE.Group();
                valve.name = `valve-${c.id}-${side === 1 ? 'I' : 'E'}`;
                valve.position.set(xV, yV, 0);
                const stemMat = side === 1 ? mats.valveSteel : mats.exhaustValveSteel;
                const stem = new THREE.Mesh(stemGeo, stemMat);
                stem.position.z = 23.55;
                const headDisc = new THREE.Mesh(headGeo, stemMat);
                headDisc.position.z = 20.78;
                const retainer = new THREE.Mesh(retainerGeo, mats.ringSteel);
                retainer.position.z = 25.94;
                valve.add(stem, headDisc, retainer);
                const spring = new THREE.Mesh(springGeo, mats.springSteel);
                spring.position.set(xV, yV, SPRING_BASE);
                const finger = new THREE.Group();
                finger.position.set(s * PIVOT_X, yV, 26.5);
                const beamLen = side === 1 ? LEVER_IN + 2.15 : LEVER_EX + 0.15;
                const beam = new THREE.Mesh(side === 1 ? beamInGeo : beamExGeo, mats.rodSteel);
                beam.position.set(-s * (0.1 + beamLen / 2), 0, 0);
                beam.castShadow = true;
                const camShoe = new THREE.Mesh(shoeGeo, mats.bearingBronze);
                camShoe.position.set(-s * PIVOT_X, 0, 0.325);
                const valveShoe = new THREE.Mesh(valveShoeGeo, mats.bearingBronze);
                valveShoe.position.set(-s * lever, 0, -0.3);
                finger.add(beam, camShoe, valveShoe);
                const post = new THREE.Mesh(postGeo, mats.castAluminum);
                post.position.set(s * PIVOT_X, yV, 25.34);
                const pin = new THREE.Mesh(pinGeo, mats.ringSteel);
                pin.position.set(s * PIVOT_X, yV, 26.5);
                bankG.add(valve, spring, finger, post, pin);
                rigs.push({
                    cyl: c,
                    side,
                    s,
                    lever,
                    valve,
                    spring,
                    finger,
                    post,
                    pin
                });
            }
        }
        bankG.add(cam);
        camGroups.push(cam);
        bankGroups.push(bankG);
        group.add(bankG);
    }
    const update = (crankThetaDeg)=>{
        const cyc = mod720(crankThetaDeg);
        const camRot = crankThetaDeg / 2 * DEG;
        for (const cam of camGroups)cam.rotation.y = camRot;
        for (const r of rigs){
            const f = valveLiftFractions(cycleAngle(r.cyl, cyc))[r.side === 1 ? 'intake' : 'exhaust'];
            const lift = f * LIFT;
            r.valve.position.z = -lift;
            r.spring.scale.z = (SPRING_LEN - lift) / SPRING_LEN;
            r.finger.rotation.y = -r.s * (LIFT / r.lever) * f;
        }
    };
    return {
        group,
        update,
        camGroups,
        bankGroups,
        rigs
    };
}
