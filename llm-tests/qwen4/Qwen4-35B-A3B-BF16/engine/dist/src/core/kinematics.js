import { mod720 } from './spec.js';
export const DEG = Math.PI / 180;
export const v3 = (x = 0, y = 0, z = 0)=>({
        x,
        y,
        z
    });
export const add = (a, b)=>({
        x: a.x + b.x,
        y: a.y + b.y,
        z: a.z + b.z
    });
export const sub = (a, b)=>({
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z
    });
export const scale = (a, k)=>({
        x: a.x * k,
        y: a.y * k,
        z: a.z * k
    });
export const dot = (a, b)=>a.x * b.x + a.y * b.y + a.z * b.z;
export const cross = (a, b)=>({
        x: a.y * b.z - a.z * b.y,
        y: a.z * b.x - a.x * b.z,
        z: a.x * b.y - a.y * b.x
    });
export const length = (a)=>Math.hypot(a.x, a.y, a.z);
export const normalize = (a)=>{
    const l = length(a) || 1;
    return {
        x: a.x / l,
        y: a.y / l,
        z: a.z / l
    };
};
export const lerp3 = (a, b, t)=>({
        x: a.x + (b.x - a.x) * t,
        y: a.y + (b.y - a.y) * t,
        z: a.z + (b.z - a.z) * t
    });
export function crankPinPosition(thetaDeg, pinAngleDeg, crankRadius) {
    const a = (thetaDeg + pinAngleDeg) * DEG;
    return {
        x: crankRadius * Math.cos(a),
        y: crankRadius * Math.sin(a),
        z: 0
    };
}
export function pistonPinS(q, u, v, rodLength) {
    const a = dot(q, u);
    const b = dot(q, v);
    const disc = rodLength * rodLength - b * b;
    if (disc < 0) {
        throw new Error(`kinematics: rod too short for crank offset (disc=${disc})`);
    }
    return a + Math.sqrt(disc);
}
export function pistonPinSAt(thetaDeg, cyl, crankRadius, rodLength) {
    const q = crankPinPosition(thetaDeg, cyl.pinAngleDeg, crankRadius);
    return pistonPinS(q, cyl.axis, cyl.perp, rodLength);
}
export function pistonPinPosition(thetaDeg, cyl, crankRadius, rodLength) {
    const s = pistonPinSAt(thetaDeg, cyl, crankRadius, rodLength);
    return {
        x: s * cyl.axis.x,
        y: s * cyl.axis.y,
        z: cyl.z
    };
}
export function crankPinAtCylinderZ(thetaDeg, cyl, crankRadius) {
    const q = crankPinPosition(thetaDeg, cyl.pinAngleDeg, crankRadius);
    return {
        x: q.x,
        y: q.y,
        z: cyl.z
    };
}
export function pistonState(thetaDeg, cyl, crankRadius, rodLength) {
    const s = pistonPinSAt(thetaDeg, cyl, crankRadius, rodLength);
    const h = 0.01;
    const sPlus = pistonPinSAt(thetaDeg + h, cyl, crankRadius, rodLength);
    const sMinus = pistonPinSAt(thetaDeg - h, cyl, crankRadius, rodLength);
    return {
        s,
        fromTdc: rodLength + crankRadius - s,
        dsPerDeg: (sPlus - sMinus) / (2 * h),
        sMin: rodLength - crankRadius,
        sMax: rodLength + crankRadius
    };
}
export function pistonVelocityMs(st, rpm) {
    return st.dsPerDeg * (rpm / 60) * 360 / 100;
}
export function cycleAngle(cyl, crankCycleDeg) {
    return mod720(crankCycleDeg - cyl.firingAngleDeg);
}
export function strokeOf(gamma) {
    if (gamma < 180) return 'power';
    if (gamma < 360) return 'exhaust';
    if (gamma < 540) return 'intake';
    return 'compression';
}
function liftWindow(gamma, center, durationDeg) {
    let d = gamma - center;
    if (d > 360) d -= 720;
    if (d < -360) d += 720;
    const half = durationDeg / 2;
    if (Math.abs(d) >= half) return 0;
    return 0.5 * (1 + Math.cos(Math.PI * d / half));
}
export function valveLiftFractions(gamma) {
    return {
        intake: liftWindow(gamma, 450, 250),
        exhaust: liftWindow(gamma, 270, 250)
    };
}
export function camAngleDeg(crankThetaDeg) {
    return crankThetaDeg / 2;
}
export function combustionIntensity(gamma) {
    if (gamma >= 220) return 0;
    return Math.exp(-gamma / 42);
}
export function compressionGlow(gamma) {
    if (gamma < 540) return 0;
    const t = (gamma - 540) / 180;
    return t * t * 0.55;
}
