export const DEG = Math.PI / 180;
export const SPEC = {
    cylinderCount: 8,
    bankIncludedAngleDeg: 90,
    bankTiltDeg: 45,
    crankRadius: 3.9,
    boreRadius: 4.35,
    rodLength: 13.5,
    pistonCompressionHeight: 2.6,
    pistonSkirtBelowPin: 3.4,
    pistonPinRadius: 0.9,
    cylinderPairSpacing: 9.6,
    pairLateralOffset: 2.0,
    deckHeight: 20.2,
    bankBottom: 6.0,
    bankHalfWidth: 5.8,
    crankcaseHalfWidth: 10.6,
    crankcaseTop: 5.0,
    crankcaseBottom: -8.0,
    engineHalfLength: 21.5,
    headTop: 24.4,
    coverTop: 31.0,
    camAxisHeight: 27.9,
    maxValveLift: 0.85,
    valveStemRadius: 0.28,
    valveHeadRadius: 1.55,
    valveLateralOffset: 2.05,
    firingOrder: [
        1,
        8,
        4,
        3,
        6,
        5,
        7,
        2
    ],
    firingIntervalDeg: 90,
    cycleDeg: 720,
    idleRpm: 800,
    maxRpm: 8000,
    redlineRpm: 6500
};
function unit(v) {
    const l = Math.hypot(v.x, v.y, v.z);
    return {
        x: v.x / l,
        y: v.y / l,
        z: v.z / l
    };
}
export function mod360(d) {
    return (d % 360 + 360) % 360;
}
export function mod720(d) {
    return (d % 720 + 720) % 720;
}
export function buildCylinderLayout(spec = SPEC) {
    const t = spec.bankTiltDeg * DEG;
    const sin = Math.sin(t);
    const cos = Math.cos(t);
    const uR = {
        x: sin,
        y: cos,
        z: 0
    };
    const uL = {
        x: -sin,
        y: cos,
        z: 0
    };
    const vR = {
        x: -uR.y,
        y: uR.x,
        z: 0
    };
    const vL = {
        x: -uL.y,
        y: uL.x,
        z: 0
    };
    const inR = vR;
    const inL = {
        x: -vL.x,
        y: -vL.y,
        z: 0
    };
    const cylinders = [];
    for(let k = 0; k < 4; k++){
        const pairZ = (k - 1.5) * spec.cylinderPairSpacing;
        for (const bank of [
            'L',
            'R'
        ]){
            const id = bank === 'L' ? 2 * k + 1 : 2 * k + 2;
            const axis = bank === 'L' ? uL : uR;
            const perp = bank === 'L' ? vL : vR;
            const inward = bank === 'L' ? inL : inR;
            const firingAngleDeg = spec.firingOrder.indexOf(id) * spec.firingIntervalDeg;
            const axisAngle = bank === 'L' ? 135 : 45;
            const pinAngleDeg = mod360(axisAngle - firingAngleDeg);
            cylinders.push({
                id,
                bank,
                positionInBank: k,
                z: pairZ + (bank === 'L' ? -spec.pairLateralOffset : spec.pairLateralOffset),
                axis: unit(axis),
                perp: unit(perp),
                inward: unit(inward),
                pinAngleDeg,
                throwIndex: k,
                firingAngleDeg,
                firingSequence: spec.firingOrder.indexOf(id)
            });
        }
    }
    return cylinders;
}
export const CYLINDERS = buildCylinderLayout();
export function cylinderById(id) {
    const c = CYLINDERS.find((c)=>c.id === id);
    if (!c) throw new Error(`Unknown cylinder ${id}`);
    return c;
}
export function displacementCc(spec = SPEC) {
    const boreCm = spec.boreRadius * 2;
    const strokeCm = spec.crankRadius * 2;
    return 8 * Math.PI * 0.25 * boreCm * boreCm * strokeCm;
}
export const STROKE_LABEL_KO = {
    intake: '흡기',
    compression: '압축',
    power: '폭발',
    exhaust: '배기'
};
export const STROKE_COLOR = {
    intake: '#3b82f6',
    compression: '#eab308',
    power: '#ef4444',
    exhaust: '#9ca3af'
};
