import * as THREE from '/node_modules/three/build/three.module.js';
import { CYLINDERS, SPEC } from '../core/spec.js';
import { crankPinAtCylinderZ, pistonPinPosition, pistonState } from '../core/kinematics.js';
import { bankRollDeg } from './orient.js';
import { createMaterials, EXTERIOR_CHANNELS } from './materials.js';
import { buildCrankshaft } from './parts/Crankshaft.js';
import { buildPiston } from './parts/Piston.js';
import { buildConnectingRod } from './parts/ConnectingRod.js';
import { buildCylinderBlock } from './parts/CylinderBlock.js';
import { buildCylinderHead } from './parts/CylinderHead.js';
import { buildValvetrain } from './parts/Valvetrain.js';
import { buildManifolds } from './parts/Manifolds.js';
import { buildCombustionFX } from '../fx/CombustionFX.js';
const DEG = Math.PI / 180;
const EXPLATE_TAU = 0.35;
const XRAY_OPACITY = 0.16;
export class EngineAssembly {
    root = new THREE.Group();
    mats = createMaterials();
    visibility = {
        block: true,
        heads: true,
        pistons: true,
        rods: true,
        crank: true,
        cams: true,
        valves: true,
        fx: true,
        intake: true,
        exhaust: true
    };
    crank = buildCrankshaft(this.mats);
    block = buildCylinderBlock(this.mats);
    heads = [
        buildCylinderHead('L', this.mats),
        buildCylinderHead('R', this.mats)
    ];
    valvetrain = buildValvetrain(this.mats);
    manifolds = buildManifolds(this.mats);
    fx = buildCombustionFX(this.mats);
    pistonGroups = [];
    rodGroups = [];
    pistonMats = [];
    rodMats = [];
    explodeT = 0;
    explodeTarget = 0;
    timeSec = 0;
    sliderOpacity = 1;
    xray = false;
    sectionPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
    clipMaterials = [];
    sectionOn = false;
    constructor(){
        this.root.name = 'engine';
        for(let i = 0; i < CYLINDERS.length; i++){
            const piston = buildPiston(this.mats);
            const rod = buildConnectingRod(this.mats);
            this.pistonGroups.push(piston.group);
            this.rodGroups.push(rod.group);
            this.pistonMats.push(piston.material);
            this.rodMats.push(rod.material);
            this.root.add(piston.group, rod.group);
        }
        this.root.add(this.crank.group, this.block.group, this.heads[0].group, this.heads[1].group, this.valvetrain.group, this.manifolds.group, this.fx.group);
        const seen = new Set();
        this.root.traverse((o)=>{
            const mesh = o;
            if (!mesh.isMesh && !o.isPoints) return;
            const m = mesh.material;
            if (Array.isArray(m)) m.forEach((x)=>seen.add(x));
            else seen.add(m);
        });
        this.clipMaterials = [
            ...seen
        ];
    }
    update(state, dtSec) {
        this.explodeT += (this.explodeTarget - this.explodeT) * (1 - Math.exp(-dtSec / EXPLATE_TAU));
        if (Math.abs(this.explodeTarget - this.explodeT) < 0.0015) this.explodeT = this.explodeTarget;
        const t = this.explodeT;
        const theta = state.crankAngleDeg;
        this.block.oilPan.position.y = -20 * t;
        this.crank.group.position.y = -12 * t;
        this.manifolds.intake.position.y = 18 * t;
        this.manifolds.exhaustL.position.x = -16 * t;
        this.manifolds.exhaustR.position.x = 16 * t;
        for(let i = 0; i < 2; i++){
            this.heads[i].group.position.z = 27 * t;
            this.heads[i].cover.position.z = 8 * t;
            this.valvetrain.bankGroups[i].position.z = 28 * t;
        }
        this.crank.update(theta);
        this.valvetrain.update(theta);
        const states = [];
        for(let i = 0; i < CYLINDERS.length; i++){
            const c = CYLINDERS[i];
            const st = pistonState(theta, c, SPEC.crankRadius, SPEC.rodLength);
            states.push(st);
            const p = pistonPinPosition(theta, c, SPEC.crankRadius, SPEC.rodLength);
            const q = crankPinAtCylinderZ(theta, c, SPEC.crankRadius);
            const lift = 26 * t;
            this.pistonGroups[i].position.set(p.x + c.axis.x * lift, p.y + c.axis.y * lift, p.z);
            this.pistonGroups[i].rotation.z = bankRollDeg(c) * DEG;
            this.rodGroups[i].position.set(q.x + c.axis.x * lift, q.y + c.axis.y * lift, q.z);
            this.rodGroups[i].rotation.z = Math.atan2(p.y - q.y, p.x - q.x) - Math.PI / 2;
        }
        this.fx.setVisible(this.visibility.fx && t <= 0.02);
        this.fx.update(theta, this.timeSec, states);
        this.timeSec += dtSec;
    }
    setExploded(on) {
        this.explodeTarget = on ? 1 : 0;
    }
    get explodeAmount() {
        return this.explodeT;
    }
    setVisibility(key, on) {
        this.visibility[key] = on;
        switch(key){
            case 'block':
                this.block.group.visible = on;
                break;
            case 'heads':
                this.heads[0].group.visible = on;
                this.heads[1].group.visible = on;
                break;
            case 'pistons':
                for (const g of this.pistonGroups)g.visible = on;
                break;
            case 'rods':
                for (const g of this.rodGroups)g.visible = on;
                break;
            case 'crank':
                this.crank.group.visible = on;
                break;
            case 'cams':
                for (const g of this.valvetrain.camGroups)g.visible = on;
                break;
            case 'valves':
                for (const r of this.valvetrain.rigs){
                    r.valve.visible = on;
                    r.spring.visible = on;
                    r.finger.visible = on;
                    r.post.visible = on;
                    r.pin.visible = on;
                }
                break;
            case 'fx':
                this.fx.setVisible(on && this.explodeT <= 0.02);
                break;
            case 'intake':
                this.manifolds.intake.visible = on;
                break;
            case 'exhaust':
                this.manifolds.exhaustL.visible = on;
                this.manifolds.exhaustR.visible = on;
                break;
        }
    }
    setExteriorOpacity(a) {
        this.sliderOpacity = a;
        this.applyExteriorOpacity(this.xray ? XRAY_OPACITY : a);
    }
    setXray(on) {
        this.xray = on;
        this.applyExteriorOpacity(on ? XRAY_OPACITY : this.sliderOpacity);
    }
    applyExteriorOpacity(a) {
        for (const ch of EXTERIOR_CHANNELS){
            const m = this.mats[ch];
            m.transparent = a < 0.999;
            m.opacity = a;
            m.depthWrite = a > 0.6;
            m.needsUpdate = true;
        }
    }
    setFocus(id) {
        for(let i = 0; i < CYLINDERS.length; i++){
            const focused = id !== null && CYLINDERS[i].id === id;
            const dimmed = id !== null && !focused;
            for (const m of [
                this.pistonMats[i],
                this.rodMats[i]
            ]){
                m.emissive.setHex(focused ? 0x2f6fb2 : 0x000000);
                m.emissiveIntensity = focused ? 0.85 : 1;
                m.transparent = dimmed;
                m.opacity = dimmed ? 0.28 : 1;
                m.depthWrite = !dimmed;
                m.needsUpdate = true;
            }
        }
    }
    setSection(on) {
        this.sectionOn = on;
        for (const m of this.clipMaterials){
            m.clippingPlanes = on ? [
                this.sectionPlane
            ] : null;
            m.needsUpdate = true;
        }
    }
    get isSectioned() {
        return this.sectionOn;
    }
}
