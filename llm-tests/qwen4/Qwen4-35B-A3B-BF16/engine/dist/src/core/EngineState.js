import { mod720 } from './spec.js';
import { SPEC } from './spec.js';
const FIXED_STEP = 1 / 240;
const MAX_STEPS_PER_FRAME = 4000;
export class EngineState {
    crankAngleDeg = 0;
    rpmTarget = SPEC.idleRpm;
    rpmActual = 0;
    running = false;
    direction = 1;
    timeScale = 1;
    angleControl = false;
    manualAngleDeg = 0;
    accumulator = 0;
    update(realDtSec) {
        const dt = Math.min(Math.max(realDtSec, 0), 0.25);
        if (this.angleControl) {
            this.crankAngleDeg = this.manualAngleDeg;
            this.accumulator = 0;
            this.rpmActual = 0;
            return;
        }
        const target = this.running ? this.rpmTarget : 0;
        const tau = target > this.rpmActual ? 0.9 : 1.4;
        this.rpmActual += (target - this.rpmActual) * (1 - Math.exp(-dt / tau));
        if (Math.abs(this.rpmActual - target) < 0.5) this.rpmActual = target;
        this.accumulator += dt * this.timeScale;
        let steps = 0;
        while(this.accumulator >= FIXED_STEP && steps < MAX_STEPS_PER_FRAME){
            this.crankAngleDeg += this.direction * (this.rpmActual / 60 * 360) * FIXED_STEP;
            this.accumulator -= FIXED_STEP;
            steps++;
        }
        if (steps >= MAX_STEPS_PER_FRAME) this.accumulator = 0;
    }
    get cycleAngleDeg() {
        return mod720(this.crankAngleDeg);
    }
    get camAngleDeg() {
        return this.cycleAngleDeg / 2;
    }
    setManualAngle(deg) {
        this.angleControl = true;
        this.manualAngleDeg = mod720(deg);
        this.crankAngleDeg = this.manualAngleDeg;
    }
    stepAngle(deltaDeg) {
        const base = this.angleControl ? this.manualAngleDeg : this.cycleAngleDeg;
        this.setManualAngle(base + deltaDeg);
    }
    releaseAngleControl() {
        this.crankAngleDeg = this.manualAngleDeg;
        this.angleControl = false;
        this.accumulator = 0;
    }
    start() {
        if (this.angleControl) this.releaseAngleControl();
        this.running = true;
    }
    stop() {
        this.running = false;
    }
    get isSpinning() {
        return !this.angleControl && this.rpmActual > 1;
    }
}
