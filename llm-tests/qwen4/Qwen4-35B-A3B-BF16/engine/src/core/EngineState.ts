// Engine simulation state — the single source of truth for the whole app.
//
// Rendering FPS is decoupled from physics: crank angle advances in fixed
// 1/240 s steps via an accumulator, so the mechanical state evolves
// identically regardless of frame rate. All component transforms are pure
// functions of `crankAngleDeg` (see core/kinematics.ts).

import { mod720 } from './spec.ts';
import { SPEC } from './spec.ts';

const FIXED_STEP = 1 / 240; // s of simulated time per integration step
const MAX_STEPS_PER_FRAME = 4000; // safety clamp (huge dt / tab restore)

export class EngineState {
  /** Total crank rotation (deg), unwrapped; may be negative when reversing. */
  crankAngleDeg = 0;

  /** Driver-requested RPM (slider value). */
  rpmTarget: number = SPEC.idleRpm;
  /** Actual RPM after inertia slewing; 0 when stopped. */
  rpmActual = 0;

  running = false;
  /** +1 = normal direction, −1 = reversed. */
  direction: 1 | -1 = 1;
  /** Slow-motion factor applied to simulated time. */
  timeScale = 1;

  /**
   * When true, integration is paused and the crank angle is driven directly
   * by the UI (0..720° slider / ±1° step buttons).
   */
  angleControl = false;
  manualAngleDeg = 0;

  private accumulator = 0;

  /** Advance the simulation by a real-time delta (seconds). */
  update(realDtSec: number): void {
    const dt = Math.min(Math.max(realDtSec, 0), 0.25);

    if (this.angleControl) {
      this.crankAngleDeg = this.manualAngleDeg;
      this.accumulator = 0;
      this.rpmActual = 0;
      return;
    }

    // RPM inertia: rev up faster than coast down
    const target = this.running ? this.rpmTarget : 0;
    const tau = target > this.rpmActual ? 0.9 : 1.4;
    this.rpmActual += (target - this.rpmActual) * (1 - Math.exp(-dt / tau));
    if (Math.abs(this.rpmActual - target) < 0.5) this.rpmActual = target;

    this.accumulator += dt * this.timeScale;
    let steps = 0;
    while (this.accumulator >= FIXED_STEP && steps < MAX_STEPS_PER_FRAME) {
      this.crankAngleDeg += this.direction * ((this.rpmActual / 60) * 360) * FIXED_STEP;
      this.accumulator -= FIXED_STEP;
      steps++;
    }
    if (steps >= MAX_STEPS_PER_FRAME) this.accumulator = 0;
  }

  /** Crank angle within the 720° four-stroke cycle. */
  get cycleAngleDeg(): number {
    return mod720(this.crankAngleDeg);
  }

  /** Camshaft angle within its 360° cycle (half crank speed). */
  get camAngleDeg(): number {
    return this.cycleAngleDeg / 2;
  }

  /** Take direct angle control (UI slider / step buttons). */
  setManualAngle(deg: number): void {
    this.angleControl = true;
    this.manualAngleDeg = mod720(deg);
    this.crankAngleDeg = this.manualAngleDeg;
  }

  /** Nudge the angle by ±delta degrees while in angle-control mode. */
  stepAngle(deltaDeg: number): void {
    const base = this.angleControl ? this.manualAngleDeg : this.cycleAngleDeg;
    this.setManualAngle(base + deltaDeg);
  }

  /** Release angle control and resume simulation from the current angle. */
  releaseAngleControl(): void {
    this.crankAngleDeg = this.manualAngleDeg;
    this.angleControl = false;
    this.accumulator = 0;
  }

  start(): void {
    if (this.angleControl) this.releaseAngleControl();
    this.running = true;
  }

  stop(): void {
    this.running = false;
  }

  get isSpinning(): boolean {
    return !this.angleControl && this.rpmActual > 1;
  }
}