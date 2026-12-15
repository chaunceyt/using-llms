// Synthesized engine sound (WebAudio) — explicitly labeled as synthesized in
// the UI. No samples: a cross-plane V8's characteristic burble is approximated
// by a pulse train at the firing frequency (rpm/60 · 4 power strokes per
// revolution) plus a half-order sub, shaped by a lowpass + soft clipper, with
// a band-passed noise layer for mechanical roar.

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

function distortionCurve(amount: number): Float32Array<ArrayBuffer> {
  const n = 1024;
  const curve = new Float32Array(n);
  const norm = Math.tanh(amount);
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    curve[i] = Math.tanh(amount * x) / norm;
  }
  return curve;
}

function noiseBuffer(ctx: AudioContext): AudioBuffer {
  const buf = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
  const d = buf.getChannelData(0);
  for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
  return buf;
}

export class EngineAudio {
  enabled = false;
  volume = 0.5;

  private ctx: AudioContext | null = null;
  private master!: GainNode;
  private oscFire!: OscillatorNode;
  private oscSub!: OscillatorNode;
  private noiseGain!: GainNode;
  private noiseFilter!: BiquadFilterNode;
  private filter!: BiquadFilterNode;
  private lastRpm = 0;

  /** Must be called from a user gesture (click) the first time. */
  ensureStarted(): void {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') void this.ctx.resume();
      return;
    }
    const ctx = new AudioContext();
    this.ctx = ctx;

    this.master = ctx.createGain();
    this.master.gain.value = 0;
    this.master.connect(ctx.destination);

    const shaper = ctx.createWaveShaper();
    shaper.curve = distortionCurve(2.4);
    shaper.oversample = '2x';

    this.filter = ctx.createBiquadFilter();
    this.filter.type = 'lowpass';
    this.filter.frequency.value = 300;
    this.filter.Q.value = 0.8;

    const fireGain = ctx.createGain();
    fireGain.gain.value = 0.5;
    this.oscFire = ctx.createOscillator();
    this.oscFire.type = 'sawtooth';
    this.oscFire.frequency.value = 53;
    this.oscFire.connect(fireGain);

    const subGain = ctx.createGain();
    subGain.gain.value = 0.55;
    this.oscSub = ctx.createOscillator();
    this.oscSub.type = 'square';
    this.oscSub.frequency.value = 26.5;
    this.oscSub.connect(subGain);

    const mix = ctx.createGain();
    mix.gain.value = 0.5;
    fireGain.connect(mix);
    subGain.connect(mix);
    mix.connect(shaper);
    shaper.connect(this.filter);
    this.filter.connect(this.master);

    const noise = ctx.createBufferSource();
    noise.buffer = noiseBuffer(ctx);
    noise.loop = true;
    this.noiseFilter = ctx.createBiquadFilter();
    this.noiseFilter.type = 'bandpass';
    this.noiseFilter.frequency.value = 400;
    this.noiseFilter.Q.value = 0.6;
    this.noiseGain = ctx.createGain();
    this.noiseGain.gain.value = 0;
    noise.connect(this.noiseFilter);
    this.noiseFilter.connect(this.noiseGain);
    this.noiseGain.connect(this.master);

    this.oscFire.start();
    this.oscSub.start();
    noise.start();
  }

  setEnabled(on: boolean): void {
    this.enabled = on;
    if (on) this.ensureStarted();
    this.applyGain();
  }

  setVolume(v: number): void {
    this.volume = clamp(v, 0, 1);
    this.applyGain();
  }

  /** Call every frame with the live RPM (→ 0 when stopped). */
  update(rpmActual: number): void {
    this.lastRpm = rpmActual;
    if (!this.ctx || !this.enabled) return;
    const t = this.ctx.currentTime;
    const f = clamp((Math.max(rpmActual, 1) / 60) * 4, 8, 700); // firing frequency
    this.oscFire.frequency.setTargetAtTime(f, t, 0.06);
    this.oscSub.frequency.setTargetAtTime(f / 2, t, 0.06);
    this.filter.frequency.setTargetAtTime(clamp(140 + rpmActual * 0.42, 140, 3400), t, 0.08);
    this.noiseFilter.frequency.setTargetAtTime(clamp(250 + rpmActual * 0.12, 250, 1600), t, 0.1);
    this.applyGain();
  }

  private applyGain(): void {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    const on = this.enabled && this.ctx.state === 'running';
    const lvl = on ? this.volume * (0.16 + 0.5 * clamp(this.lastRpm / 8000, 0, 1)) : 0;
    this.master.gain.setTargetAtTime(lvl, t, 0.09);
    this.noiseGain.gain.setTargetAtTime(on ? 0.05 * clamp(this.lastRpm / 8000, 0, 1) : 0, t, 0.12);
  }
}