// Turbo Kart — fully synthesized audio (Agent A5), CONTRACT.md §6.4.
//
// createAudio() -> {
//   unlock(), sfx(name, opts?),
//   engine: { start(id), update(id, {speed01, drifting, boosting, offroad}), stop(id), stopAll() },
//   music(theme), stopMusic(),
//   setMasterVolume(v), setMuted(b), muted, dispose()
// }
//
// 100% WebAudio synthesis — no assets, no network. Signal chain:
//   voices -> masterGain -> compressor -> destination.
// Nothing is created or played before unlock(); unlock() is idempotent and
// safe to call repeatedly (main calls it on first user gesture).
//
// Music: lookahead-scheduled sequencer. A self-rescheduling setTimeout pump
// only decides WHEN to look ahead; all note times come from the AudioContext
// clock (no drift, no setInterval accumulation), and every scheduled node is
// .stop()ed so nothing leaks. Themes: menu | sunset | lagoon | peaks.

const BPM = 132;
const STEP_DUR = 60 / BPM / 4; // 16th note
const LOOKAHEAD = 0.2;         // seconds scheduled ahead
const PUMP_MS = 60;            // timer pump interval (timing is clock-based)
const MUSIC_GAIN = 0.22;

const midiToFreq = (m) => 440 * Math.pow(2, (m - 69) / 12);

// ---------------------------------------------------------------------------
// Music themes — data-driven patterns (16 steps per bar, 4-bar loop).
// chords: midi notes per bar (4 bars). lead: per-bar arrays of semitone
// offsets from the bar root, or -1 = rest; bass: root offsets per bar.
// drums: 16-step boolean arrays (kick / snare / hat).
// ---------------------------------------------------------------------------

const K = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0]; // kick pattern
const S = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]; // snare
const H8 = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1]; // hats on 8ths
const H16 = [1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1]; // busier hats

const THEMES = {
  // Bright I–vi–IV–V in C major, bouncy square lead.
  menu: {
    leadWave: 'square', bassWave: 'triangle', leadGain: 0.16, bassGain: 0.3,
    chords: [
      [60, 64, 67],       // C
      [57, 60, 64],       // Am
      [53, 57, 60],       // F
      [55, 59, 62],       // G
    ],
    bassRoots: [36, 33, 29, 31],
    bassSteps: [0, 3, 6, 8, 11, 14],
    // lead: arpeggio-ish 8th notes over chord tones (+12 octave)
    leadSteps: [
      [0, -1, 12, -1, 7, -1, 12, -1, 0, -1, 12, -1, 16, -1, 12, -1],
      [0, -1, 12, -1, 7, -1, 12, -1, 0, -1, 12, -1, 16, -1, 12, -1],
      [0, -1, 12, -1, 7, -1, 12, -1, 0, -1, 12, -1, 16, -1, 12, -1],
      [0, -1, 12, -1, 7, -1, 12, -1, 4, -1, 11, -1, 14, -1, 11, -1],
    ],
    drums: { kick: K, snare: S, hat: H8 },
  },

  // Warm major, mellow triangle lead with passing 9ths — sunset cruising.
  sunset: {
    leadWave: 'triangle', bassWave: 'sine', leadGain: 0.2, bassGain: 0.32,
    chords: [
      [62, 66, 69],       // D
      [59, 62, 66],       // Bm
      [55, 59, 62],       // G
      [57, 61, 64],       // A
    ],
    bassRoots: [38, 35, 31, 33],
    bassSteps: [0, 6, 8, 14],
    leadSteps: [
      [12, -1, -1, 9, -1, 7, -1, -1, 4, -1, 7, -1, -1, -1, 9, -1],
      [7, -1, -1, 4, -1, 2, -1, -1, 0, -1, 2, -1, -1, -1, 4, -1],
      [7, -1, 11, -1, -1, 7, -1, -1, 4, -1, -1, 2, -1, -1, -1, -1],
      [9, -1, -1, 4, -1, 1, -1, -1, 0, -1, 4, -1, -1, 9, -1, -1],
    ],
    drums: { kick: [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0], snare: S, hat: H8 },
  },

  // Breezy minor 7ths + FM steel-drum-ish blips — tropical lagoon.
  lagoon: {
    leadWave: 'fm', bassWave: 'sine', leadGain: 0.18, bassGain: 0.3,
    chords: [
      [57, 60, 64, 67],   // Am7
      [53, 57, 60, 64],   // Fmaj7
      [55, 59, 62, 65],   // G7 (dominant color)
      [57, 60, 64, 67],   // Am7
    ],
    bassRoots: [33, 29, 31, 33],
    bassSteps: [0, 7, 8, 10], // laid-back
    // sparse melodic blips (steel-drum hits land on off-beats)
    leadSteps: [
      [12, -1, -1, -1, 15, -1, -1, 19, -1, -1, 15, -1, -1, -1, -1, -1],
      [-1, -1, 12, -1, -1, -1, 16, -1, -1, 12, -1, -1, -1, 19, -1, -1],
      [14, -1, -1, -1, 11, -1, -1, -1, 14, -1, -1, 18, -1, -1, -1, -1],
      [-1, 12, -1, -1, -1, 15, -1, -1, 19, -1, -1, 15, -1, -1, 12, -1],
    ],
    drums: { kick: [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0], snare: [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], hat: H16 },
  },

  // Driving minor with octave bass — summit peaks aggression.
  peaks: {
    leadWave: 'sawtooth', bassWave: 'sawtooth', leadGain: 0.12, bassGain: 0.26,
    chords: [
      [57, 60, 64],       // Am
      [53, 57, 60],       // F
      [48, 52, 55],       // C (low)
      [55, 59, 62],       // G
    ],
    bassRoots: [33, 29, 36, 31],
    bassSteps: [0, 2, 4, 6, 8, 10, 12, 14], // relentless 8ths
    leadSteps: [
      [12, 12, -1, 12, -1, 15, -1, 12, -1, 12, -1, 12, 19, -1, 17, 15],
      [12, -1, 12, -1, 15, -1, 17, -1, 19, -1, 17, -1, 15, -1, 12, -1],
      [0, 0, -1, 0, -1, 3, -1, 0, -1, 0, -1, 0, 7, -1, 5, 3],
      [7, -1, 7, -1, 11, -1, 14, -1, 11, -1, 7, -1, 4, -1, 7, -1],
    ],
    drums: { kick: K, snare: S, hat: H16 },
  },
};

export function createAudio() {
  // ---- context state ---------------------------------------------------------
  let ctx = null;          // AudioContext | null (created in unlock only)
  let master = null;       // masterGain
  let comp = null;         // compressor
  let sfxBus = null;       // sfx -> master
  let engineBus = null;    // engines -> master
  let musicBus = null;     // music -> master
  let noiseBuffer = null;  // shared 1s white-noise buffer

  let unlocked = false;
  let disposed = false;
  let _muted = false;
  let _volume = 0.9;

  // engine voices by id
  const engines = new Map();

  // music state
  let musicTheme = null;
  let musicTimer = null;
  let musicStep = 0;         // global 16th-step counter
  let nextNoteTime = 0;      // audio-clock time of the next step to schedule
  let musicNodes = [];       // scheduled source nodes (for clean kill on theme change)
  let pendingTheme = null;   // theme requested before unlock; started on unlock()

  function applyMasterGain(ramp = 0.02) {
    if (!ctx || !master) return;
    const target = _muted ? 0 : _volume;
    const t = ctx.currentTime;
    master.gain.cancelScheduledValues(t);
    master.gain.setValueAtTime(master.gain.value, t);
    master.gain.linearRampToValueAtTime(target, t + ramp);
  }

  function makeNoiseBuffer() {
    const len = Math.floor(ctx.sampleRate * 1);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
    return buf;
  }

  // ---- unlock ------------------------------------------------------------------
  function unlock() {
    if (disposed) return;
    if (!ctx) {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (!AC) return; // no WebAudio — everything stays a no-op
      try {
        ctx = new AC();
      } catch {
        return;
      }
      master = ctx.createGain();
      master.gain.value = _muted ? 0 : _volume;
      comp = ctx.createDynamicsCompressor();
      comp.threshold.value = -14;
      comp.knee.value = 22;
      comp.ratio.value = 9;
      comp.attack.value = 0.004;
      comp.release.value = 0.16;
      master.connect(comp);
      comp.connect(ctx.destination);

      sfxBus = ctx.createGain();
      sfxBus.gain.value = 1;
      sfxBus.connect(master);

      engineBus = ctx.createGain();
      engineBus.gain.value = 0.5;
      engineBus.connect(master);

      musicBus = ctx.createGain();
      musicBus.gain.value = MUSIC_GAIN;
      musicBus.connect(master);

      noiseBuffer = makeNoiseBuffer();
      unlocked = true;
    }
    if (ctx.state === 'suspended') {
      ctx.resume().then(() => {
        if (!disposed && pendingTheme && !musicTheme) {
          const p = pendingTheme;
          pendingTheme = null;
          music(p);
        }
      }).catch(() => {});
    } else if (pendingTheme && !musicTheme) {
      const p = pendingTheme;
      pendingTheme = null;
      music(p);
    }
  }

  function ready() {
    // Only schedule against a RUNNING clock: scheduling into a suspended
    // context would pile up notes that all fire at once on resume.
    return unlocked && ctx && ctx.state === 'running' && !disposed;
  }

  // ---- synth helpers -------------------------------------------------------------

  // One enveloped oscillator voice. Returns the osc (caller may stop early).
  function tone(opts) {
    if (!ready()) return null;
    const t0 = opts.at ?? ctx.currentTime;
    const dur = opts.dur ?? 0.15;
    const osc = ctx.createOscillator();
    osc.type = opts.wave || 'sine';
    const f0 = opts.freq * (opts.pitch || 1);
    osc.frequency.setValueAtTime(Math.max(20, f0), t0);
    if (opts.freqEnd) {
      osc.frequency.exponentialRampToValueAtTime(
        Math.max(20, opts.freqEnd * (opts.pitch || 1)),
        t0 + dur * (opts.sweepDur ?? 1),
      );
    }
    const g = ctx.createGain();
    const peak = (opts.gain ?? 0.3);
    const atk = opts.attack ?? 0.005;
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak), t0 + atk);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);

    let node = osc;
    if (opts.filter) {
      const flt = ctx.createBiquadFilter();
      flt.type = opts.filter;
      flt.frequency.setValueAtTime(opts.filterFreq ?? 1200, t0);
      if (opts.filterFreqEnd) {
        flt.frequency.exponentialRampToValueAtTime(opts.filterFreqEnd, t0 + dur);
      }
      flt.Q.value = opts.filterQ ?? 0.8;
      node.connect(flt);
      flt.connect(g);
    } else {
      node.connect(g);
    }
    g.connect(opts.dest || sfxBus);
    osc.start(t0);
    osc.stop(t0 + dur + 0.05);
    osc.onended = () => { try { g.disconnect(); } catch { /* already gone */ } };
    if (opts.track) musicNodes.push({ node: osc, until: t0 + dur + 0.1 });
    return osc;
  }

  // Enveloped filtered noise burst.
  function noise(opts) {
    if (!ready()) return null;
    const t0 = opts.at ?? ctx.currentTime;
    const dur = opts.dur ?? 0.2;
    const src = ctx.createBufferSource();
    src.buffer = noiseBuffer;
    src.loop = true;
    src.playbackRate.value = opts.rate ?? 1;
    const flt = ctx.createBiquadFilter();
    flt.type = opts.filter || 'lowpass';
    flt.frequency.setValueAtTime(opts.filterFreq ?? 2000, t0);
    if (opts.filterFreqEnd) {
      flt.frequency.exponentialRampToValueAtTime(Math.max(40, opts.filterFreqEnd), t0 + dur);
    }
    flt.Q.value = opts.filterQ ?? 0.8;
    const g = ctx.createGain();
    const peak = opts.gain ?? 0.3;
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak), t0 + (opts.attack ?? 0.004));
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    src.connect(flt);
    flt.connect(g);
    g.connect(opts.dest || sfxBus);
    src.start(t0);
    src.stop(t0 + dur + 0.05);
    src.onended = () => { try { g.disconnect(); flt.disconnect(); } catch { /* gone */ } };
    if (opts.track) musicNodes.push({ node: src, until: t0 + dur + 0.1 });
    return src;
  }

  // Quick ascending/descending arp helper.
  function arp(t0, freqs, { step = 0.06, dur = 0.12, wave = 'square', gain = 0.22, pitch = 1 } = {}) {
    freqs.forEach((f, i) => {
      tone({ at: t0 + i * step, freq: f, dur, wave, gain, pitch });
    });
  }

  // ---- sfx -----------------------------------------------------------------------

  const SFX = {
    'menu-move'(t, o) {
      tone({ at: t, freq: 620 * o.p, dur: 0.06, wave: 'square', gain: 0.12 * o.v });
      tone({ at: t + 0.012, freq: 930 * o.p, dur: 0.05, wave: 'square', gain: 0.07 * o.v });
    },
    'menu-select'(t, o) {
      tone({ at: t, freq: 660 * o.p, dur: 0.07, wave: 'square', gain: 0.16 * o.v });
      tone({ at: t + 0.055, freq: 990 * o.p, dur: 0.1, wave: 'square', gain: 0.16 * o.v });
      tone({ at: t + 0.055, freq: 1320 * o.p, dur: 0.12, wave: 'triangle', gain: 0.1 * o.v });
    },
    'menu-back'(t, o) {
      tone({ at: t, freq: 520 * o.p, dur: 0.07, wave: 'square', gain: 0.14 * o.v });
      tone({ at: t + 0.055, freq: 350 * o.p, dur: 0.11, wave: 'square', gain: 0.14 * o.v });
    },
    countdown(t, o) {
      // 660 Hz beep
      tone({ at: t, freq: 660 * o.p, dur: 0.18, wave: 'square', gain: 0.24 * o.v });
      tone({ at: t, freq: 330 * o.p, dur: 0.18, wave: 'triangle', gain: 0.14 * o.v });
    },
    go(t, o) {
      // 880 + 1320 chord
      tone({ at: t, freq: 880 * o.p, dur: 0.5, wave: 'square', gain: 0.2 * o.v });
      tone({ at: t, freq: 1320 * o.p, dur: 0.5, wave: 'square', gain: 0.16 * o.v });
      tone({ at: t, freq: 440 * o.p, dur: 0.5, wave: 'triangle', gain: 0.16 * o.v });
      noise({ at: t, dur: 0.25, filter: 'highpass', filterFreq: 3000, gain: 0.1 * o.v });
    },
    pickup(t, o) {
      // rising arp
      arp(t, [523, 659, 784, 1047], { step: 0.045, dur: 0.09, wave: 'square', gain: 0.16 * o.v, pitch: o.p });
    },
    roulette(t, o) {
      // tick
      tone({ at: t, freq: 1500 * o.p, dur: 0.03, wave: 'square', gain: 0.1 * o.v });
      noise({ at: t, dur: 0.025, filter: 'highpass', filterFreq: 4000, gain: 0.06 * o.v });
    },
    mushroom(t, o) {
      // whoosh + rising sweep
      noise({ at: t, dur: 0.35, filter: 'bandpass', filterFreq: 500, filterFreqEnd: 3200, filterQ: 1.4, gain: 0.18 * o.v });
      tone({ at: t, freq: 300 * o.p, freqEnd: 900 * o.p, dur: 0.32, wave: 'sawtooth', gain: 0.14 * o.v, filter: 'lowpass', filterFreq: 2400 });
    },
    shell(t, o) {
      // zip
      tone({ at: t, freq: 1400 * o.p, freqEnd: 320 * o.p, dur: 0.16, wave: 'sawtooth', gain: 0.16 * o.v, filter: 'bandpass', filterFreq: 1800, filterQ: 2 });
      noise({ at: t, dur: 0.1, filter: 'highpass', filterFreq: 2500, gain: 0.08 * o.v });
    },
    banana(t, o) {
      // drop pop
      tone({ at: t, freq: 420 * o.p, freqEnd: 140 * o.p, dur: 0.12, wave: 'sine', gain: 0.26 * o.v });
      noise({ at: t + 0.02, dur: 0.07, filter: 'lowpass', filterFreq: 900, gain: 0.1 * o.v });
    },
    hit(t, o) {
      // thud + noise burst
      tone({ at: t, freq: 180 * o.p, freqEnd: 55 * o.p, dur: 0.22, wave: 'sine', gain: 0.4 * o.v });
      noise({ at: t, dur: 0.18, filter: 'lowpass', filterFreq: 2600, filterFreqEnd: 300, gain: 0.24 * o.v });
      tone({ at: t, freq: 90 * o.p, freqEnd: 45 * o.p, dur: 0.3, wave: 'triangle', gain: 0.24 * o.v });
    },
    spinout(t, o) {
      // descending wobble
      const osc = tone({ at: t, freq: 700 * o.p, freqEnd: 160 * o.p, dur: 0.7, wave: 'sawtooth', gain: 0.16 * o.v, filter: 'lowpass', filterFreq: 2000, sweepDur: 0.9 });
      if (osc && ctx) {
        const lfo = ctx.createOscillator();
        lfo.frequency.value = 11;
        const lfoGain = ctx.createGain();
        lfoGain.gain.value = 90;
        lfo.connect(lfoGain);
        lfoGain.connect(osc.frequency);
        lfo.start(t);
        lfo.stop(t + 0.75);
        lfo.onended = () => { try { lfoGain.disconnect(); } catch { /* gone */ } };
      }
      noise({ at: t, dur: 0.5, filter: 'bandpass', filterFreq: 900, filterFreqEnd: 250, filterQ: 1.2, gain: 0.1 * o.v });
    },
    boost(t, o) {
      // rising saw whoosh
      tone({ at: t, freq: 220 * o.p, freqEnd: 880 * o.p, dur: 0.4, wave: 'sawtooth', gain: 0.16 * o.v, filter: 'lowpass', filterFreq: 800, filterFreqEnd: 5200, sweepDur: 0.8 });
      noise({ at: t, dur: 0.4, filter: 'bandpass', filterFreq: 700, filterFreqEnd: 3600, filterQ: 1.1, gain: 0.14 * o.v });
      tone({ at: t + 0.02, freq: 110 * o.p, freqEnd: 220 * o.p, dur: 0.35, wave: 'square', gain: 0.1 * o.v });
    },
    star(t, o) {
      // sparkle arp (bright, high)
      arp(t, [1047, 1319, 1568, 2093, 2637], { step: 0.05, dur: 0.14, wave: 'triangle', gain: 0.16 * o.v, pitch: o.p });
      arp(t + 0.03, [1568, 2093, 2637, 3136], { step: 0.06, dur: 0.1, wave: 'sine', gain: 0.08 * o.v, pitch: o.p });
    },
    lightning(t, o) {
      // deep boom + crackle
      tone({ at: t, freq: 90 * o.p, freqEnd: 32 * o.p, dur: 0.9, wave: 'sine', gain: 0.5 * o.v });
      tone({ at: t, freq: 160 * o.p, freqEnd: 50 * o.p, dur: 0.5, wave: 'triangle', gain: 0.24 * o.v });
      noise({ at: t, dur: 0.55, filter: 'lowpass', filterFreq: 5000, filterFreqEnd: 200, gain: 0.26 * o.v });
      // crackle bursts
      for (let i = 0; i < 5; i++) {
        noise({ at: t + 0.05 + i * 0.07 + Math.random() * 0.03, dur: 0.05, filter: 'highpass', filterFreq: 3500, gain: (0.1 - i * 0.015) * o.v });
      }
    },
    lap(t, o) {
      // two-note chime
      tone({ at: t, freq: 880 * o.p, dur: 0.12, wave: 'triangle', gain: 0.22 * o.v });
      tone({ at: t + 0.11, freq: 1174 * o.p, dur: 0.22, wave: 'triangle', gain: 0.22 * o.v });
      tone({ at: t + 0.11, freq: 1760 * o.p, dur: 0.18, wave: 'sine', gain: 0.1 * o.v });
    },
    finish(t, o) {
      // fanfare arpeggio
      const notes = [523, 659, 784, 1047, 784, 1047, 1319];
      notes.forEach((f, i) => {
        tone({ at: t + i * 0.09, freq: f * o.p, dur: i === notes.length - 1 ? 0.5 : 0.13, wave: 'square', gain: 0.16 * o.v });
        tone({ at: t + i * 0.09, freq: (f / 2) * o.p, dur: 0.13, wave: 'triangle', gain: 0.1 * o.v });
      });
      noise({ at: t + 0.54, dur: 0.4, filter: 'highpass', filterFreq: 4000, gain: 0.08 * o.v });
    },
    splash(t, o) {
      // noise burst + lowpass sweep down
      noise({ at: t, dur: 0.45, filter: 'lowpass', filterFreq: 6000, filterFreqEnd: 350, gain: 0.3 * o.v });
      tone({ at: t, freq: 500 * o.p, freqEnd: 120 * o.p, dur: 0.25, wave: 'sine', gain: 0.14 * o.v });
      // droplets
      for (let i = 0; i < 4; i++) {
        tone({ at: t + 0.1 + i * 0.06, freq: (900 + Math.random() * 700) * o.p, freqEnd: 300 * o.p, dur: 0.06, wave: 'sine', gain: 0.06 * o.v });
      }
    },
    thud(t, o) {
      // low sine drop
      tone({ at: t, freq: 140 * o.p, freqEnd: 40 * o.p, dur: 0.28, wave: 'sine', gain: 0.42 * o.v });
      noise({ at: t, dur: 0.1, filter: 'lowpass', filterFreq: 700, gain: 0.14 * o.v });
    },
    hop(t, o) {
      // short blip up
      tone({ at: t, freq: 380 * o.p, freqEnd: 720 * o.p, dur: 0.09, wave: 'square', gain: 0.12 * o.v });
    },
    win(t, o) {
      // major fanfare
      const seq = [
        [523, 0], [659, 0.12], [784, 0.24], [1047, 0.36],
        [784, 0.6], [1047, 0.72], [1319, 0.84], [1568, 1.02],
      ];
      for (const [f, dt] of seq) {
        tone({ at: t + dt, freq: f * o.p, dur: dt > 0.9 ? 0.7 : 0.16, wave: 'square', gain: 0.15 * o.v });
        tone({ at: t + dt, freq: (f / 2) * o.p, dur: 0.16, wave: 'triangle', gain: 0.09 * o.v });
      }
      // timpani-ish roll
      noise({ at: t + 1.0, dur: 0.5, filter: 'lowpass', filterFreq: 300, gain: 0.16 * o.v });
      tone({ at: t + 1.02, freq: 130 * o.p, freqEnd: 65 * o.p, dur: 0.5, wave: 'sine', gain: 0.3 * o.v });
    },
    lose(t, o) {
      // sad trombone-ish slide (descending, vibrato'd)
      const notes = [
        [392, 0, 0.22], [370, 0.24, 0.22], [349, 0.48, 0.22], [311, 0.74, 0.8],
      ];
      for (const [f, dt, dur] of notes) {
        const osc = tone({ at: t + dt, freq: f * o.p, freqEnd: f * 0.985 * o.p, dur, wave: 'sawtooth', gain: 0.13 * o.v, filter: 'lowpass', filterFreq: 1100, sweepDur: 1 });
        if (osc && ctx && dur > 0.3) {
          const lfo = ctx.createOscillator();
          lfo.frequency.value = 6.5;
          const lg = ctx.createGain();
          lg.gain.value = 9;
          lfo.connect(lg); lg.connect(osc.frequency);
          lfo.start(t + dt); lfo.stop(t + dt + dur);
          lfo.onended = () => { try { lg.disconnect(); } catch { /* gone */ } };
        }
      }
    },
  };

  function sfx(name, opts = {}) {
    if (!ready()) return;
    const fn = SFX[name];
    if (!fn) return; // unknown sfx: silent no-op, never throw
    try {
      fn(ctx.currentTime + 0.001, {
        v: opts.volume !== undefined ? Math.max(0, Math.min(2, opts.volume)) : 1,
        p: opts.pitch !== undefined ? Math.max(0.25, Math.min(4, opts.pitch)) : 1,
      });
    } catch { /* audio must never break the game */ }
  }

  // ---- engine ----------------------------------------------------------------------

  function startEngine(id) {
    if (!ready() || engines.has(id)) return;
    const t = ctx.currentTime;

    const out = ctx.createGain();
    out.gain.value = 0.0001;
    out.connect(engineBus);

    // main sawtooth -> lowpass
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.value = 70;
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.value = 500;
    lp.Q.value = 1.1;
    const oscGain = ctx.createGain();
    oscGain.gain.value = 0.5;
    osc.connect(lp); lp.connect(oscGain); oscGain.connect(out);

    // vibrato LFO on pitch
    const lfo = ctx.createOscillator();
    lfo.frequency.value = 26;
    const lfoGain = ctx.createGain();
    lfoGain.gain.value = 3.5;
    lfo.connect(lfoGain); lfoGain.connect(osc.frequency);

    // boost square layer (silent until boosting)
    const sq = ctx.createOscillator();
    sq.type = 'square';
    sq.frequency.value = 140;
    const sqGain = ctx.createGain();
    sqGain.gain.value = 0.0001;
    sq.connect(sqGain); sqGain.connect(out);

    // drift skid: noise -> bandpass
    const skid = ctx.createBufferSource();
    skid.buffer = noiseBuffer;
    skid.loop = true;
    const skidFlt = ctx.createBiquadFilter();
    skidFlt.type = 'bandpass';
    skidFlt.frequency.value = 2400;
    skidFlt.Q.value = 2.2;
    const skidGain = ctx.createGain();
    skidGain.gain.value = 0.0001;
    skid.connect(skidFlt); skidFlt.connect(skidGain); skidGain.connect(out);

    // offroad rumble: noise -> lowpass
    const rumble = ctx.createBufferSource();
    rumble.buffer = noiseBuffer;
    rumble.loop = true;
    const rumbleFlt = ctx.createBiquadFilter();
    rumbleFlt.type = 'lowpass';
    rumbleFlt.frequency.value = 180;
    const rumbleGain = ctx.createGain();
    rumbleGain.gain.value = 0.0001;
    rumble.connect(rumbleFlt); rumbleFlt.connect(rumbleGain); rumbleGain.connect(out);

    osc.start(t); lfo.start(t); sq.start(t); skid.start(t); rumble.start(t);

    engines.set(id, {
      out, osc, lp, oscGain, lfo, lfoGain, sq, sqGain,
      skid, skidFlt, skidGain, rumble, rumbleFlt, rumbleGain,
      stopping: false,
    });
    // fade in
    out.gain.setValueAtTime(0.0001, t);
    out.gain.exponentialRampToValueAtTime(0.5, t + 0.12);
  }

  function stopEngine(id) {
    const e = engines.get(id);
    if (!e || e.stopping) return;
    e.stopping = true;
    engines.delete(id);
    if (!ctx) return;
    const t = ctx.currentTime;
    try {
      e.out.gain.cancelScheduledValues(t);
      e.out.gain.setValueAtTime(Math.max(0.0001, e.out.gain.value), t);
      e.out.gain.exponentialRampToValueAtTime(0.0001, t + 0.15);
    } catch { /* ignore */ }
    const stopAt = t + 0.2;
    for (const node of [e.osc, e.lfo, e.sq, e.skid, e.rumble]) {
      try { node.stop(stopAt); } catch { /* ignore */ }
    }
    e.osc.onended = () => {
      for (const n of [e.out, e.lp, e.oscGain, e.lfoGain, e.sqGain, e.skidFlt, e.skidGain, e.rumbleFlt, e.rumbleGain]) {
        try { n.disconnect(); } catch { /* ignore */ }
      }
    };
  }

  function stopAllEngines() {
    for (const id of [...engines.keys()]) stopEngine(id);
  }

  // ---- music sequencer ----------------------------------------------------------------

  function scheduleStep(theme, step, time) {
    const bar = Math.floor(step / 16) % 4;
    const s16 = step % 16;
    const t = theme;
    const chord = t.chords[bar];
    const root = t.bassRoots[bar];

    // bass
    if (t.bassSteps.includes(s16)) {
      const octave = (t === THEMES.peaks && s16 % 4 === 2) ? 12 : 0; // octave bounce on peaks
      tone({
        at: time, freq: midiToFreq(root + octave), dur: STEP_DUR * (t.bassSteps.length > 6 ? 1.6 : 2.6),
        wave: t.bassWave, gain: t.bassGain, dest: musicBus, attack: 0.008, track: true,
      });
    }

    // lead
    const leadNote = t.leadSteps[bar][s16];
    if (leadNote >= 0) {
      const freq = midiToFreq(chord[0] + leadNote);
      if (t.leadWave === 'fm') {
        // steel-drum-ish FM blip: sine carrier, sine modulator at inharmonic ratio
        const carrier = ctx.createOscillator();
        carrier.type = 'sine';
        carrier.frequency.value = freq;
        const mod = ctx.createOscillator();
        mod.type = 'sine';
        mod.frequency.value = freq * 2.76;
        const modGain = ctx.createGain();
        modGain.gain.setValueAtTime(freq * 1.6, time);
        modGain.gain.exponentialRampToValueAtTime(freq * 0.05, time + 0.22);
        mod.connect(modGain);
        modGain.connect(carrier.frequency);
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.0001, time);
        g.gain.exponentialRampToValueAtTime(t.leadGain, time + 0.006);
        g.gain.exponentialRampToValueAtTime(0.0001, time + 0.3);
        carrier.connect(g);
        g.connect(musicBus);
        carrier.start(time); mod.start(time);
        carrier.stop(time + 0.35); mod.stop(time + 0.35);
        const cleanup = [carrier, mod, modGain, g];
        carrier.onended = () => { for (const n of cleanup) { try { n.disconnect(); } catch { /* gone */ } } };
        musicNodes.push({ node: carrier, until: time + 0.45 });
        musicNodes.push({ node: mod, until: time + 0.45 });
      } else {
        tone({ at: time, freq, dur: STEP_DUR * 1.8, wave: t.leadWave, gain: t.leadGain, dest: musicBus, attack: 0.01, track: true });
      }
    }

    // drums
    const d = t.drums;
    if (d.kick[s16]) {
      tone({ at: time, freq: 150, freqEnd: 44, dur: 0.13, wave: 'sine', gain: 0.4, dest: musicBus, sweepDur: 0.6, track: true });
    }
    if (d.snare[s16]) {
      noise({ at: time, dur: 0.09, filter: 'bandpass', filterFreq: 1900, filterQ: 0.9, gain: 0.16, dest: musicBus, track: true });
    }
    if (d.hat[s16]) {
      noise({ at: time, dur: 0.03, filter: 'highpass', filterFreq: 7200, gain: 0.07, dest: musicBus, track: true });
    }
  }

  function musicPump() {
    musicTimer = null;
    if (!musicTheme || disposed) return;
    if (!ctx || ctx.state === 'closed') return;
    if (!ready()) {
      // Context temporarily suspended (e.g. hidden tab): keep the pump alive
      // but schedule nothing against a frozen clock.
      musicTimer = setTimeout(musicPump, 250);
      return;
    }
    const theme = THEMES[musicTheme];
    if (!theme) return;
    const now = ctx.currentTime;
    // Resync after a suspension gap so we never dump a burst of stale notes.
    if (nextNoteTime < now - 0.25) nextNoteTime = now + 0.05;
    // prune finished voice references (nodes already .stop()ed — nothing leaks)
    if (musicNodes.length > 0) {
      let w = 0;
      for (let i = 0; i < musicNodes.length; i++) {
        if (musicNodes[i].until >= now) musicNodes[w++] = musicNodes[i];
      }
      musicNodes.length = w;
    }
    const horizon = now + LOOKAHEAD;
    let guard = 0;
    while (nextNoteTime < horizon && guard++ < 64) {
      scheduleStep(theme, musicStep, nextNoteTime);
      nextNoteTime += STEP_DUR;
      musicStep++;
    }
    musicTimer = setTimeout(musicPump, PUMP_MS);
  }

  function killMusicNodes() {
    // Hard-stop anything already scheduled but not yet sounded (theme switch).
    if (!ctx) { musicNodes = []; return; }
    const now = ctx.currentTime;
    for (const entry of musicNodes) {
      try { entry.node.stop(now + 0.02); } catch { /* already stopped */ }
    }
    musicNodes = [];
  }

  function stopMusic() {
    if (musicTimer) { clearTimeout(musicTimer); musicTimer = null; }
    musicTheme = null;
    if (ctx && musicBus) {
      // quick fade of the bus so already-scheduled tails don't click
      const t = ctx.currentTime;
      musicBus.gain.cancelScheduledValues(t);
      musicBus.gain.setValueAtTime(musicBus.gain.value, t);
      musicBus.gain.linearRampToValueAtTime(0.0001, t + 0.12);
      killMusicNodes();
      // restore gain for the next theme after the fade
      setTimeout(() => {
        if (!ctx || ctx.state === 'closed') return;
        musicBus.gain.setValueAtTime(MUSIC_GAIN, ctx.currentTime);
      }, 160);
    }
  }

  function music(theme) {
    if (theme === null || theme === undefined || theme === '') {
      pendingTheme = null;
      stopMusic();
      return;
    }
    if (!THEMES[theme]) return;
    if (!ready()) {
      // Not unlocked yet — remember the request; unlock() starts it.
      pendingTheme = theme;
      return;
    }
    pendingTheme = null;
    if (musicTheme === theme && musicTimer !== null) return; // already playing
    stopMusic();
    musicTheme = theme;
    musicStep = 0;
    nextNoteTime = ctx.currentTime + 0.08;
    musicBus.gain.cancelScheduledValues(ctx.currentTime);
    musicBus.gain.setValueAtTime(0.0001, ctx.currentTime);
    musicBus.gain.linearRampToValueAtTime(MUSIC_GAIN, ctx.currentTime + 0.25);
    musicPump();
  }

  // ---- public API ------------------------------------------------------------------------

  // Continuous engine voice mapping (called every frame by main for 'player').
  function engineUpdate(id, o = {}) {
    const e = engines.get(id);
    if (!e || e.stopping || !ready()) return;
    const t = ctx.currentTime;
    const s01 = Math.max(0, Math.min(1, o.speed01 ?? 0));
    const boosting = !!o.boosting;
    const drifting = !!o.drifting;
    const offroad = !!o.offroad;

    // pitch: 70 Hz idle -> 220 Hz top speed (raised 22% while boosting)
    const baseFreq = 70 + s01 * 150;
    const targetFreq = baseFreq * (boosting ? 1.22 : 1);
    e.osc.frequency.setTargetAtTime(targetFreq, t, 0.06);
    e.sq.frequency.setTargetAtTime(targetFreq * 2, t, 0.06);
    e.lfo.frequency.setTargetAtTime(20 + s01 * 22, t, 0.1);
    e.lfoGain.gain.setTargetAtTime(2 + s01 * 4, t, 0.1);

    // lowpass opens with speed / boost
    e.lp.frequency.setTargetAtTime(420 + s01 * 2600 + (boosting ? 1400 : 0), t, 0.08);
    e.oscGain.gain.setTargetAtTime(0.34 + s01 * 0.3, t, 0.1);
    e.sqGain.gain.setTargetAtTime(boosting ? 0.2 : 0.0001, t, boosting ? 0.03 : 0.1);
    e.skidGain.gain.setTargetAtTime(drifting ? 0.16 + s01 * 0.1 : 0.0001, t, 0.05);
    e.skidFlt.frequency.setTargetAtTime(1800 + s01 * 1600, t, 0.1);
    e.rumbleGain.gain.setTargetAtTime(offroad ? 0.22 + s01 * 0.2 : 0.0001, t, 0.06);
    e.rumbleFlt.frequency.setTargetAtTime(140 + s01 * 120, t, 0.1);
    e.out.gain.setTargetAtTime(0.5, t, 0.1);
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    stopAllEngines();
    stopMusic();
    if (ctx) {
      try { ctx.close(); } catch { /* ignore */ }
      ctx = null;
    }
    engines.clear();
    unlocked = false;
  }

  const api = {
    unlock,
    sfx,
    engine: {
      start: startEngine,
      update: engineUpdate,
      stop: stopEngine,
      stopAll: stopAllEngines,
    },
    music,
    stopMusic,
    setMasterVolume(v) {
      _volume = Math.max(0, Math.min(1, v ?? 0));
      applyMasterGain();
    },
    setMuted(b) {
      _muted = !!b;
      applyMasterGain(0.05);
    },
    get muted() { return _muted; },
    set muted(b) { api.setMuted(b); },
    dispose,
  };

  return api;
}