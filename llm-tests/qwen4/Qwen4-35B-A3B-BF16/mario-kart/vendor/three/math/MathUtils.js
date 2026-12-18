// MathUtils — Three.js-compatible math helpers.

export const MathUtils = {
  DEG2RAD: Math.PI / 180,
  RAD2DEG: 180 / Math.PI,

  generateUUID() {
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
      const r = (Math.random() * 16) | 0;
      const v = c === 'x' ? r : (r & 0x3) | 0x8;
      return v.toString(16);
    });
  },

  clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
  },

  euclideanModulo(n, m) {
    return ((n % m) + m) % m;
  },

  mapLinear(x, a1, a2, b1, b2) {
    return b1 + (x - a1) * (b2 - b1) / (a2 - a1);
  },

  lerp(x, y, t) {
    return x + (y - x) * t;
  },

  damp(x, y, lambda, dt) {
    return MathUtils.lerp(x, y, 1 - Math.exp(-lambda * dt));
  },

  pingpong(x, length = 1) {
    return length - Math.abs(MathUtils.euclideanModulo(x, length * 2) - length);
  },

  smoothstep(x, min, max) {
    if (x <= min) return 0;
    if (x >= max) return 1;
    x = (x - min) / (max - min);
    return x * x * (3 - 2 * x);
  },

  smootherstep(x, min, max) {
    if (x <= min) return 0;
    if (x >= max) return 1;
    x = (x - min) / (max - min);
    return x * x * x * (x * (x * 6 - 15) + 10);
  },

  randInt(low, high) {
    return low + Math.floor(Math.random() * (high - low + 1));
  },

  randFloat(low, high) {
    return low + Math.random() * (high - low);
  },

  randFloatSpread(range) {
    return range * (0.5 - Math.random());
  },

  seededRandom(seed) {
    // Deterministic PRNG (mulberry32) — used for procedural layouts.
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  },

  degToRad(degrees) {
    return degrees * MathUtils.DEG2RAD;
  },

  radToDeg(radians) {
    return radians * MathUtils.RAD2DEG;
  },

  isPowerOfTwo(value) {
    return (value & (value - 1)) === 0 && value !== 0;
  },

  ceilPowerOfTwo(value) {
    return Math.pow(2, Math.ceil(Math.log(value) / Math.LN2));
  },

  floorPowerOfTwo(value) {
    return Math.pow(2, Math.floor(Math.log(value) / Math.LN2));
  },
};