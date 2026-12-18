// Light — base class for all lights.
//
// INTENSITY SEMANTICS (documented per CONTRACT §2.4): light color is treated
// as linear radiance and multiplied by `intensity` on the CPU before upload.
// There is NO 1/PI normalization anywhere in the lighting models, so a
// DirectionalLight with intensity 1 hitting a white (albedo 1.0) surface
// head-on contributes exactly 1.0 to that surface. Practical tuning for this
// game (mid-gray albedo ~0.5):
//   - directional sun  ~1.4-1.8
//   - hemisphere       ~0.5-0.6
//   - ambient          ~0.2-0.35 (optional; hemisphere usually suffices)
// That combination lights a mid-gray surface to roughly 0.5-0.8 on lit faces
// without blowing out. Colors are NOT color-managed (§0): no sRGB conversion
// is applied by the renderer.

import { Object3D } from './Object3D.js';
import { Color } from '../math/Color.js';

export class Light extends Object3D {
  constructor(color = 0xffffff, intensity = 1) {
    super();
    this.isLight = true;
    this.type = 'Light';
    this.color = new Color(color);
    this.intensity = intensity;
  }

  dispose() {
    // Lights hold no GPU resources in this renderer; kept for API parity.
  }

  toJSON() {
    return {
      type: this.type,
      color: this.color.getHex(),
      intensity: this.intensity,
    };
  }
}