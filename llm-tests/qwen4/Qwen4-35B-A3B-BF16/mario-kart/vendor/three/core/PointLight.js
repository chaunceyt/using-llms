// PointLight — local light at its world position. No shadows (contract).
//
// Attenuation (documented choice, see also Light.js intensity notes):
//   - distance > 0: att = pow(clamp(1 - d/distance, 0, 1), decay)
//     (smooth falloff reaching exactly 0 at `distance`)
//   - distance == 0 (infinite range): att = 1 / (1 + 0.02 * d^2)
//     (gentle inverse-square-ish falloff so intensity-1 point lights stay
//     readable without washing out the scene at range).

import { Light } from './Light.js';

export class PointLight extends Light {
  constructor(color = 0xffffff, intensity = 1, distance = 0, decay = 2) {
    super(color, intensity);
    this.isPointLight = true;
    this.type = 'PointLight';
    this.distance = distance;
    this.decay = decay;
  }
}