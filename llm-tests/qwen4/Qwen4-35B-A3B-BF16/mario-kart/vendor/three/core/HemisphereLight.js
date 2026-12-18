// HemisphereLight — sky color from above, ground color from below, blended
// by the surface normal's Y component (0.5 * N.y + 0.5), scaled by intensity.
// Note the argument order: (skyColor, groundColor, intensity), per Three.js.

import { Light } from './Light.js';
import { Color } from '../math/Color.js';

export class HemisphereLight extends Light {
  constructor(skyColor = 0xffffff, groundColor = 0xffffff, intensity = 1) {
    super(skyColor, intensity);
    this.isHemisphereLight = true;
    this.type = 'HemisphereLight';
    this.position.set(0, 1, 0);
    this.groundColor = new Color(groundColor);
  }
}