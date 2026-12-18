// FogExp2 — exponential-squared fog: fogFactor = 1 - exp(-(density * depth)^2).

import { Color } from '../math/Color.js';

export class FogExp2 {
  constructor(color = 0xffffff, density = 0.00025) {
    this.isFogExp2 = true;
    this.name = '';
    this.color = new Color(color);
    this.density = density;
  }

  clone() {
    return new FogExp2(this.color, this.density);
  }

  toJSON() {
    return { type: 'FogExp2', color: this.color.getHex(), density: this.density };
  }
}