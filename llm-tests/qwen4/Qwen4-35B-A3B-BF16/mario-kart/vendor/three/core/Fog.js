// Fog — linear fog: nothing within `near`, fully fogged at `far`.
// The renderer mixes fragment color toward fog.color with
// smoothstep(near, far, viewDepth).

import { Color } from '../math/Color.js';

export class Fog {
  constructor(color = 0xffffff, near = 1, far = 1000) {
    this.isFog = true;
    this.name = '';
    this.color = new Color(color);
    this.near = near;
    this.far = far;
  }

  clone() {
    return new Fog(this.color, this.near, this.far);
  }

  toJSON() {
    return { type: 'Fog', color: this.color.getHex(), near: this.near, far: this.far };
  }
}