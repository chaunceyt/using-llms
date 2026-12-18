// AmbientLight — uniform, directionless light added to every surface.

import { Light } from './Light.js';

export class AmbientLight extends Light {
  constructor(color = 0xffffff, intensity = 1) {
    super(color, intensity);
    this.isAmbientLight = true;
    this.type = 'AmbientLight';
  }
}