// SpriteMaterial — material for Sprites (camera-facing quads).
// rotation spins the quad in screen space.

import { Material } from './Material.js';
import { NormalBlending } from '../constants.js';

export class SpriteMaterial extends Material {
  constructor(parameters) {
    super();
    this.type = 'SpriteMaterial';
    this.map = null;
    this.rotation = 0;
    // Sprites are almost always blended overlays; Three.js defaults sprites
    // to NormalBlending but keeps depthWrite true — match that.
    this.blending = NormalBlending;
    this.setValues(parameters);
  }

  copy(source) {
    super.copy(source);
    this.map = source.map ?? null;
    this.rotation = source.rotation;
    return this;
  }
}