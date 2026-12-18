// MeshLambertMaterial — diffuse Lambert shading with ambient/hemisphere
// contribution plus a constant emissive term.

import { Color } from '../math/Color.js';
import { Material } from './Material.js';

export class MeshLambertMaterial extends Material {
  constructor(parameters) {
    super();
    this.type = 'MeshLambertMaterial';
    this.map = null;
    this.emissive = new Color(0x000000);
    this.setValues(parameters);
  }

  copy(source) {
    super.copy(source);
    this.map = source.map ?? null;
    this.emissive.copy(source.emissive);
    return this;
  }
}