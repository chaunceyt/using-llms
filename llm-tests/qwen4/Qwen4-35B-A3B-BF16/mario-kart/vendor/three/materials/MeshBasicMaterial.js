// MeshBasicMaterial — unlit material. Color (× map) output, no lighting.

import { Material } from './Material.js';

export class MeshBasicMaterial extends Material {
  constructor(parameters) {
    super();
    this.type = 'MeshBasicMaterial';
    this.map = null;
    this.alphaTest = 0;
    this.setValues(parameters);
  }

  copy(source) {
    super.copy(source);
    this.map = source.map ?? null;
    return this;
  }
}