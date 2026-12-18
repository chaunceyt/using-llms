// MeshPhongMaterial — Phong shading: Lambert diffuse + Blinn-Phong specular
// (specular color + shininess exponent) + emissive.

import { Color } from '../math/Color.js';
import { Material } from './Material.js';

export class MeshPhongMaterial extends Material {
  constructor(parameters) {
    super();
    this.type = 'MeshPhongMaterial';
    this.map = null;
    this.emissive = new Color(0x000000);
    this.specular = new Color(0x111111);
    this.shininess = 30;
    this.emissiveIntensity = 1;
    this.flatShading = false;
    this.setValues(parameters);
  }

  copy(source) {
    super.copy(source);
    this.map = source.map ?? null;
    this.emissive.copy(source.emissive);
    this.specular.copy(source.specular);
    this.shininess = source.shininess;
    this.emissiveIntensity = source.emissiveIntensity;
    this.flatShading = source.flatShading;
    return this;
  }
}