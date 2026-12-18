// MeshStandardMaterial — physically-based material. The renderer may
// implement it as an improved Lambert/Phong hybrid, but it must respond to
// roughness/metalness plausibly (rough → matte, metal → dark tinted
// specular).

import { Color } from '../math/Color.js';
import { Material } from './Material.js';

export class MeshStandardMaterial extends Material {
  constructor(parameters) {
    super();
    this.type = 'MeshStandardMaterial';
    this.map = null;
    this.emissive = new Color(0x000000);
    this.emissiveIntensity = 1;
    this.roughness = 1;
    this.metalness = 0;
    this.flatShading = false;
    this.setValues(parameters);
  }

  copy(source) {
    super.copy(source);
    this.map = source.map ?? null;
    this.emissive.copy(source.emissive);
    this.emissiveIntensity = source.emissiveIntensity;
    this.roughness = source.roughness;
    this.metalness = source.metalness;
    this.flatShading = source.flatShading;
    return this;
  }
}