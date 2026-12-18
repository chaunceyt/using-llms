// Material — base class for all materials. A plain data holder (no GPU
// behavior of its own); the renderer reads these fields each frame.
//
// clone() deep-copies Color/Vector2 values so cloned materials never share
// mutable state with the original.

import { Color } from '../math/Color.js';
import { FrontSide, NormalBlending } from '../constants.js';

let _nextId = 0;

export class Material {
  constructor() {
    this.id = _nextId++;
    this.type = 'Material';

    this.name = '';

    this.color = new Color(0xffffff);

    this.opacity = 1;
    this.transparent = false;

    this.side = FrontSide;

    this.depthTest = true;
    this.depthWrite = true;

    this.visible = true;
    this.fog = true;

    this.blending = NormalBlending;
    this.toneMapped = true;

    this.alphaTest = 0;
    this.vertexColors = false;

    // Renderer-facing flag (plain boolean, set by game code / renderer clears).
    this.needsUpdate = false;

    this.version = 0;

    this.userData = {};
  }

  setValues(values = {}) {
    for (const key of Object.keys(values)) {
      const newValue = values[key];
      const currentValue = this[key];

      if (currentValue === undefined) {
        // Unknown property — assign anyway so custom fields work
        // (ShaderMaterial-style extensions).
        this[key] = newValue;
        continue;
      }

      if (currentValue && currentValue.isColor) {
        // Color.set accepts a Color, hex number, or CSS string.
        currentValue.set(newValue);
      } else if (currentValue && currentValue.isVector2 && newValue && newValue.isVector2) {
        currentValue.copy(newValue);
      } else {
        this[key] = newValue;
      }
    }
  }

  toJSON() {
    // Minimal structural snapshot — enough for tests/debug, not full fidelity.
    const json = { metadata: { version: 4, type: 'Material', generator: 'Material.toJSON' } };
    for (const key of Object.keys(this)) {
      const value = this[key];
      if (value && value.isColor) json[key] = value.getHex();
      else if (typeof value === 'function') continue;
      else if (typeof value !== 'object' || value === null) json[key] = value;
    }
    return json;
  }

  clone() {
    return new this.constructor().copy(this);
  }

  copy(source) {
    this.name = source.name;
    this.color.copy(source.color);
    this.opacity = source.opacity;
    this.transparent = source.transparent;
    this.side = source.side;
    this.depthTest = source.depthTest;
    this.depthWrite = source.depthWrite;
    this.visible = source.visible;
    this.fog = source.fog;
    this.blending = source.blending;
    this.toneMapped = source.toneMapped;
    this.alphaTest = source.alphaTest;
    this.vertexColors = source.vertexColors;
    this.userData = JSON.parse(JSON.stringify(source.userData ?? {}));
    this.needsUpdate = true;
    return this;
  }

  dispose() {
    this.dispatchEvent({ type: 'dispose' });
  }

  // Materials are inert data in this engine; no event system (per §2.4
  // "EventDispatcher: not required"). Kept as a no-op for API compatibility.
  dispatchEvent() {}

  addEventListener() {}
  removeEventListener() {}
}

Material.prototype.isMaterial = true;