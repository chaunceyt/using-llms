// ShaderMaterial — raw custom GLSL. vertexShader/fragmentShader strings,
// uniforms as a plain object of {value: ...} entries (numbers, Vector2/3,
// Color, Texture). Built-in attributes (position, normal, uv, color) are
// bound automatically. `lights` is NOT supported — custom shaders get no
// light uniforms. fog defaults to false (Three.js parity).

import { Material } from './Material.js';
import { NormalBlending } from '../constants.js';

export class ShaderMaterial extends Material {
  constructor(parameters) {
    super();
    this.type = 'ShaderMaterial';

    this.vertexShader = null;
    this.fragmentShader = null;

    this.uniforms = {};

    this.defines = null;

    this.fog = false; // Three.js default — ShaderMaterial does NOT get fog uniforms
    this.lights = false; // not supported by this renderer
    this.uniformsNeedUpdate = false;

    this.transparent = false;
    this.blending = NormalBlending;
    this.depthWrite = true;
    this.depthTest = true;

    if (parameters) this.setValues(parameters);
  }

  copy(source) {
    super.copy(source);
    this.fragmentShader = source.fragmentShader;
    this.vertexShader = source.vertexShader;
    this.uniforms = ShaderMaterial.copyUniforms(source.uniforms);
    this.defines = source.defines ? { ...source.defines } : null;
    this.fog = source.fog;
    this.lights = false;
    this.uniformsNeedUpdate = false;
    this.transparent = source.transparent;
    this.blending = source.blending;
    this.depthWrite = source.depthWrite;
    this.depthTest = source.depthTest;
    return this;
  }

  // Clone uniform holders (Three.js semantics): values with a .clone method
  // (Color, Vector2/3, Matrix3/4, Texture, ...) are deep-copied; scalars and
  // plain data are copied by reference/value. Holder keys (normally 'value')
  // are preserved, so dst[u] stays {value: ...}.
  static copyUniforms(srcUniforms) {
    const dst = {};
    for (const u in srcUniforms) {
      dst[u] = {};
      for (const p in srcUniforms[u]) {
        const property = srcUniforms[u][p];
        if (property && typeof property.clone === 'function') {
          dst[u][p] = property.clone();
        } else {
          dst[u][p] = property;
        }
      }
    }
    return dst;
  }

  // Override: base clone() calls `new this.constructor().copy(this)` —
  // works here too (constructor is arg-less-safe), but keep explicit for
  // clarity and to avoid the base copy() running before shaders exist.
  clone() {
    return new ShaderMaterial().copy(this);
  }
}