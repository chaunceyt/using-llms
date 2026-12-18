// WebGLRenderer — vendored WebGL2 renderer (CONTRACT §2.5).
//
// Pipeline per render():
//   1. update world matrices (scene + camera; camera.matrixWorldInverse kept here)
//   2. collect lights (<=8 directional, <=8 point, ambient, hemisphere)
//   3. shadow pass: one depth-only pass per shadow-casting DirectionalLight
//      into a DEPTH_COMPONENT24 framebuffer (recreated when mapSize changes)
//   4. clear (scene.background Color -> clear color; Texture -> ignored,
//      sky domes are meshes; null -> black / transparent-black with alpha)
//   5. opaque pass (renderOrder, then insertion order)
//   6. transparent pass (renderOrder, then back-to-front by view depth when
//      sortObjects is true); sprites are always in this pass, billboarded in
//      the vertex shader.
//
// Color/tone policy (§0): outputColorSpace and toneMapping are pass-through
// state only — no sRGB conversion, no tone mapping is applied. toneMappingExposure
// is stored for API parity.
//
// Mock-GL friendliness: every GL constant is read through the `gl` object
// (never hardcoded numbers), framebuffer status is compared against
// gl.FRAMEBUFFER_COMPLETE, and no shader reflection introspection is used.

import { Matrix3 } from '../math/Matrix3.js';
import { Matrix4 } from '../math/Matrix4.js';
import { Vector3 } from '../math/Vector3.js';
import { MeshBasicMaterial } from '../materials/MeshBasicMaterial.js';
import { MeshLambertMaterial } from '../materials/MeshLambertMaterial.js';
import { MeshPhongMaterial } from '../materials/MeshPhongMaterial.js';
import { MeshStandardMaterial } from '../materials/MeshStandardMaterial.js';
import { SpriteMaterial } from '../materials/SpriteMaterial.js';
import { ShaderMaterial } from '../materials/ShaderMaterial.js';
import { ProgramCache } from './ProgramCache.js';
import {
  shaderPrefix,
  buildShaderMaterialSources,
  LIT_VERTEX_SHADER,
  LIT_FRAGMENT_SHADER,
  SPRITE_VERTEX_SHADER,
  SPRITE_FRAGMENT_SHADER,
  DEPTH_VERTEX_SHADER,
  DEPTH_FRAGMENT_SHADER,
} from './glsl.js';

// Blending / side / shadow-type values are fixed by CONTRACT §2.1; kept as
// local constants so the renderer never depends on import order of constants.
const NO_BLENDING = 0;
const NORMAL_BLENDING = 1;
const ADDITIVE_BLENDING = 2;
const MULTIPLY_BLENDING = 4;
const FRONT_SIDE = 0;
const BACK_SIDE = 1;
const DOUBLE_SIDE = 2;

// Texture filter constants (CONTRACT §2.1 values).
const NEAREST_FILTER = 1003;
const LINEAR_FILTER = 1006;
const NEAREST_MIPMAP_NEAREST = 1004;
const NEAREST_MIPMAP_LINEAR = 1005;
const LINEAR_MIPMAP_NEAREST = 1007;
const LINEAR_MIPMAP_LINEAR = 1008;
const REPEAT_WRAPPING = 1000;
const MIRRORED_REPEAT_WRAPPING = 1002;

let _spriteGeometry = null;
function getSpriteGeometry() {
  if (_spriteGeometry === null) {
    // Unit quad in [-0.5, 0.5]^2, CCW, with standard UVs.
    _spriteGeometry = {
      isBufferGeometry: true,
      attributes: {
        position: {
          array: new Float32Array([
            -0.5, -0.5, 0,
            0.5, -0.5, 0,
            0.5, 0.5, 0,
            -0.5, 0.5, 0,
          ]),
          itemSize: 3,
          count: 4,
          needsUpdate: false,
        },
        uv: {
          array: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
          itemSize: 2,
          count: 4,
          needsUpdate: false,
        },
      },
      index: {
        array: new Uint16Array([0, 1, 2, 0, 2, 3]),
        itemSize: 1,
        count: 6,
      },
    };
  }
  return _spriteGeometry;
}

function getGeometryAttribute(geometry, name) {
  if (!geometry) return null;
  const attributes = geometry.attributes;
  if (attributes && attributes[name]) return attributes[name];
  if (typeof geometry.getAttribute === 'function') {
    try {
      return geometry.getAttribute(name) || null;
    } catch (err) {
      return null;
    }
  }
  return null;
}

function getGeometryIndex(geometry) {
  if (!geometry) return null;
  if (geometry.index) return geometry.index;
  if (typeof geometry.getIndex === 'function') {
    try {
      return geometry.getIndex() || null;
    } catch (err) {
      return null;
    }
  }
  return null;
}

function geometrySignature(geometry) {
  let sig = '';
  const attributes = (geometry && geometry.attributes) || {};
  for (const name of ['position', 'normal', 'uv', 'color']) {
    const attr = attributes[name];
    sig += attr ? name + ':' + (attr.count || 0) + ':' + (attr.array ? attr.array.length : 0) + ';' : '';
  }
  const index = getGeometryIndex(geometry);
  sig += '|i:' + (index && index.array ? index.array.length : 0);
  return sig;
}

function isPowerOfTwo(value) {
  return value > 0 && (value & (value - 1)) === 0;
}

export class WebGLRenderer {
  constructor(parameters = {}) {
    const {
      canvas = null,
      antialias = true,
      alpha = false,
      powerPreference = 'high-performance',
      depth = true,
      stencil = false,
      premultipliedAlpha = false,
    } = parameters;

    this.domElement = canvas;
    this._alpha = !!alpha;

    let gl = null;
    if (canvas && typeof canvas.getContext === 'function') {
      try {
        gl = canvas.getContext('webgl2', {
          alpha: this._alpha,
          depth: !!depth,
          stencil: !!stencil,
          antialias: !!antialias,
          powerPreference,
          premultipliedAlpha: !!premultipliedAlpha,
          failIfMajorPerformanceCaveat: false,
        });
      } catch (err) {
        gl = null;
      }
    }
    if (!gl) {
      throw new Error('WebGL2 not supported');
    }
    this._gl = gl;

    // ---- Public state (CONTRACT §2.5) ----
    this.autoClear = true;
    this.sortObjects = true;
    this.outputColorSpace = 'srgb'; // pass-through; no color management (§0)
    this.toneMapping = 0; // NoToneMapping; other values stored but not applied
    this.toneMappingExposure = 1;
    this.shadowMap = {
      enabled: false,
      type: 1, // PCFShadowMap
      needsUpdate: false,
      autoUpdate: true,
    };
    this.info = {
      render: { calls: 0, triangles: 0, frame: 0, points: 0, lines: 0 },
      memory: { geometries: 0, textures: 0 },
      programs: 0,
    };
    this.debug = { checkShaderErrors: true };

    // ---- Internal state ----
    this._pixelRatio = 1;
    this._width = (canvas && canvas.width) || 0;
    this._height = (canvas && canvas.height) || 0;
    this._disposed = false;

    this._programs = new ProgramCache(gl);
    this._textureCache = new WeakMap(); // Texture -> {texture, image}
    this._bufferCache = new WeakMap(); // BufferAttribute -> {buffer, array}
    this._indexCache = new WeakMap(); // geometry -> {buffer, type, length}
    this._vaoCache = new WeakMap(); // geometry -> Map<programRecord, vaoRec>
    this._placeholderTexture = null;

    this._glProgram = null; // currently bound ProgramRecord
    this._textureUnit = 0; // per-draw texture unit allocator (0..7)

    this._depthProgram = null;

    // Light staging (fixed-size arrays; <=8 directional + <=8 point).
    this._dirCount = 0;
    this._pointCount = 0;
    this._dirDirections = new Float32Array(24);
    this._dirColors = new Float32Array(24);
    this._pointPositions = new Float32Array(24);
    this._pointColors = new Float32Array(24);
    this._pointDistances = new Float32Array(8);
    this._pointDecays = new Float32Array(8);
    this._ambient = new Float32Array(3);
    this._hemiSky = new Float32Array(3);
    this._hemiGround = new Float32Array(3);

    // Shadow staging (per directional light slot).
    this._shadowEntries = []; // {light, index}
    this._shadowActive = false;
    this._shadowRecords = new WeakMap(); // light -> {texture, fbo, width, height, broken}
    this._shadowRecordList = []; // for dispose()
    this._shadowOnArr = new Array(8).fill(0);
    this._shadowMatrices = new Float32Array(8 * 16);
    this._shadowBiasArr = new Float32Array(16);
    this._shadowTexelArr = new Float32Array(16);
    this._shadowRadiusArr = new Float32Array(8);
    this._shadowTexUnits = new Array(8).fill(null);
    this._shadowFbos = new Array(8).fill(null);
    this._shadowDims = new Array(16).fill(0);
    this._lightViewProjs = [];
    for (let i = 0; i < 8; i++) this._lightViewProjs.push(new Matrix4());

    // Scratch.
    this._m3 = new Matrix3();
    this._mv = new Matrix4();
    this._tmpM4 = new Matrix4();
    this._lookM4 = new Matrix4();
    this._shadowViewInv = new Matrix4();
    this._v3 = new Vector3();
    this._v3b = new Vector3();
    this._origin = new Vector3(0, 0, 0);
    this._f16 = new Float32Array(16);
    this._f9 = new Float32Array(9);

    // Draw-order debug hook (object names drawn this frame; used by tests).
    this._drawOrder = [];

    this._animationLoopFn = null;
    this._animationLoopId = null;

    this._defaultClearColor = [0, 0, 0, this._alpha ? 0 : 1];

    // ---- Base GL state ----
    gl.clearColor(0, 0, 0, this._alpha ? 0 : 1);
    gl.clearDepth(1);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.frontFace(gl.CCW);
    gl.cullFace(gl.BACK);
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  getContext() {
    return this._gl;
  }

  getSize(target) {
    if (target && typeof target.set === 'function') target.set(this._width, this._height);
    return target;
  }

  setPixelRatio(pixelRatio) {
    const value = typeof pixelRatio === 'number' && pixelRatio > 0 ? pixelRatio : 1;
    this._pixelRatio = value;
    this.setSize(this._width, this._height, false);
  }

  setSize(width, height, updateStyle = true) {
    if (!(width > 0) || !(height > 0)) return;
    this._width = width;
    this._height = height;
    const canvas = this.domElement;
    if (canvas) {
      canvas.width = Math.max(1, Math.floor(width * this._pixelRatio));
      canvas.height = Math.max(1, Math.floor(height * this._pixelRatio));
      if (updateStyle !== false && canvas.style) {
        canvas.style.width = width + 'px';
        canvas.style.height = height + 'px';
      }
    }
    const gl = this._gl;
    gl.viewport(0, 0, canvas ? canvas.width : width, canvas ? canvas.height : height);
  }

  setClearColor(color, alpha = 1) {
    let r = 0;
    let g = 0;
    let b = 0;
    if (typeof color === 'number') {
      r = ((color >> 16) & 255) / 255;
      g = ((color >> 8) & 255) / 255;
      b = (color & 255) / 255;
    } else if (color && typeof color.r === 'number') {
      r = color.r;
      g = color.g;
      b = color.b;
    }
    this._defaultClearColor = [r, g, b, alpha];
  }

  clear(color = true, depth = true, stencil = false) {
    const gl = this._gl;
    let bits = 0;
    if (color) bits |= gl.COLOR_BUFFER_BIT;
    if (depth) bits |= gl.DEPTH_BUFFER_BIT;
    if (stencil) bits |= gl.STENCIL_BUFFER_BIT;
    if (bits) gl.clear(bits);
  }

  setAnimationLoop(fn) {
    this._animationLoopFn = fn || null;
    if (this._animationLoopId !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this._animationLoopId);
      this._animationLoopId = null;
    }
    if (fn && typeof requestAnimationFrame === 'function') {
      const loop = (time) => {
        this._animationLoopId = requestAnimationFrame(loop);
        if (this._animationLoopFn) this._animationLoopFn(time);
      };
      this._animationLoopId = requestAnimationFrame(loop);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this.setAnimationLoop(null);
    this._programs.dispose();
    for (const record of this._shadowRecordList) {
      this._deleteShadowRecord(record);
    }
    this._shadowRecordList.length = 0;
    this.info.programs = 0;
  }

  // -------------------------------------------------------------------------
  // Render
  // -------------------------------------------------------------------------

  render(scene, camera) {
    if (this._disposed || !scene || !camera) return;
    const gl = this._gl;

    // World matrices.
    scene.updateMatrixWorld();
    camera.updateMatrixWorld();
    camera.matrixWorldInverse.copy(camera.matrixWorld).invert();

    // Per-frame counters.
    this.info.render.calls = 0;
    this.info.render.triangles = 0;
    this.info.render.frame++;
    this._drawOrder.length = 0;

    this._collectLights(scene);
    this._renderShadowPass(scene);

    // Force scene-uniform re-upload for the main pass (light/fog state may
    // have changed since last frame even when the program is reused).
    this._glProgram = null;

    this._updateClearColor(scene);
    if (this.autoClear) {
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    }

    // Collect draw items.
    const opaque = [];
    const transparent = [];
    scene.traverseVisible((object) => {
      if (object.isMesh || object.isSprite) {
        const material = object.material;
        if (!material || Array.isArray(material) || material.visible === false) return;
        if (object.isSprite) {
          transparent.push({ object, material, depth: this._viewDepth(object, camera) });
          return;
        }
        const geometry = object.geometry;
        if (!geometry) return;
        const position = getGeometryAttribute(geometry, 'position');
        if (!position || !position.array) return;
        if (material.transparent === true) {
          transparent.push({ object, material, depth: this._viewDepth(object, camera) });
        } else {
          opaque.push({ object, material, depth: 0 });
        }
      }
    });

    if (this.sortObjects) {
      opaque.sort((a, b) => a.object.renderOrder - b.object.renderOrder);
      transparent.sort((a, b) => (a.object.renderOrder - b.object.renderOrder) || (b.depth - a.depth));
    }

    for (let i = 0; i < opaque.length; i++) {
      this._renderObject(opaque[i].object, opaque[i].material, camera, scene, false);
    }
    for (let i = 0; i < transparent.length; i++) {
      this._renderObject(transparent[i].object, transparent[i].material, camera, scene, true);
    }
  }

  _viewDepth(object, camera) {
    this._v3.setFromMatrixPosition(object.matrixWorld);
    this._v3.applyMatrix4(camera.matrixWorldInverse);
    return -this._v3.z;
  }

  _updateClearColor(scene) {
    const gl = this._gl;
    const background = scene.background;
    if (background && background.isColor === true) {
      gl.clearColor(background.r, background.g, background.b, this._alpha ? 0 : 1);
    } else if (background && (background.image !== undefined || background.wrapS !== undefined)) {
      // Texture background: not supported (sky domes are scene meshes per
      // contract). Keep the current clear color.
    } else {
      const c = this._defaultClearColor;
      gl.clearColor(c[0], c[1], c[2], c[3]);
    }
  }

  // -------------------------------------------------------------------------
  // Light collection
  // -------------------------------------------------------------------------

  _collectLights(scene) {
    this._ambient.fill(0);
    this._hemiSky.fill(0);
    this._hemiGround.fill(0);
    this._dirCount = 0;
    this._pointCount = 0;
    this._shadowEntries.length = 0;

    scene.traverseVisible((node) => {
      if (!node.isLight) return;

      if (node.isAmbientLight) {
        const c = node.color;
        const i = node.intensity;
        this._ambient[0] += c.r * i;
        this._ambient[1] += c.g * i;
        this._ambient[2] += c.b * i;
        return;
      }

      if (node.isHemisphereLight) {
        const c = node.color;
        const g = node.groundColor;
        const i = node.intensity;
        this._hemiSky[0] += c.r * i;
        this._hemiSky[1] += c.g * i;
        this._hemiSky[2] += c.b * i;
        this._hemiGround[0] += g.r * i;
        this._hemiGround[1] += g.g * i;
        this._hemiGround[2] += g.b * i;
        return;
      }

      if (node.isDirectionalLight) {
        if (this._dirCount >= 8) return;
        const index = this._dirCount++;

        this._v3.setFromMatrixPosition(node.matrixWorld);
        const target = node.target;
        if (target) {
          // An unparented target still honors its position (renderer-owned
          // convenience beyond Three.js, which requires adding it to the
          // scene).
          if (target.parent === null) target.updateMatrixWorld();
          this._v3b.setFromMatrixPosition(target.matrixWorld);
        } else {
          this._v3b.copy(this._origin);
        }

        let dx = this._v3.x - this._v3b.x;
        let dy = this._v3.y - this._v3b.y;
        let dz = this._v3.z - this._v3b.z;
        const lenSq = dx * dx + dy * dy + dz * dz;
        if (lenSq < 1e-12) {
          dx = 0;
          dy = 1;
          dz = 0;
        } else {
          const inv = 1 / Math.sqrt(lenSq);
          dx *= inv;
          dy *= inv;
          dz *= inv;
        }
        this._dirDirections[index * 3] = dx;
        this._dirDirections[index * 3 + 1] = dy;
        this._dirDirections[index * 3 + 2] = dz;

        const c = node.color;
        const intensity = node.intensity;
        this._dirColors[index * 3] = c.r * intensity;
        this._dirColors[index * 3 + 1] = c.g * intensity;
        this._dirColors[index * 3 + 2] = c.b * intensity;

        if (node.castShadow === true && node.shadow) {
          this._shadowEntries.push({ light: node, index });
        }
        return;
      }

      if (node.isPointLight) {
        if (this._pointCount >= 8) return;
        const index = this._pointCount++;
        this._v3.setFromMatrixPosition(node.matrixWorld);
        this._pointPositions[index * 3] = this._v3.x;
        this._pointPositions[index * 3 + 1] = this._v3.y;
        this._pointPositions[index * 3 + 2] = this._v3.z;
        const c = node.color;
        const intensity = node.intensity;
        this._pointColors[index * 3] = c.r * intensity;
        this._pointColors[index * 3 + 1] = c.g * intensity;
        this._pointColors[index * 3 + 2] = c.b * intensity;
        this._pointDistances[index] = typeof node.distance === 'number' ? node.distance : 0;
        this._pointDecays[index] = typeof node.decay === 'number' ? node.decay : 2;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Shadow pass
  // -------------------------------------------------------------------------

  _renderShadowPass(scene) {
    this._shadowActive = false;
    const entries = this._shadowEntries;
    if (this.shadowMap.enabled !== true || entries.length === 0) return;

    const gl = this._gl;
    this._shadowOnArr.fill(0);
    for (let i = 0; i < 8; i++) this._shadowTexUnits[i] = null;

    let anyUsable = false;

    for (const entry of entries) {
      const light = entry.light;
      const index = entry.index;
      if (index >= 8) continue;
      const shadow = light.shadow;
      if (!shadow || !shadow.camera) continue;

      const width = Math.max(1, Math.floor(shadow.mapSize.x || 512));
      const height = Math.max(1, Math.floor(shadow.mapSize.y || 512));

      let record = this._shadowRecords.get(light);
      if (!record || record.width !== width || record.height !== height) {
        if (record) this._deleteShadowRecord(record);
        record = this._createShadowRecord(width, height);
        this._shadowRecords.set(light, record);
        this._shadowRecordList.push(record);
      }
      if (record.broken) continue;

      // Defensive: user code may change ortho bounds at any time.
      shadow.camera.updateProjectionMatrix();

      // Shadow camera: positioned at the light, oriented toward its target.
      this._v3.setFromMatrixPosition(light.matrixWorld);
      const target = light.target;
      if (target) {
        if (target.parent === null) target.updateMatrixWorld();
        this._v3b.setFromMatrixPosition(target.matrixWorld);
      } else {
        this._v3b.copy(this._origin);
      }

      this._lookM4.lookAt(this._v3, this._v3b, light.up);
      this._lookM4.setPosition(this._v3);
      this._shadowViewInv.copy(this._lookM4).invert();

      const viewProj = this._lightViewProjs[index];
      viewProj.multiplyMatrices(shadow.camera.projectionMatrix, this._shadowViewInv);
      const e = viewProj.elements;
      for (let k = 0; k < 16; k++) this._shadowMatrices[index * 16 + k] = e[k];

      this._shadowOnArr[index] = 1;
      this._shadowBiasArr[index * 2] = typeof shadow.bias === 'number' ? shadow.bias : 0;
      this._shadowBiasArr[index * 2 + 1] = typeof shadow.normalBias === 'number' ? shadow.normalBias : 0;
      this._shadowTexelArr[index * 2] = 1 / width;
      this._shadowTexelArr[index * 2 + 1] = 1 / height;
      this._shadowRadiusArr[index] = typeof shadow.radius === 'number' ? shadow.radius : 1;
      this._shadowTexUnits[index] = record.texture;
      this._shadowFbos[index] = record.fbo;
      this._shadowDims[index * 2] = width;
      this._shadowDims[index * 2 + 1] = height;
      anyUsable = true;
    }

    if (!anyUsable) return;
    this._shadowActive = true;

    const depthProgram = this._getDepthProgram();
    const canvas = this.domElement;

    for (const entry of entries) {
      const index = entry.index;
      if (index >= 8 || this._shadowOnArr[index] !== 1) continue;

      gl.bindFramebuffer(gl.FRAMEBUFFER, this._shadowFbos[index]);
      gl.viewport(0, 0, this._shadowDims[index * 2], this._shadowDims[index * 2 + 1]);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      this._bindProgram(depthProgram);

      const viewProj = this._lightViewProjs[index];

      scene.traverseVisible((object) => {
        if (object.castShadow !== true || !object.isMesh) return;
        const geometry = object.geometry;
        const material = object.material;
        if (!geometry || !material || Array.isArray(material) || material.visible === false) return;
        const position = getGeometryAttribute(geometry, 'position');
        if (!position || !position.array) return;

        // Depth-only state: no blending, depth write on, culling per side.
        gl.disable(gl.BLEND);
        gl.enable(gl.DEPTH_TEST);
        gl.depthMask(true);
        const side = typeof material.side === 'number' ? material.side : FRONT_SIDE;
        if (side === DOUBLE_SIDE) {
          gl.disable(gl.CULL_FACE);
        } else {
          gl.enable(gl.CULL_FACE);
          gl.cullFace(side === BACK_SIDE ? gl.FRONT : gl.BACK);
        }

        this._tmpM4.multiplyMatrices(viewProj, object.matrixWorld);
        this._um4(depthProgram, 'uShadowMatrix', this._tmpM4);
        this._drawGeometry(geometry, depthProgram);
      });
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (canvas) {
      gl.viewport(0, 0, canvas.width || this._width, canvas.height || this._height);
    } else {
      gl.viewport(0, 0, this._width, this._height);
    }
  }

  _createShadowRecord(width, height) {
    const gl = this._gl;
    const record = { texture: null, fbo: null, width, height, broken: false };

    try {
      const texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(
        gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24,
        width, height, 0,
        gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null
      );
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, texture, 0);

      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);

      if (status !== gl.FRAMEBUFFER_COMPLETE) {
        // Should not happen on real hardware; degrade gracefully (no shadows
        // from this light) rather than throwing inside the render loop.
        record.broken = true;
        gl.deleteTexture(texture);
        gl.deleteFramebuffer(fbo);
        return record;
      }

      record.texture = texture;
      record.fbo = fbo;
    } catch (err) {
      record.broken = true;
    }
    return record;
  }

  _deleteShadowRecord(record) {
    const gl = this._gl;
    if (record.texture) gl.deleteTexture(record.texture);
    if (record.fbo) gl.deleteFramebuffer(record.fbo);
    record.texture = null;
    record.fbo = null;
    const i = this._shadowRecordList.indexOf(record);
    if (i !== -1) this._shadowRecordList.splice(i, 1);
  }

  _getDepthProgram() {
    if (!this._depthProgram) {
      this._depthProgram = this._programs.acquire(
        'depth',
        shaderPrefix([]) + DEPTH_VERTEX_SHADER,
        shaderPrefix([]) + DEPTH_FRAGMENT_SHADER
      );
    }
    return this._depthProgram;
  }

  // -------------------------------------------------------------------------
  // Program selection
  // -------------------------------------------------------------------------

  _getModel(material, isSprite) {
    if (isSprite || material instanceof SpriteMaterial) return 'sprite';
    if (material instanceof ShaderMaterial) return 'shader';
    if (material instanceof MeshStandardMaterial) return 'standard';
    if (material instanceof MeshPhongMaterial) return 'phong';
    if (material instanceof MeshLambertMaterial) return 'lambert';
    if (material instanceof MeshBasicMaterial) return 'basic';
    // Duck-typed fallback (e.g. a material subclass A1 did not route here).
    const name = String(material.type || (material.constructor && material.constructor.name) || '').toLowerCase();
    if (name.includes('standard')) return 'standard';
    if (name.includes('phong')) return 'phong';
    if (name.includes('lambert')) return 'lambert';
    if (name.includes('shader')) return 'shader';
    if (name.includes('sprite')) return 'sprite';
    return 'basic';
  }

  _getProgram(object, material, scene, isSprite) {
    const model = this._getModel(material, isSprite);

    if (model === 'shader') {
      const defineLines = [];
      if (material.defines) {
        for (const key in material.defines) {
          defineLines.push('#define ' + key + ' ' + material.defines[key]);
        }
      }
      const built = buildShaderMaterialSources(
        material.vertexShader || '',
        material.fragmentShader || '',
        defineLines
      );
      const fogFlag = scene.fog && material.fog === true ? (scene.fog.isFogExp2 ? 'F2' : 'F1') : 'F0';
      const key = 'shader|' + fogFlag + '|' + defineLines.join(',') + '|' +
        (material.vertexShader || '') + '|' + (material.fragmentShader || '');
      return this._programs.acquire(key, built.vertexSource, built.fragmentSource);
    }

    const useFog = !!(scene.fog && material.fog !== false);
    const fogExp2 = useFog && scene.fog.isFogExp2 === true;
    const useMap = !!material.map;
    const flat = material.flatShading === true;
    const alphaTest = typeof material.alphaTest === 'number' && material.alphaTest > 0;
    const side = typeof material.side === 'number' ? material.side : FRONT_SIDE;
    const shadows = model !== 'basic' &&
      this.shadowMap.enabled === true &&
      this._shadowEntries.length > 0 &&
      object.receiveShadow === true;
    const shadowMode = this.shadowMap.type === 0 ? 0 : (this.shadowMap.type === 1 ? 1 : 2);

    const defines = [];
    if (useFog) {
      defines.push('#define USE_FOG');
      if (fogExp2) defines.push('#define FOG_EXP2');
    }

    if (model === 'sprite') {
      const key = 'sprite|' + (useFog ? (fogExp2 ? 'f2' : 'f1') : 'f0') + '|' + (useMap ? 'm1' : 'm0');
      // Rebuild defines cleanly for the sprite (only fog/map apply).
      const spriteDefines = [];
      if (useFog) {
        spriteDefines.push('#define USE_FOG');
        if (fogExp2) spriteDefines.push('#define FOG_EXP2');
      }
      if (useMap) spriteDefines.push('#define USE_MAP');
      return this._programs.acquire(
        key,
        shaderPrefix(spriteDefines) + SPRITE_VERTEX_SHADER,
        shaderPrefix(spriteDefines) + SPRITE_FRAGMENT_SHADER
      );
    }

    if (flat) defines.push('#define FLAT_SHADED');
    if (alphaTest) defines.push('#define ALPHA_TEST');
    if (useMap) defines.push('#define USE_MAP');
    if (side === BACK_SIDE) defines.push('#define SIDE_BACK');
    if (side === DOUBLE_SIDE) defines.push('#define DOUBLE_SIDED');
    if (shadows) {
      defines.push('#define USE_SHADOWS');
      defines.push('#define SHADOW_MODE ' + shadowMode);
    }
    if (model === 'basic') defines.push('#define USE_BASIC');
    if (model === 'phong') defines.push('#define USE_PHONG');
    if (model === 'standard') defines.push('#define USE_STANDARD');

    const key = [
      model,
      useFog ? (fogExp2 ? 'f2' : 'f1') : 'f0',
      useMap ? 'm1' : 'm0',
      flat ? 'fl1' : 'fl0',
      alphaTest ? 'a1' : 'a0',
      's' + side,
      shadows ? 'sh' + shadowMode : 'sh0',
    ].join('|');

    return this._programs.acquire(
      key,
      shaderPrefix(defines) + LIT_VERTEX_SHADER,
      shaderPrefix(defines) + LIT_FRAGMENT_SHADER
    );
  }

  // -------------------------------------------------------------------------
  // Uniform plumbing
  // -------------------------------------------------------------------------

  _bindProgram(record) {
    if (this._glProgram === record) return;
    this._gl.useProgram(record.program);
    this._glProgram = record;
  }

  _useProgram(record, scene, camera) {
    if (this._glProgram === record) return;
    this._bindProgram(record);
    const gl = this._gl;

    // Camera.
    this._um4(record, 'projectionMatrix', camera.projectionMatrix);
    this._um4(record, 'viewMatrix', camera.matrixWorldInverse);
    const camPos = camera.matrixWorld.elements;
    this._u3(record, 'cameraPosition', camPos[12], camPos[13], camPos[14]);
    this._u3(record, 'uCameraPosition', camPos[12], camPos[13], camPos[14]);

    // Lights (fixed-size arrays; count uniforms gate the loops in-shader).
    this._ui(record, 'uNumDirectionalLights', this._dirCount);
    this._u3fv(record, 'uDirectionalDirections[0]', this._dirDirections);
    this._u3fv(record, 'uDirectionalColors[0]', this._dirColors);
    this._ui(record, 'uNumPointLights', this._pointCount);
    this._u3fv(record, 'uPointPositions[0]', this._pointPositions);
    this._u3fv(record, 'uPointColors[0]', this._pointColors);
    this._u1fv(record, 'uPointDistances[0]', this._pointDistances);
    this._u1fv(record, 'uPointDecays[0]', this._pointDecays);
    this._u3(record, 'uAmbientLight', this._ambient[0], this._ambient[1], this._ambient[2]);
    this._u3(record, 'uHemiSkyColor', this._hemiSky[0], this._hemiSky[1], this._hemiSky[2]);
    this._u3(record, 'uHemiGroundColor', this._hemiGround[0], this._hemiGround[1], this._hemiGround[2]);

    // Fog.
    const fog = scene.fog;
    if (fog && fog.color) {
      this._u3(record, 'uFogColor', fog.color.r, fog.color.g, fog.color.b);
      if (fog.isFogExp2 === true) {
        this._u1(record, 'uFogDensity', fog.density);
      } else {
        this._u1(record, 'uFogNear', fog.near);
        this._u1(record, 'uFogFar', fog.far);
      }
    }

    // Shadow maps (fixed texture units 8..15; material textures use 0..7).
    if (this._shadowActive) {
      for (let i = 0; i < 8; i++) {
        const on = this._shadowOnArr[i] === 1;
        this._ui(record, 'uDirectionalShadowOn[' + i + ']', on ? 1 : 0);
        if (!on) continue;
        this._um4Array(record, 'uDirectionalShadowMatrices[' + i + ']', this._shadowMatrices, i * 16);
        this._u2(record, 'uDirectionalShadowBias[' + i + ']',
          this._shadowBiasArr[i * 2], this._shadowBiasArr[i * 2 + 1]);
        this._u2(record, 'uDirectionalShadowTexel[' + i + ']',
          this._shadowTexelArr[i * 2], this._shadowTexelArr[i * 2 + 1]);
        this._u1(record, 'uDirectionalShadowRadius[' + i + ']', this._shadowRadiusArr[i]);
        const texture = this._shadowTexUnits[i];
        if (texture) {
          const unit = 8 + i;
          gl.activeTexture(gl.TEXTURE0 + unit);
          gl.bindTexture(gl.TEXTURE_2D, texture);
          this._ui(record, 'uDirectionalShadowMaps[' + i + ']', unit);
        }
      }
    }
  }

  _u1(record, name, v) {
    const loc = record.uniform(name);
    if (loc) this._gl.uniform1f(loc, v);
  }

  _ui(record, name, v) {
    const loc = record.uniform(name);
    if (loc) this._gl.uniform1i(loc, v | 0);
  }

  _u2(record, name, x, y) {
    const loc = record.uniform(name);
    if (loc) this._gl.uniform2f(loc, x, y);
  }

  _u3(record, name, x, y, z) {
    const loc = record.uniform(name);
    if (loc) this._gl.uniform3f(loc, x, y, z);
  }

  _u4(record, name, x, y, z, w) {
    const loc = record.uniform(name);
    if (loc) this._gl.uniform4f(loc, x, y, z, w);
  }

  _u1fv(record, name, array) {
    const loc = record.uniform(name);
    if (loc) this._gl.uniform1fv(loc, array);
  }

  _u3fv(record, name, array) {
    const loc = record.uniform(name);
    if (loc) this._gl.uniform3fv(loc, array);
  }

  _um4(record, name, m) {
    const loc = record.uniform(name);
    if (!loc) return;
    const e = m.elements;
    const f = this._f16;
    for (let i = 0; i < 16; i++) f[i] = e[i];
    this._gl.uniformMatrix4fv(loc, false, f);
  }

  _um4Array(record, name, array, offset) {
    const loc = record.uniform(name);
    if (!loc) return;
    const f = this._f16;
    for (let i = 0; i < 16; i++) f[i] = array[offset + i];
    this._gl.uniformMatrix4fv(loc, false, f);
  }

  _um3(record, name, m) {
    const loc = record.uniform(name);
    if (!loc) return;
    const e = m.elements;
    const f = this._f9;
    for (let i = 0; i < 9; i++) f[i] = e[i];
    this._gl.uniformMatrix3fv(loc, false, f);
  }

  // -------------------------------------------------------------------------
  // Per-object draw
  // -------------------------------------------------------------------------

  _renderObject(object, material, camera, scene, isSprite) {
    const model = this._getModel(material, isSprite);

    let geometry;
    if (isSprite) {
      geometry = getSpriteGeometry();
    } else {
      geometry = object.geometry;
      if (!geometry) return;
      const position = getGeometryAttribute(geometry, 'position');
      if (!position || !position.array) return;
    }

    const record = this._getProgram(object, material, scene, isSprite);
    this._useProgram(record, scene, camera);

    // Per-object matrices.
    this._mv.multiplyMatrices(camera.matrixWorldInverse, object.matrixWorld);
    this._m3.getNormalMatrix(object.matrixWorld);
    this._um4(record, 'modelMatrix', object.matrixWorld);
    this._um4(record, 'modelViewMatrix', this._mv);
    this._um3(record, 'normalMatrix', this._m3);

    // Texture transform (repeat/offset).
    const map = material.map || null;
    if (map && map.repeat && map.offset) {
      this._u4(record, 'uUvTransform', map.repeat.x, map.repeat.y, map.offset.x, map.offset.y);
    } else {
      this._u4(record, 'uUvTransform', 1, 1, 0, 0);
    }

    this._textureUnit = 0;

    if (model === 'shader') {
      // ShaderMaterial: only user-declared uniforms are bound. No lights,
      // no material-param magic (contract §2.3).
      const uniforms = material.uniforms;
      if (uniforms) {
        for (const name in uniforms) {
          const entry = uniforms[name];
          if (!entry || entry.value === undefined) continue;
          const loc = record.uniform(name);
          if (!loc) continue;
          this._setUniformValue(loc, entry.value);
        }
      }
    } else if (model === 'sprite') {
      const color = material.color;
      this._u3(record, 'uDiffuse',
        color ? color.r : 1, color ? color.g : 1, color ? color.b : 1);
      this._u1(record, 'uOpacity', typeof material.opacity === 'number' ? material.opacity : 1);
      const center = object.center;
      this._u2(record, 'uCenter', center ? center.x : 0.5, center ? center.y : 0.5);
      this._u1(record, 'uSpriteRotation', typeof material.rotation === 'number' ? material.rotation : 0);
      if (map) this._bindTextureUniform(record, 'uMap', map);
    } else {
      const color = material.color;
      this._u3(record, 'uDiffuse',
        color ? color.r : 1, color ? color.g : 1, color ? color.b : 1);
      this._u1(record, 'uOpacity', typeof material.opacity === 'number' ? material.opacity : 1);

      if (model !== 'basic') {
        const emissive = material.emissive;
        const ei = typeof material.emissiveIntensity === 'number' ? material.emissiveIntensity : 1;
        this._u3(record, 'uEmissive',
          (emissive ? emissive.r : 0) * ei,
          (emissive ? emissive.g : 0) * ei,
          (emissive ? emissive.b : 0) * ei);
      }
      if (model === 'phong') {
        const specular = material.specular;
        this._u3(record, 'uSpecular',
          specular ? specular.r : 0.1, specular ? specular.g : 0.1, specular ? specular.b : 0.1);
        this._u1(record, 'uShininess', typeof material.shininess === 'number' ? material.shininess : 30);
      }
      if (model === 'standard') {
        this._u1(record, 'uRoughness', typeof material.roughness === 'number' ? material.roughness : 1);
        this._u1(record, 'uMetalness', typeof material.metalness === 'number' ? material.metalness : 0);
      }
      if (typeof material.alphaTest === 'number' && material.alphaTest > 0) {
        this._u1(record, 'uAlphaTest', material.alphaTest);
      }
      if (map) this._bindTextureUniform(record, 'uMap', map);
    }

    this._setMaterialState(material);
    this._drawGeometry(geometry, record);
    this._drawOrder.push(object.name || object.type || 'object');
  }

  _bindTextureUniform(record, name, texture) {
    const glTex = this._getGLTexture(texture);
    if (!glTex) return;
    const gl = this._gl;
    // Material textures live on units 0..7 (shadow maps occupy 8..15).
    const unit = this._textureUnit % 8;
    this._textureUnit++;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, glTex);
    this._ui(record, name, unit);
  }

  _setUniformValue(loc, value) {
    const gl = this._gl;
    if (value === null || value === undefined) return;
    const type = typeof value;

    if (type === 'number') {
      gl.uniform1f(loc, value);
      return;
    }
    if (type === 'boolean') {
      gl.uniform1i(loc, value ? 1 : 0);
      return;
    }
    if (type !== 'object') return;

    // Matrices.
    if (value.elements) {
      const e = value.elements;
      if (e.length === 16) {
        const f = this._f16;
        for (let i = 0; i < 16; i++) f[i] = e[i];
        gl.uniformMatrix4fv(loc, false, f);
      } else if (e.length === 9) {
        const f = this._f9;
        for (let i = 0; i < 9; i++) f[i] = e[i];
        gl.uniformMatrix3fv(loc, false, f);
      }
      return;
    }

    // Textures.
    if (value.isTexture === true || value.image !== undefined || value.wrapS !== undefined) {
      const glTex = this._getGLTexture(value);
      if (!glTex) return;
      const unit = this._textureUnit % 8;
      this._textureUnit++;
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, glTex);
      gl.uniform1i(loc, unit);
      return;
    }

    // Color.
    if (typeof value.r === 'number' && typeof value.g === 'number' && typeof value.b === 'number') {
      gl.uniform3f(loc, value.r, value.g, value.b);
      return;
    }

    // Vectors.
    if (typeof value.x === 'number') {
      if (typeof value.w === 'number') {
        gl.uniform4f(loc, value.x, value.y, value.z, value.w);
      } else if (typeof value.z === 'number') {
        gl.uniform3f(loc, value.x, value.y, value.z);
      } else {
        gl.uniform2f(loc, value.x, value.y);
      }
      return;
    }

    // Plain arrays.
    if (Array.isArray(value)) {
      if (value.length === 16) {
        const f = this._f16;
        for (let i = 0; i < 16; i++) f[i] = value[i];
        gl.uniformMatrix4fv(loc, false, f);
      } else if (value.length === 9) {
        const f = this._f9;
        for (let i = 0; i < 9; i++) f[i] = value[i];
        gl.uniformMatrix3fv(loc, false, f);
      } else if (value.length === 4) {
        gl.uniform4f(loc, value[0], value[1], value[2], value[3]);
      } else if (value.length === 3) {
        gl.uniform3f(loc, value[0], value[1], value[2]);
      } else if (value.length === 2) {
        gl.uniform2f(loc, value[0], value[1]);
      } else if (value.length > 1) {
        gl.uniform1fv(loc, value);
      } else if (value.length === 1) {
        gl.uniform1f(loc, value[0]);
      }
    }
  }

  _setMaterialState(material) {
    const gl = this._gl;

    const blending = typeof material.blending === 'number' ? material.blending : NORMAL_BLENDING;
    const transparent = material.transparent === true;
    if (!transparent || blending === NO_BLENDING) {
      gl.disable(gl.BLEND);
    } else {
      gl.enable(gl.BLEND);
      if (blending === ADDITIVE_BLENDING) {
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      } else if (blending === MULTIPLY_BLENDING) {
        gl.blendFunc(gl.ZERO, gl.SRC_COLOR);
      } else {
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      }
    }

    gl.depthMask(material.depthWrite !== false);
    if (material.depthTest === false) {
      gl.disable(gl.DEPTH_TEST);
    } else {
      gl.enable(gl.DEPTH_TEST);
    }

    const side = typeof material.side === 'number' ? material.side : FRONT_SIDE;
    if (side === DOUBLE_SIDE) {
      gl.disable(gl.CULL_FACE);
    } else {
      gl.enable(gl.CULL_FACE);
      gl.cullFace(side === BACK_SIDE ? gl.FRONT : gl.BACK);
    }
  }

  // -------------------------------------------------------------------------
  // Geometry / buffers / VAOs
  // -------------------------------------------------------------------------

  _drawGeometry(geometry, record) {
    const gl = this._gl;
    const vao = this._getVAO(geometry, record);
    if (!vao || vao.count === 0) {
      gl.bindVertexArray(null);
      return;
    }
    gl.bindVertexArray(vao.vao);
    if (vao.indexType !== null) {
      gl.drawElements(gl.TRIANGLES, vao.count, vao.indexType, 0);
    } else {
      gl.drawArrays(gl.TRIANGLES, 0, vao.count);
    }
    gl.bindVertexArray(null);
    this.info.render.calls++;
    this.info.render.triangles += Math.floor(vao.count / 3);
  }

  _getVAO(geometry, record) {
    const gl = this._gl;
    let byProgram = this._vaoCache.get(geometry);
    if (!byProgram) {
      byProgram = new Map();
      this._vaoCache.set(geometry, byProgram);
    }

    const sig = geometrySignature(geometry);
    let existing = byProgram.get(record);
    if (existing && existing.sig === sig) return existing;
    if (existing) {
      gl.deleteVertexArray(existing.vao);
      byProgram.delete(record);
    }

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    for (const name of ['position', 'normal', 'uv', 'color']) {
      const loc = record.attrib(name);
      if (loc < 0) continue;
      const attr = getGeometryAttribute(geometry, name);
      if (attr && attr.array) {
        const buffer = this._getBuffer(attr);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.enableVertexAttribArray(loc);
        const itemSize = attr.itemSize || (attr.count > 0 ? attr.array.length / attr.count : 0) || 0;
        if (itemSize > 0) {
          gl.vertexAttribPointer(loc, itemSize, gl.FLOAT, false, 0, 0);
        }
      } else if (name === 'normal') {
        // Geometry without normals: fall back to a constant up-normal so
        // lighting never produces NaNs.
        gl.disableVertexAttribArray(loc);
        gl.vertexAttrib3f(loc, 0, 1, 0);
      }
    }

    let indexType = null;
    let count = 0;
    const index = getGeometryIndex(geometry);
    if (index && index.array && index.array.length > 0) {
      const indexRec = this._getIndexBuffer(geometry, index);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexRec.buffer);
      indexType = indexRec.type;
      count = index.array.length;
    } else {
      const position = getGeometryAttribute(geometry, 'position');
      if (position && position.array) {
        const itemSize = position.itemSize || 3;
        count = Math.floor(position.array.length / itemSize);
      }
    }

    gl.bindVertexArray(null);

    existing = { vao, sig, indexType, count };
    byProgram.set(record, existing);
    return existing;
  }

  _getBuffer(attr) {
    const gl = this._gl;
    let rec = this._bufferCache.get(attr);
    if (!rec) {
      rec = { buffer: gl.createBuffer(), array: null };
      this._bufferCache.set(attr, rec);
    }
    if (rec.array !== attr.array || attr.needsUpdate === true) {
      gl.bindBuffer(gl.ARRAY_BUFFER, rec.buffer);
      gl.bufferData(gl.ARRAY_BUFFER, attr.array, gl.STATIC_DRAW);
      rec.array = attr.array;
      if (attr.needsUpdate === true) {
        try {
          attr.needsUpdate = false;
        } catch (err) {
          // Read-only needsUpdate flag: we will simply re-upload next frame.
        }
      }
    }
    return rec.buffer;
  }

  _getIndexBuffer(geometry, index) {
    const gl = this._gl;
    let rec = this._indexCache.get(geometry);
    const source = index.array;
    if (rec && rec.length === source.length && rec.sourceType === source.constructor) {
      return rec;
    }

    // Normalize to a GL-compatible index type.
    let type;
    let data;
    if (source instanceof Uint16Array) {
      type = gl.UNSIGNED_SHORT;
      data = source;
    } else if (source instanceof Uint32Array) {
      type = gl.UNSIGNED_INT;
      data = source;
    } else {
      let max = 0;
      for (let i = 0; i < source.length; i++) {
        if (source[i] > max) max = source[i];
      }
      if (max > 65535) {
        type = gl.UNSIGNED_INT;
        data = new Uint32Array(source);
      } else {
        type = gl.UNSIGNED_SHORT;
        data = new Uint16Array(source);
      }
    }

    if (!rec) {
      rec = { buffer: gl.createBuffer(), length: -1, sourceType: null, type: null };
      this._indexCache.set(geometry, rec);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, rec.buffer);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data, gl.STATIC_DRAW);
    rec.length = source.length;
    rec.sourceType = source.constructor;
    rec.type = type;
    return rec;
  }

  // -------------------------------------------------------------------------
  // Textures
  // -------------------------------------------------------------------------

  _getGLTexture(texture) {
    const gl = this._gl;
    let rec = this._textureCache.get(texture);
    if (!rec) {
      rec = { texture: null, image: null };
      this._textureCache.set(texture, rec);
    }

    const image = texture.image;
    const hasImage = image !== null && image !== undefined;
    if (!hasImage) {
      // Null-image texture (headless / not loaded yet): bind a shared 1x1
      // white placeholder so sampling never fails.
      if (!this._placeholderTexture) {
        this._placeholderTexture = this._createPlaceholderTexture();
      }
      return this._placeholderTexture;
    }

    if (rec.texture && rec.image === image && texture.needsUpdate !== true) {
      return rec.texture;
    }

    if (!rec.texture) {
      rec.texture = gl.createTexture();
    }
    gl.bindTexture(gl.TEXTURE_2D, rec.texture);

    const flipY = texture.flipY !== false;
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, flipY ? 1 : 0);

    const rawData = image.data; // DataTexture-style {data, width, height}
    let width = image.width || 0;
    let height = image.height || 0;
    if (rawData) {
      if (!width) width = 1;
      if (!height) height = 1;
      gl.texImage2D(
        gl.TEXTURE_2D, 0, gl.RGBA,
        width, height, 0,
        gl.RGBA, gl.UNSIGNED_BYTE, rawData
      );
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    }
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);

    const pot = width > 0 && height > 0 && isPowerOfTwo(width) && isPowerOfTwo(height);

    // Wrapping (REPEAT only valid for power-of-two textures).
    const wrapS = texture.wrapS;
    const wrapT = texture.wrapT;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, this._wrapToGl(wrapS, pot));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, this._wrapToGl(wrapT, pot));

    // Magnification filter.
    const magFilter = texture.magFilter === NEAREST_FILTER ? gl.NEAREST : gl.LINEAR;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, magFilter);

    // Minification filter (+ mipmaps when valid).
    const minFilterIn = typeof texture.minFilter === 'number' ? texture.minFilter : LINEAR_FILTER;
    const wantsMips = minFilterIn === NEAREST_MIPMAP_NEAREST || minFilterIn === NEAREST_MIPMAP_LINEAR ||
      minFilterIn === LINEAR_MIPMAP_NEAREST || minFilterIn === LINEAR_MIPMAP_LINEAR;
    const canMip = pot && texture.generateMipmaps !== false;

    let minFilter;
    if (wantsMips && canMip) {
      if (minFilterIn === NEAREST_MIPMAP_NEAREST) minFilter = gl.NEAREST_MIPMAP_NEAREST;
      else if (minFilterIn === NEAREST_MIPMAP_LINEAR) minFilter = gl.NEAREST_MIPMAP_LINEAR;
      else if (minFilterIn === LINEAR_MIPMAP_NEAREST) minFilter = gl.LINEAR_MIPMAP_NEAREST;
      else minFilter = gl.LINEAR_MIPMAP_LINEAR;
    } else if (minFilterIn === NEAREST_FILTER || minFilterIn === NEAREST_MIPMAP_NEAREST || minFilterIn === NEAREST_MIPMAP_LINEAR) {
      minFilter = gl.NEAREST;
    } else {
      minFilter = gl.LINEAR;
    }
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, minFilter);

    if (wantsMips && canMip) {
      gl.generateMipmap(gl.TEXTURE_2D);
    }

    texture.needsUpdate = false;
    rec.image = image;
    this.info.memory.textures++;
    return rec.texture;
  }

  _wrapToGl(wrap, pot) {
    const gl = this._gl;
    if (wrap === REPEAT_WRAPPING) return pot ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    if (wrap === MIRRORED_REPEAT_WRAPPING) return pot ? gl.MIRRORED_REPEAT : gl.CLAMP_TO_EDGE;
    return gl.CLAMP_TO_EDGE;
  }

  _createPlaceholderTexture() {
    const gl = this._gl;
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0,
      gl.RGBA, gl.UNSIGNED_BYTE,
      new Uint8Array([255, 255, 255, 255])
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return texture;
  }
}