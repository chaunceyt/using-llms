// Texture — image wrapper with UV transform parameters. Pure data in this
// engine; the renderer uploads `image` (an HTMLCanvas/ImageBitmap/DataHolder
// with {data,width,height}) and reads wrapS/wrapT/filters/colorSpace each
// time needsUpdate is set. No DOM access at module load or construction —
// `image` stays null until the game provides one (safe in Node).

import { Matrix3 } from '../math/Matrix3.js';
import { Vector2 } from '../math/Vector2.js';
import {
  ClampToEdgeWrapping,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
} from '../constants.js';

let _nextId = 0;

export class Texture {
  constructor(image = null, mapping = 300, // UVMapping
    wrapS = ClampToEdgeWrapping, wrapT = ClampToEdgeWrapping,
    magFilter = LinearFilter, minFilter = LinearMipmapLinearFilter,
    format = 1023, // RGBAFormat
    type = 1009, // UnsignedByteType
    anisotropy = 1, colorSpace = NoColorSpace) {
    this.id = _nextId++;
    this.name = '';

    this.isTexture = true;

    this.image = image;

    this.mipmaps = [];

    this.wrapS = wrapS;
    this.wrapT = wrapT;

    this.magFilter = magFilter;
    this.minFilter = minFilter;

    this.format = format;
    this.type = type;

    this.anisotropy = anisotropy;
    this.colorSpace = colorSpace;

    this.flipY = true;
    this.generateMipmaps = true;
    this.premultiplyAlpha = false;
    this.unpackAlignment = 4;

    // UV transform.
    this.repeat = new Vector2(1, 1);
    this.offset = new Vector2(0, 0);
    this.center = new Vector2(0, 0);
    this.rotation = 0;

    this.matrixAutoUpdate = false;
    this.matrix = new Matrix3();
    this.updateMatrix();

    // Renderer-facing flags (plain booleans; renderer polls & clears).
    this.needsUpdate = false;
    this.matrixNeedsUpdate = false;

    this.version = 0;

    this.userData = {};
  }

  updateMatrix() {
    this.matrix.setUvTransform(
      this.offset.x, this.offset.y,
      this.repeat.x, this.repeat.y,
      this.rotation, this.center.x, this.center.y,
    );
    this.matrixNeedsUpdate = true;
  }

  toJSON(meta) {
    return {
      metadata: { version: 4, type: 'Texture', generator: 'Texture.toJSON' },
      uuid: this.id,
      name: this.name,
      image: null, // images are not serializable here
      repeat: this.repeat.toArray ? this.repeat.toArray() : [this.repeat.x, this.repeat.y],
      offset: this.offset.toArray ? this.offset.toArray() : [this.offset.x, this.offset.y],
      center: this.center.toArray ? this.center.toArray() : [this.center.x, this.center.y],
      rotation: this.rotation,
      wrap: [this.wrapS, this.wrapT],
      format: this.format,
      minFilter: this.minFilter,
      magFilter: this.magFilter,
      anisotropy: this.anisotropy,
      colorSpace: this.colorSpace,
      flipY: this.flipY,
    };
  }

  dispose() {
    this.dispatchEvent({ type: 'dispose' });
  }

  transformUv(uv) {
    if (this.matrixAutoUpdate === true) this.updateMatrix();
    const e = this.matrix.elements;
    const x = uv.x;
    const y = uv.y;
    uv.x = e[0] * x + e[3] * y + e[6];
    uv.y = e[1] * x + e[4] * y + e[7];
    return uv;
  }

  clone() {
    return new this.constructor().copy(this);
  }

  copy(source) {
    this.name = source.name;
    this.image = source.image;
    this.mipmaps = source.mipmaps ? source.mipmaps.slice() : [];
    this.wrapS = source.wrapS;
    this.wrapT = source.wrapT;
    this.magFilter = source.magFilter;
    this.minFilter = source.minFilter;
    this.format = source.format;
    this.type = source.type;
    this.anisotropy = source.anisotropy;
    this.colorSpace = source.colorSpace;
    this.flipY = source.flipY;
    this.generateMipmaps = source.generateMipmaps;
    this.premultiplyAlpha = source.premultiplyAlpha;
    this.unpackAlignment = source.unpackAlignment;
    this.repeat.copy(source.repeat);
    this.offset.copy(source.offset);
    this.center.copy(source.center);
    this.rotation = source.rotation;
    this.matrixAutoUpdate = source.matrixAutoUpdate;
    this.matrix.copy(source.matrix);
    this.needsUpdate = true;
    return this;
  }

  // Inert-data no-ops (no event system per §2.4).
  dispatchEvent() {}
  addEventListener() {}
  removeEventListener() {}
}

Texture.DEFAULT_IMAGE = null;