// DataTexture — texture backed by a raw typed-array buffer. `image` is the
// plain holder {data, width, height} the renderer uploads directly via
// texImage2D (RGBA / UNSIGNED_BYTE by default).
//
// Defaults follow Three.js: NEAREST filtering, no mipmaps, no Y flip —
// raw pixel buffers have no meaningful "top" and nearest sampling is the
// expected pairing.

import { Texture } from './Texture.js';
import {
  ClampToEdgeWrapping,
  NearestFilter,
  NoColorSpace,
  RGBAFormat,
  UnsignedByteType,
} from '../constants.js';

export class DataTexture extends Texture {
  constructor(data = null, width = 1, height = 1,
    format = RGBAFormat, type = UnsignedByteType,
    mapping = 300, // UVMapping
    wrapS = ClampToEdgeWrapping, wrapT = ClampToEdgeWrapping,
    magFilter = NearestFilter, minFilter = NearestFilter,
    flipY = false, generateMipmaps = false,
    anisotropy = 1, colorSpace = NoColorSpace) {
    super(null, mapping, wrapS, wrapT, magFilter, minFilter, format, type, anisotropy, colorSpace);

    this.isDataTexture = true;

    this.image = {
      data,
      width,
      height,
    };

    this.flipY = flipY;
    this.generateMipmaps = generateMipmaps;

    this.needsUpdate = true;
  }
}