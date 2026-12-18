// CanvasTexture — Texture whose image is a 2D canvas (or any object the
// renderer can upload). Setting needsUpdate = true on construction mirrors
// Three.js: the canvas content is presumed dirty from the start.
//
// DOM-safe: if no canvas is supplied, a real <canvas> is created only when
// `document` exists (browser). In Node the texture degrades to image = null
// and the renderer substitutes a placeholder — no top-level DOM access.

import { Texture } from './Texture.js';
import {
  ClampToEdgeWrapping,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
} from '../constants.js';

export class CanvasTexture extends Texture {
  constructor(canvas, mapping = 300, // UVMapping
    wrapS = ClampToEdgeWrapping, wrapT = ClampToEdgeWrapping,
    magFilter = LinearFilter, minFilter = LinearMipmapLinearFilter,
    format = 1023, // RGBAFormat
    type = 1009, // UnsignedByteType
    anisotropy = 1, colorSpace = NoColorSpace) {
    let source = canvas;

    if (source === undefined || source === null) {
      if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
        // Browser: lazily create a 1x1 canvas so the texture is uploadable.
        source = document.createElement('canvas');
        source.width = 1;
        source.height = 1;
      } else {
        // Node (tests/headless): graceful fallback — renderer uploads a
        // placeholder for null images.
        source = null;
      }
    }

    super(source, mapping, wrapS, wrapT, magFilter, minFilter, format, type, anisotropy, colorSpace);

    this.isCanvasTexture = true;
    this.needsUpdate = true;
  }
}