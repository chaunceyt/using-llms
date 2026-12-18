// BufferGeometryUtils.mergeGeometries — concatenate geometries into one.
//
// Supported attributes: position (required), normal, uv, color. Every input
// geometry must expose exactly the same attribute set (mismatch → descriptive
// Error); morph/skinning attributes are not supported by this engine.
//
// Index handling:
//   - all indexed        → merged index with per-geometry vertex offsets
//   - none indexed       → non-indexed result (indices concatenated as-is
//                          after offsetting nothing)
//   - mixed (robustness) → non-indexed inputs get auto-generated sequential
//                          indices (0..count-1 per geometry) so the result is
//                          indexed; documented deviation from Three.js r150+
//                          (which throws on mixed input) chosen so game code
//                          never hits a surprise exception mid-race.

import { BufferAttribute } from '../geometries/BufferAttribute.js';
import { BufferGeometry } from '../geometries/BufferGeometry.js';

const MERGED_ATTRIBUTES = ['position', 'normal', 'uv', 'color'];

function attributeSignature(geometry) {
  return MERGED_ATTRIBUTES
    .filter((name) => geometry.hasAttribute(name))
    .sort()
    .join(',');
}

export function mergeGeometries(geometries, useGroups = false) {
  if (!Array.isArray(geometries) || geometries.length === 0) {
    throw new Error('BufferGeometryUtils.mergeGeometries(): expected a non-empty array of BufferGeometry');
  }

  const first = geometries[0];
  const signature = attributeSignature(first);

  for (let i = 1; i < geometries.length; i++) {
    const other = attributeSignature(geometries[i]);
    if (other !== signature) {
      throw new Error(
        'BufferGeometryUtils.mergeGeometries(): attributes differ between geometries ' +
        `[0] has {${signature}} but [${i}] has {${other}}. All merged geometries must ` +
        'share the same attribute set (position, normal, uv, color).',
      );
    }
  }

  if (!first.hasAttribute('position')) {
    throw new Error('BufferGeometryUtils.mergeGeometries(): every geometry must have a position attribute');
  }

  const names = MERGED_ATTRIBUTES.filter((n) => first.hasAttribute(n));
  const itemSizes = {};
  for (const name of names) itemSizes[name] = first.getAttribute(name).itemSize;

  // Determine vertex/index bookkeeping.
  let mergedVertexCount = 0;
  let allIndexed = true;
  let anyIndexed = false;

  for (const geometry of geometries) {
    const count = geometry.getAttribute('position').count;
    if (geometry.index !== null) {
      anyIndexed = true;
    } else {
      allIndexed = false;
    }
    mergedVertexCount += count;
  }

  const mergedIndices = [];
  const attributeArrays = {};
  for (const name of names) {
    attributeArrays[name] = new Array(mergedVertexCount * itemSizes[name]);
  }

  const groups = useGroups ? [] : null;

  let vertexOffset = 0;
  let indexOffset = 0;

  for (let g = 0; g < geometries.length; g++) {
    const geometry = geometries[g];
    const position = geometry.getAttribute('position');
    const count = position.count;

    // Copy each attribute.
    for (const name of names) {
      const attr = geometry.getAttribute(name);
      const src = attr.array;
      const dst = attributeArrays[name];
      const length = count * itemSizes[name];
      for (let i = 0; i < length; i++) {
        dst[vertexOffset * itemSizes[name] + i] = src[i];
      }
    }

    // Indices — track the span this geometry contributes to the result.
    const indexStart = indexOffset;
    if (geometry.index !== null) {
      const src = geometry.index.array;
      for (let i = 0; i < src.length; i++) {
        mergedIndices.push(src[i] + vertexOffset);
      }
      indexOffset += src.length;
    } else if (allIndexed || anyIndexed) {
      // Non-indexed input in an indexed merge: generate sequential indices.
      for (let i = 0; i < count; i++) {
        mergedIndices.push(vertexOffset + i);
      }
      indexOffset += count;
    }

    if (groups) {
      if (allIndexed || anyIndexed) {
        groups.push([indexStart, indexOffset - indexStart, g]);
      } else {
        // Non-indexed result: groups span vertices.
        groups.push([vertexOffset, count, g]);
      }
    }

    vertexOffset += count;
  }

  const merged = new BufferGeometry();

  for (const name of names) {
    const array = new Float32Array(attributeArrays[name]);
    merged.setAttribute(name, new BufferAttribute(array, itemSizes[name]));
  }

  if (mergedIndices.length > 0) {
    // setIndex promotes to Uint32 automatically past 65535.
    merged.setIndex(mergedIndices);
  }

  if (groups) {
    for (const [start, count, materialIndex] of groups) {
      merged.addGroup(start, count, materialIndex);
    }
  }

  merged.computeBoundingBox();
  merged.computeBoundingSphere();

  return merged;
}