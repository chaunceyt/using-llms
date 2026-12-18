// three.module.js — engine entry point (CONTRACT §2.6).
//
// Re-exports everything from the CPU-side modules (constants, math, curves,
// geometries, materials, textures, utils — A1) plus the scene-graph core and
// the WebGL2 renderer (A2). Game code does:
//
//   import * as THREE from 'three';   // resolves via vendor/three/package.json
//
// or by direct path: import { Vector3 } from '../vendor/three/three.module.js'.
//
// NOTE: importing this module performs NO DOM access and NO GPU work — safe
// to import under Node for tests.

export * from './constants.js';

// Math
export * from './math/Vector2.js';
export * from './math/Vector3.js';
export * from './math/Color.js';
export * from './math/Euler.js';
export * from './math/Quaternion.js';
export * from './math/Matrix3.js';
export * from './math/Matrix4.js';
export * from './math/MathUtils.js';
export * from './math/Sphere.js';
export * from './math/Box3.js';

// Curves
export * from './curves/Curve.js';
export * from './curves/CatmullRomCurve3.js';

// Geometries
export * from './geometries/BufferAttribute.js';
export * from './geometries/BufferGeometry.js';
export * from './geometries/BoxGeometry.js';
export * from './geometries/PlaneGeometry.js';
export * from './geometries/SphereGeometry.js';
export * from './geometries/CylinderGeometry.js';
export * from './geometries/ConeGeometry.js';
export * from './geometries/TorusGeometry.js';
export * from './geometries/RingGeometry.js';
export * from './geometries/CircleGeometry.js';
export * from './geometries/PolyhedronGeometry.js';
export * from './geometries/TetrahedronGeometry.js';
export * from './geometries/OctahedronGeometry.js';
export * from './geometries/IcosahedronGeometry.js';
export * from './geometries/DodecahedronGeometry.js';
export * from './geometries/TubeGeometry.js';

// Materials
export * from './materials/Material.js';
export * from './materials/MeshBasicMaterial.js';
export * from './materials/MeshLambertMaterial.js';
export * from './materials/MeshPhongMaterial.js';
export * from './materials/MeshStandardMaterial.js';
export * from './materials/SpriteMaterial.js';
export * from './materials/ShaderMaterial.js';

// Textures
export * from './textures/Texture.js';
export * from './textures/CanvasTexture.js';
export * from './textures/DataTexture.js';

// Utils
export * from './utils/BufferGeometryUtils.js';

// Core scene graph + renderer (A2).
export * from './core/index.js';
export * from './renderer/index.js';