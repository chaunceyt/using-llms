// Shared PBR material registry. All engine parts draw from this pool so
// geometries and materials are shared across instances (performance), and
// transparency / clipping modes can be applied channel-wide in one place.

import * as THREE from 'three';

export type MaterialChannel =
  | 'blockAluminum' // cylinder banks + crankcase
  | 'castAluminum' // oil pan, misc castings
  | 'crankSteel'
  | 'pistonAluminum'
  | 'ringSteel'
  | 'rodSteel'
  | 'bearingBronze'
  | 'valveSteel'
  | 'exhaustValveSteel'
  | 'springSteel'
  | 'camSteel'
  | 'coverPaint' // valve covers (clearcoat)
  | 'intakeAluminum'
  | 'exhaustIron'
  | 'flywheelSteel'
  | 'rubberBlack'
  | 'gasketDark'
  | 'flame'; // additive combustion glow (handled by FX, registered here for clipping)

export type MaterialRegistry = Record<MaterialChannel, THREE.Material>;

export function createMaterials(): MaterialRegistry {
  const std = (
    color: number,
    metalness: number,
    roughness: number,
    extra: Partial<THREE.MeshStandardMaterialParameters> = {},
  ): THREE.MeshStandardMaterial =>
    new THREE.MeshStandardMaterial({ color, metalness, roughness, ...extra });

  return {
    blockAluminum: std(0xb9bec6, 0.85, 0.42),
    castAluminum: std(0x8b9098, 0.8, 0.55),
    crankSteel: std(0xa7acb3, 1.0, 0.25),
    pistonAluminum: std(0xdadde2, 0.85, 0.3),
    ringSteel: std(0x35383d, 1.0, 0.45),
    rodSteel: std(0xaeb3ba, 1.0, 0.33),
    bearingBronze: std(0x9a7b4f, 0.9, 0.4),
    valveSteel: std(0xc6cad0, 1.0, 0.18),
    exhaustValveSteel: std(0x9d8878, 1.0, 0.3),
    springSteel: std(0x71767e, 0.95, 0.4),
    camSteel: std(0x8f949b, 1.0, 0.3),
    coverPaint: new THREE.MeshPhysicalMaterial({
      color: 0x992222,
      metalness: 0.45,
      roughness: 0.32,
      clearcoat: 0.8,
      clearcoatRoughness: 0.25,
    }),
    intakeAluminum: std(0xc9ced6, 0.95, 0.22),
    exhaustIron: std(0x57504a, 0.75, 0.72),
    flywheelSteel: std(0x7d828a, 1.0, 0.42),
    rubberBlack: std(0x1c1d20, 0.2, 0.85),
    gasketDark: std(0x23262a, 0.3, 0.9),
    flame: new THREE.MeshBasicMaterial({
      color: 0xff7a29,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    }),
  };
}

/** Channels whose materials belong to the engine "exterior" (block group). */
export const EXTERIOR_CHANNELS: MaterialChannel[] = [
  'blockAluminum',
  'castAluminum',
  'coverPaint',
  'intakeAluminum',
  'exhaustIron',
  'gasketDark',
];

/** Channels belonging to moving internals. */
export const INTERNAL_CHANNELS: MaterialChannel[] = [
  'crankSteel',
  'pistonAluminum',
  'ringSteel',
  'rodSteel',
  'bearingBronze',
  'valveSteel',
  'exhaustValveSteel',
  'springSteel',
  'camSteel',
  'flywheelSteel',
  'rubberBlack',
];