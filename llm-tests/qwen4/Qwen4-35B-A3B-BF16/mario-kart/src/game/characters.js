// Turbo Kart — roster of 6 original characters (no Nintendo trademarks).
// Stats are 1..10 integers covering the core archetypes:
// balanced, accelerator, speedster, handler, lightweight, cruiser.
// Colors are vivid and maximally distinct so karts read instantly on track.

export const CHARACTERS = [
  {
    id: 'ruby',
    name: 'Ruby',
    archetype: 'balanced',
    color: 0xe63946, // vivid red
    accent: 0xffd166, // gold
    stats: { speed: 6, accel: 6, handling: 6, weight: 6 },
  },
  {
    id: 'volt',
    name: 'Volt',
    archetype: 'accelerator',
    color: 0xffd60a, // electric yellow
    accent: 0x2b2d42, // dark navy
    stats: { speed: 4, accel: 9, handling: 6, weight: 4 },
  },
  {
    id: 'vex',
    name: 'Vex',
    archetype: 'speedster',
    color: 0x8338ec, // ultraviolet
    accent: 0xff9f1c, // blaze orange
    stats: { speed: 9, accel: 4, handling: 5, weight: 8 },
  },
  {
    id: 'kai',
    name: 'Kai',
    archetype: 'handler',
    color: 0x00b4d8, // cyan
    accent: 0xfb8500, // orange
    stats: { speed: 5, accel: 6, handling: 9, weight: 5 },
  },
  {
    id: 'pip',
    name: 'Pip',
    archetype: 'lightweight',
    color: 0x38b000, // kelly green
    accent: 0xff5d8f, // hot pink
    stats: { speed: 3, accel: 8, handling: 8, weight: 2 },
  },
  {
    id: 'magnus',
    name: 'Magnus',
    archetype: 'cruiser',
    color: 0x1d3557, // deep navy
    accent: 0xf1faee, // chalk white
    stats: { speed: 8, accel: 3, handling: 4, weight: 10 },
  },
];

export function characterById(id) {
  return CHARACTERS.find((c) => c.id === id);
}