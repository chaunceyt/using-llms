// ---------------------------------------------------------------------------
// layout.js — single source of truth for the diorama's dimensions, palette and
// timeline. Everything downstream (scene geometry, animation, preview renderer)
// reads from here so the whole piece can be re-proportioned in one place.
//
// Coordinate system:
//   +X  east  — the main avenue runs along this axis
//   +Z  south — depth / toward the default camera
//   +Y  up    — street surface is y = 0
// ---------------------------------------------------------------------------

export const BLOCK = {
  hx: 40,          // half-extent along X  (block spans x ∈ [-40, 40])
  hz: 30,          // half-extent along Z  (block spans z ∈ [-30, 30])
  top: 0,          // street surface
  bottom: -40,     // bedrock floor
};

// The cutaway: this vertical quadrant is removed so the camera (which sits in
// the +X/+Z octant) looks straight into the sliced-open corner.
export const CUT = { x: 0, z: 0 };

// Street ---------------------------------------------------------------------
export const STREET = {
  roadHalf: 7.5,        // half-width of the carriageway (z ∈ [-7.5, 7.5])
  laneOffset: 3.6,      // centre of each direction's lane
  sidewalkW: 6.5,       // sidewalk depth beyond the road edge
  curbH: 0.18,
  crosswalkX: 12,       // x position of the zebra crossing
  crosswalkW: 5.0,      // width of the crossing along X
};

// Underground levels (y of each finished floor) ------------------------------
export const LEVELS = {
  concourseFloor: -11.0,
  concourseCeil: -7.0,
  platformFloor: -21.0,
  platformCeil: -16.0,
  trackBed: -23.0,      // top of the ballast/track slab
  railTop: -22.4,
  line2Center: -30.0,   // deeper crossing line, tunnel centre-line
  line2Radius: 3.0,
};

// Main station line: an island-platform box running along X under the avenue.
export const STATION = {
  zBack: -12.0,         // far (-Z) wall of the box
  zFront: 0.0,          // near (+Z) wall — coincides with the cut plane
  platformHalf: 2.2,    // half-width of the island platform (centred on zMid)
  zMid: -6.0,           // island platform centre
};

// Vertical shaft carved from street down to the concourse at the cut corner,
// so the entrance stairs/escalators are visible through the cutaway. It sits
// in the sidewalk band, clear of the traffic lanes.
export const SHAFT = { x0: 0, x1: 7.5, z0: -14.0, z1: -6.0 };

// Timing ---------------------------------------------------------------------
// Master loop. Every periodic motion completes a whole number of cycles in
// LOOP seconds so the whole scene tiles seamlessly.
export const LOOP = 48;

export const TRAFFIC = {
  cycle: 16,            // full signal cycle (divides LOOP 3x)
  green: 8.0,
  yellow: 2.0,
  red: 6.0,
};

export const TRAIN = {
  cycle: 24,            // one arrival→dwell→departure (LOOP holds 2)
  approach: 6.0,        // travelling in from the tunnel
  dwell: 9.0,           // stopped, doors open, crowd swaps
  depart: 6.0,          // accelerating away
  // remaining 3s = tunnel clear before next train
  speed: 9.0,           // world units / s while moving
  carLen: 9.0,
  carGap: 0.6,
  cars: 4,
};

export const LINE2 = {
  cycle: 16,            // crossing train passes (LOOP holds 3)
  pass: 7.0,            // time spent traversing the visible span
  speed: 11.0,
};

// Palette --------------------------------------------------------------------
// Warm street world vs cold sub-surface world — the core colour contrast.
export const PALETTE = {
  bg: 0x05070c,
  fog: 0x070b14,

  // warm (street)
  sodium: 0xffb066,
  sodiumHot: 0xffd9a0,
  neonPink: 0xff4d9d,
  neonCyan: 0x37e0ff,
  neonAmber: 0xffa23a,
  neonGreen: 0x54ff9e,
  headlight: 0xfff2d0,
  taillight: 0xff2b2b,

  // cold (station)
  stationWhite: 0xbfe4ff,
  stationCool: 0x8fc6ff,
  stationGlow: 0xdff1ff,
  tunnelDark: 0x0a0e16,

  // materials
  asphalt: 0x14161c,
  concrete: 0x6a6f78,
  concreteDark: 0x3c4149,
  tile: 0xc9d2da,
  soilTop: 0x2a2118,
  soilClay: 0x4a3524,
  soilRock: 0x4c4a45,
  soilDeep: 0x30343c,
  brick: 0x5a3b30,
  steel: 0x8a9099,
  glass: 0x0e1620,
};

export const SOIL_BANDS = [
  // [topY, bottomY, color] — strata drawn on every vertical cut wall. Band
  // boundaries align with the station void so the carve is clean.
  [0, -2.5, 0x2e2318],     // topsoil / made ground
  [-2.5, -7.0, 0x6a4b2e],  // clay subgrade
  [-7.0, -16.0, 0x8a7452], // sandstone / silt
  [-16.0, -24.0, 0x565049], // weathered rock
  [-24.0, BLOCK.bottom, 0x2e323a], // bedrock
];