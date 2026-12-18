// Sunset Speedway — Track 1 (difficulty 1). Rolling warm hills, flowing laps.
//
// Layout sketch (top-down, x → east-ish, z → north-ish; loop runs in point order):
//
//        z=140  START STRAIGHT (gentle climb to a CREST at x=-38, y=3.1)
//   (-150,140) ===============================================> (16,138)
//       ^                                                        |
//       | northwest                                   fast right-ish
//       | sweeper (drift                                 sweeper down
//       | section, x~-170..-186)                           the east flank
//       |                                                          |
//   (-186,52)                                                 (74,70)
//       |                                                          |
//       |             CHICANE COMBO (x 44..66, z -32..46)    (66,46)
//       |                                                          |
//   (-194,-84)                                              (58,-56)
//       |             SE sweeper -> SOUTH STRAIGHT w/ rolling    |
//       |             hills (y 1.8..2.9 around x=-76)             |
//       |                                                          |
//   HAIRPIN (157 deg R=32 bulge, apex (-181,-141))  <== (-16,-92) ... (-134,-122)
//
//   - Start straight 190 m with a 2.1 m crest at ~t=0.105 (briefly airborne at speed).
//   - Fast east sweeper -> chicane combo -> SE sweeper (flow + drift).
//   - South straight with rolling hills and a second crest at (-76,-104).
//   - Dramatic SW hairpin bulge — a 157° R≈32 arc (the signature corner, drift-heavy).
//   - West-side S sweepers carry speed back to the line.
//   - No two sections come closer than ~46 m (min needed: width+10 = 25 m).

export default {
  id: 'sunset-speedway',
  name: 'Sunset Speedway',
  tagline: 'Warm winds, fast laps',
  theme: 'sunset',
  laps: 3,
  difficulty: 1,
  width: 15,
  points: [
    [-150, 1.0, 140],  //  0  START LINE (t=0), heading +x
    [-122, 1.1, 140],  //  1
    [ -94, 1.5, 140],  //  2
    [ -66, 2.3, 140],  //  3  crest climb
    [ -38, 3.1, 140],  //  4  CREST — briefly airborne at speed
    [ -10, 2.5, 140],  //  5
    [  16, 1.9, 138],  //  6
    [  40, 1.8, 130],  //  7  east sweeper begins
    [  58, 1.9, 114],  //  8
    [  70, 2.0,  94],  //  9
    [  74, 2.1,  70],  // 10
    [  66, 2.0,  46],  // 11  chicane combo
    [  51, 1.9,  33],  // 12
    [  44, 1.8,  11],  // 13
    [  55, 1.9, -10],  // 14
    [  66, 2.1, -32],  // 15
    [  58, 2.2, -56],  // 16  SE sweeper
    [  38, 2.1, -74],  // 17
    [  12, 1.9, -86],  // 18
    [ -16, 1.8, -92],  // 19  south straight (rolling hills)
    [ -46, 2.1, -98],  // 20
    [ -76, 2.9,-104],  // 21  hill crest #2
    [-106, 2.2,-110],  // 22
    [-134, 1.6,-122],  // 23  hairpin approach
    [-160, 1.4,-138],  // 24  hairpin arc entry (R≈32, ~39° steps)
    [-181, 1.5,-141],  // 25  HAIRPIN apex (SW bulge, 157° arc R≈32)
    [-200, 1.9,-130],  // 26
    [-207, 2.1,-110],  // 27
    [-200, 2.4, -90],  // 28  west-side drift section (S sweepers)
    [-178, 2.2, -60],  // 29
    [-170, 2.0, -32],  // 30
    [-174, 1.8,  -4],  // 31
    [-184, 1.5,  24],  // 32
    [-186, 1.2,  52],  // 33
    [-178, 1.1,  82],  // 34
    [-170, 1.0, 110],  // 35  NW corner feeds the start straight
  ],
  itemBoxRows: [
    { t: 0.15, count: 5, spread: 10 },
    { t: 0.33, count: 5, spread: 10 },
    { t: 0.62, count: 5, spread: 10 },
    { t: 0.87, count: 4, spread: 9 },
  ],
  boostPads: [
    { t: 0.055, lateral: 0 },   // mid start straight — feeds the crest jump
    { t: 0.26, lateral: 2 },    // east sweeper exit
    { t: 0.52, lateral: -2 },   // south straight
    { t: 0.79, lateral: 0 },    // hairpin exit onto the west side
  ],
};