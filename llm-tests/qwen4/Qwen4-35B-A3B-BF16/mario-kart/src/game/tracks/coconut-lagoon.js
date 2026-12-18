// Coconut Lagoon — Track 2 (difficulty 2). Coastal, near-flat, water everywhere.
//
// Layout sketch (x → east-ish, z → north-ish; loop runs in point order):
//
//   z=190  START STRAIGHT, slight crest at (-22,184) y=2.0
//   (-190,190) =========================================> (9,175)
//       ^                                                     |
//       | return leg (fast flow                    EAST SWEEPER (big, fast
//       | home, x -88..-208)                            right-hander; lagoon
//       |                                                    #2 hugs its
//       |                                                     inside)
//   (-208,168)                                          (83,81)
//       |                                                     |
//   (-103,65)                                            CHICANE (x 34..69)
//       |                                                     |
//       |        BAY HAIRPIN (≈150° right,               (34,-36)
//       |        drift-heavy): big wrap around the            |
//       |        south basin — lagoon #1 fills      (7,-60) hairpin begins
//       |        its inside (def side:'left')
//       |                                                     v
//   (-76,-40) <== hairpin wraps (-22,-68) .. (-54,-62) .. exits NNE at (-74,12)
//
//   - Near-flat (y 0.6..2.0) except a crest on the start straight (airborne at speed).
//   - Water zone #1 (t 0.545..0.745, side 'left'): the bay hairpin's inside —
//     clip the apex and you're snorkeling. Water zone #2 (t 0.25..0.395, side
//     'left'): east sweeper inside. ('left' = track.js lateral<0 = the corner's
//     geometric inside on both right-handers.)
//   - Sand shoulders everywhere (theme ground = 'sand').
//   - Chicane combo mid-track; fast return leg home.
//   - Min separation between non-adjacent sections ~45 m (need width+10 = 26 m).

export default {
  id: 'coconut-lagoon',
  name: 'Coconut Lagoon',
  tagline: 'Splash and dash along the reef',
  theme: 'lagoon',
  laps: 3,
  difficulty: 2,
  width: 16,
  points: [
    [-190, 0.6, 190],  //  0  START LINE (t=0), heading +x
    [-157, 0.6, 192],  //  1
    [-123, 0.7, 192],  //  2
    [ -90, 0.9, 190],  //  3
    [ -56, 1.4, 188],  //  4  crest climb
    [ -22, 2.0, 184],  //  5  CREST — briefly airborne at speed
    [   9, 1.4, 175],  //  6
    [  38, 1.2, 159],  //  7  east sweeper begins (water #2 inside)
    [  63, 1.3, 137],  //  8
    [  82, 1.4, 112],  //  9
    [  88, 1.4,  82],  // 10
    [  69, 1.3,  56],  // 11  chicane combo
    [  49, 1.3,  43],  // 12
    [  38, 1.2,  18],  // 13
    [  45, 1.2,  -9],  // 14
    [  34, 1.3, -36],  // 15
    [   7, 1.4, -60],  // 16  bay hairpin begins (water #1 inside)
    [ -22, 1.5, -68],  // 17
    [ -54, 1.5, -62],  // 18
    [ -76, 1.4, -40],  // 19
    [ -80, 1.3, -12],  // 20
    [ -74, 1.2,  12],  // 21  hairpin exit
    [ -88, 1.1,  40],  // 22  return leg home
    [-103, 1.0,  65],  // 23
    [-130, 0.9,  81],  // 24
    [-159, 0.8,  94],  // 25
    [-184, 0.7, 114],  // 26
    [-202, 0.6, 141],  // 27
    [-208, 0.6, 168],  // 28  NW corner feeds the start straight
  ],
  itemBoxRows: [
    { t: 0.12, count: 5, spread: 11 },
    { t: 0.30, count: 5, spread: 11 },
    { t: 0.60, count: 5, spread: 11 },
    { t: 0.82, count: 4, spread: 10 },
  ],
  boostPads: [
    { t: 0.07, lateral: 0 },    // start straight — feeds the crest jump
    { t: 0.345, lateral: -2 },  // east sweeper, near the water's edge
    { t: 0.76, lateral: 0 },    // hook exit onto the return leg
    { t: 0.90, lateral: 2 },    // return leg fast section
  ],
  waterZones: [
    { t0: 0.545, t1: 0.745, side: 'left' },  // bay hairpin inside
    { t0: 0.25, t1: 0.395, side: 'left' },   // east sweeper inside
  ],
  waterLevel: 0.35,
};