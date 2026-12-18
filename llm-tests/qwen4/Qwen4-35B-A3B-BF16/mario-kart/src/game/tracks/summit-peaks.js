// Summit Peaks — Track 3 (difficulty 3). Narrow mountain switchbacks, 0.5..21.6 m.
//
// Layout sketch (x → east-ish, z → north-ish; the valley/start is at z≈156,
// the ridge runs west along z≈0..8; loop runs in point order):
//
//   z=157  VALLEY START STRAIGHT (y 0.5)  (-97,158) ==============> (42,153)
//                                                                        |
//                                          entry corner — climb begins   v
//                                     LEG A (x≈104-115, heading -z, y 4→8)
//                                                    HP1 (wide U, apex (80,12))
//                                     LEG B (x≈50-57, heading +z, y 9.6→10.6)
//                                                    HP2 (TIGHT hairpin,
//                                                    apex (37,106), R≈17)
//                                     LEG C (x≈17-21, heading -z, y 11.9→12.7)
//                                                    HP3 curl — turns west
//        RIDGE CHICANE (flowing S, A≈4 m, y 14.5→18):
//          (-26,0) → (-42,4) → (-58,0) → (-74,-4) → (-90,0) → (-106,6)
//        CREST (-145,15) y=21.6 — boost pad at t≈0.76 launches you off it
//        DESCENT (x≈-158..-174, y 21→1.4): one long flowing left sweeper
//                                                    |
//        FINAL CORNER (-136,151) => back onto the valley straight
//
//   - Narrow 12 m road; snow shoulders; two switchback hairpins + a west curl.
//   - 21 m of elevation drama: valley → climb → ridge → steep sweeper descent.
//   - The ridge chicane (a flowing S) feeds straight into the crest launch —
//     the track's signature combo (big air + save-it-or-lose-it landing).
//   - Switchback legs stay ≥30 m apart (need width+10 = 22 m); no bridges.
//   - HP2 is sampled as a true R≈17 arc at 30° steps (and its exit shoulder is
//     collinear with LEG C) so the centripetal spline follows the design radius
//     instead of cutting the shoulders.

export default {
  id: 'summit-peaks',
  name: 'Summit Peaks',
  tagline: 'Thin air, tight lines, big drops',
  theme: 'peaks',
  laps: 3,
  difficulty: 3,
  width: 12,
  points: [
    [  -97.2,  0.5,  157.4],  //  0  START LINE (t=0), valley floor
    [  -69.4,  0.5,  156.4],  //  1
    [  -41.6,  0.6,  156.4],  //  2
    [  -13.8,  0.6,  155.3],  //  3
    [   14.0,  0.7,  155.3],  //  4
    [   41.8,  0.9,  153.2],  //  5
    [   67.5,  1.5,  144.6],  //  6  entry corner — climb begins
    [   88.9,  2.6,  131.8],  //  7
    [  103.9,  4.0,  115.7],  //  8
    [  112.4,  5.4,   95.4],  //  9  LEG A (climbing, heading -z)
    [  114.6,  6.6,   72.9],  // 10
    [  110.3,  7.6,   50.5],  // 11
    [  102.8,  8.2,   28.0],  // 12
    [   93.2,  8.5,   16.3],  // 13  HP1 (wide switchback U)
    [   79.3,  8.7,   12.0],  // 14  HP1 apex
    [   65.4,  8.9,   17.3],  // 15
    [   56.8,  9.1,   30.2],  // 16  HP1 exit
    [   53.6,  9.6,   50.5],  // 17  LEG B (heading +z)
    [   51.5, 10.1,   69.7],  // 18
    [   53.6, 10.6,   89.0],  // 19
    [   51.3, 10.8,   97.5],  // 20  HP2 — TIGHT hairpin (R≈17 arc, 30° steps)
    [   45.0, 10.9,  103.9],  // 21
    [   36.5, 11.1,  106.1],  // 22  HP2 apex (drift it)
    [   27.9, 11.2,  103.9],  // 23
    [   21.6, 11.4,   97.5],  // 24
    [   19.4, 11.5,   89.0],  // 25  HP2 exit — flows straight into LEG C
    [   19.4, 11.9,   68.7],  // 26  LEG C (heading -z)
    [   18.3, 12.3,   48.3],  // 27
    [   17.2, 12.7,   28.0],  // 28
    [   12.9, 13.3,   15.2],  // 29  HP3 curl — turns west
    [   -8.4, 14.5,    0.2],  // 30
    [  -25.6, 15.1,    0.2],  // 31  RIDGE CHICANE (flowing S, A≈4 m)
    [  -41.6, 15.6,    4.5],  // 32
    [  -57.6, 16.0,    0.2],  // 33
    [  -73.7, 16.4,   -4.1],  // 34
    [  -89.7, 16.9,    0.2],  // 35
    [ -105.8, 17.8,    6.6],  // 36
    [ -124.0, 19.2,    7.7],  // 37
    [ -144.3, 21.6,   15.2],  // 38  CREST — big air at speed (pad at t≈0.76)
    [ -157.1, 20.9,   26.9],  // 39  DESCENT — long flowing left sweeper
    [ -166.7, 19.3,   44.1],  // 40
    [ -172.1, 17.1,   63.3],  // 41
    [ -173.2, 14.5,   84.7],  // 42
    [ -168.9, 11.5,  106.1],  // 43
    [ -160.3,  8.5,  125.4],  // 44
    [ -148.6,  5.7,  140.3],  // 45
    [ -135.7,  3.0,  151.0],  // 46
    [ -116.5,  1.4,  156.4],  // 47  final corner exit onto the straight
  ],
  itemBoxRows: [
    { t: 0.10, count: 5, spread: 8 },
    { t: 0.30, count: 5, spread: 8 },
    { t: 0.55, count: 5, spread: 8 },
    { t: 0.82, count: 4, spread: 7 },
  ],
  boostPads: [
    { t: 0.065, lateral: 0 },   // valley straight
    { t: 0.40, lateral: -1 },   // LEG B climb
    { t: 0.76, lateral: 0 },    // ridge — launch off the crest
    { t: 0.93, lateral: 1 },    // descent bottom, onto the final corner
  ],
};