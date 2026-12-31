#include "fly.glsl"
// The star dive: what the song played lately.

uniform float u_bar = 20.3;
uniform float u_chord = 12848.0;
uniform float u_key = 0.0;
uniform float u_level = 0.4;
uniform float u_play = 0.4;
uniform float u_low = 0.4;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_snare_n = 0.0;
uniform float u_wave = 1.0;

const float TAU = 6.2831853;
const int KEPT = 512, WIDE = 64;                                      // moments kept, SLOTS to a bar, in rows of WIDE
const float SLOTS = 64.0;
const int ROWS = KEPT / WIDE;                                         // ROWS of (chord, turns, spin, moment), ROWS of levels, then one point: the last bar seen
