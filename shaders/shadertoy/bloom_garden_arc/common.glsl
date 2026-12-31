#include "fly.glsl"
// The garden: what the song played lately, and the film of colours every point of it plays.

uniform float u_bar = 20.3;
uniform float u_memory = 0.7;
uniform float u_chord = 12848.0;
uniform float u_key = 0.0;
uniform float u_level = 0.4;
uniform float u_play = 0.4;
uniform float u_low = 0.4;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;

const float TAU = 6.2831853;
const int KEPT = 256, WIDE = 64;                                      // moments kept, SLOTS to a bar, in rows of WIDE: a small picture's buffer is small too
const float SLOTS = 64.0;
const int ROWS = KEPT / WIDE;                                         // ROWS of hits, ROWS of levels, then ROWS of film
const float LAP = 16.0;                                               // the film's length, in its own seconds

float hash2(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
