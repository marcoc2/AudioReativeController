// Buffer A holds the cubes, four texels each: 0 where it is and how big, 1 how it is turned, 2 whether it is part of
// the word (0..1), which note of the chord it wears, its flash, how far across the word it is, 3 its jump.
// Buffer B is the picture in linear light; the image pass adds the glow.

#include "fly.glsl"
uniform float u_chord = 12721.0;
uniform float u_since = 0.6;
uniform float u_next = 0.0;
uniform float u_next_t = -1000.0;
uniform float u_gather = 0.75;
uniform float u_flats = 0.0;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_snare_n = 0.0;
uniform float u_crash_t = 9.0;
uniform float u_kicks = 0.0;
uniform float u_snares = 0.0;
uniform float u_hats = 0.0;
uniform float u_steps = 16.0;
uniform float u_bar = 2.0;

const float TAU = 6.2831853;
const int CUBES = 360;
const int WIDE = 120;                   // cubes to a row of the buffer
const float FAR = 30.0;                 // the camera from the word
const float HALF = 9.7;                 // units from the middle of the frame to its short edge, at the word

ivec2 cell(int i, int k) { return ivec2(i % WIDE, (i / WIDE) * 4 + k); }

float hash1(float n) { return fract(sin(n * 12.9898 + 4.1) * 43758.5453); }

vec3 turned(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
vec4 turn(vec3 axis, float a) { return vec4(axis * sin(a * 0.5), cos(a * 0.5)); }
vec4 both(vec4 a, vec4 b) { return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }

int noteOf(float packed_, int k) {      // the k-th note of a packed chord, -1: it has no such note
    int v = int(packed_ + 0.5), n = v % 128, at[3] = int[3]((v / 128) % 32, (v / 4096) % 32, (v / 131072) % 32);
    if (n == 0) return -1;
    for (int i = 0; i < k; i++) { if (i > 2 || at[i] == 0) return -1; n += at[i]; }
    return n;
}
