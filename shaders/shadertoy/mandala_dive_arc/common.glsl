// Worlds in worlds: each is a disc of radius 1 with a round door in it, and behind the door is the next one. Going in never ends.

uniform float u_bar = 20.3;
uniform float u_dives = 1.0;
uniform float u_rush_n = 0.0;
uniform float u_rush_t = 9.0;
uniform float u_chord = 12848.0;
uniform float u_key = 0.0;
uniform float u_hue = 0.74;
uniform float u_span = 0.42;

const float TAU = 6.2831853;
const float DOOR = 0.30;                                              // a door's radius, in its world
const float WIDE = 2.3;                                               // how large a world is on the screen (half short sides) as its turn begins
const int KEPT = 64;

float dived() { return max(u_bar, 0.0) * u_dives + max(u_rush_n - exp(-max(u_rush_t, 0.0) / 0.35), 0.0); }
float hash1(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
float hash2(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 hash32(vec2 p) { vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yzz) * q.zyx); }
float of(float k, float what) { return hash2(vec2(mod(k, 1024.0) + 0.5, what)); }       // what world k is like
mat2 turn(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }

vec2 doorOf(float k) { float a = TAU * (k * 0.381966 + 0.16 * of(k, 1.0)); return (0.20 + 0.10 * of(k, 2.0)) * vec2(cos(a), sin(a)); }
float leanOf(float k) { return mix(-0.75, 0.75, of(k, 3.0)); }       // how much the next world is turned
vec2 endOf(float k) {                                                 // the point all the doors within world k close in on
    vec2 p = vec2(0.0);
    for (int i = 7; i >= 0; i--) p = doorOf(k + float(i)) + DOOR * (turn(-leanOf(k + float(i))) * p);
    return p;
}
vec2 aim() { return vec2(0.26 * sin(u_bar * 0.83), 0.30 * sin(u_bar * 0.59 + 1.0)); }      // where on the screen that point is
