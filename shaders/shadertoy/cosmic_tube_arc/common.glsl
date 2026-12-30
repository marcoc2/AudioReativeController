#include "fly.glsl"
// The tube: how it winds, and the camera that flies down it. Its radius is 1; z is ahead.

uniform float u_bar = 20.3;
uniform float u_pace = 4.0;
uniform float u_bend = 1.0;
uniform float u_rush_n = 0.0;
uniform float u_rush_t = 9.0;
uniform float u_chord = 12848.0;
uniform float u_key = 0.0;
uniform float u_hue = 0.74;
uniform float u_span = 0.42;
uniform float u_level = 0.3;
uniform float u_low = 0.4;

const float TAU = 6.2831853;
const float PART = 4.0;                                               // a crown of petals goes round the tube every so far
const int KEPT = 64;

float hash1(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
float hash2(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 hash32(vec2 p) { vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yzz) * q.zyx); }
float hash3(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float noise3(vec3 p) {
    vec3 i = floor(p), f = p - i; f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash3(i), hash3(i + vec3(1, 0, 0)), f.x), mix(hash3(i + vec3(0, 1, 0)), hash3(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash3(i + vec3(0, 0, 1)), hash3(i + vec3(1, 0, 1)), f.x), mix(hash3(i + vec3(0, 1, 1)), hash3(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}

float way() { return max(u_bar, 0.0) * u_pace + 5.0 * max(u_rush_n - exp(-max(u_rush_t, 0.0) / 0.35), 0.0); }      // how far down it one is
vec2 axis(float z) { return u_bend * vec2(1.25 * sin(z * 0.31) + 0.45 * sin(z * 0.67 + 1.0), 1.05 * sin(z * 0.27 + 2.0) + 0.40 * sin(z * 0.59)); }
void camera(vec2 frag, vec2 res, out vec3 ro, out vec3 rd, out mat3 axes, out float lens) {
    vec2 uv = (2.0 * frag - res) / min(res.x, res.y);
    float z = way(), roll = u_roll;
    vec3 to;
    if (flying()) { ro = flyEye(); to = flyTo(); lens = u_focal; }
    else { ro = vec3(0.30 * sin(u_bar * 0.7), 0.26 * cos(u_bar * 0.53), 0.0); to = vec3(0.0, 0.0, 2.6); lens = 1.05; roll = 0.25 * sin(u_bar * 0.4); }
    ro.z += z; to.z += z;                                             // both are given from the tube's middle
    ro.xy += axis(ro.z); to.xy += axis(to.z);
    vec3 f = normalize(to - ro), r = normalize(cross(vec3(0, 1, 0), f)), u = cross(f, r);
    float c = cos(roll), s = sin(roll);
    axes = mat3(c * r - s * u, s * r + c * u, f);
    rd = normalize(axes * vec3(uv, lens));
}
