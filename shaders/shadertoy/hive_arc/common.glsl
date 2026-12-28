// The comb: cells one unit apart, pointed end up, and the note each one stands for.
#include "opart.glsl"

const int WRAP = 32;                       // the buffer keeps one texel a cell, over and over every WRAP cells

vec2 centre(ivec2 c) { return vec2(float(c.x) + 0.5 * float(c.y), 0.8660254 * float(c.y)); }
ivec2 cellAt(vec2 p) {
    float r = p.y / 0.8660254, q = p.x - 0.5 * r;
    vec3 f = vec3(q, r, -q - r), n = floor(f + 0.5), d = abs(n - f);
    if (d.x > d.y && d.x > d.z) n.x = -n.y - n.z; else if (d.y > d.z) n.y = -n.x - n.z;
    return ivec2(n.xy);
}
// how far from its middle, 0.5 on the wall
float hexD(vec2 p) { p = abs(p); return max(p.x, 0.5 * p.x + 0.8660254 * p.y); }

// one cell to the right is a fifth up, one up to the right a major third: any major or minor chord is three cells that touch
int noteOfCell(ivec2 c) { int n = 7 * c.x + 4 * c.y; return n - 12 * int(floor(float(n) / 12.0)); }                  // GLSL's own % is undefined below 0

float hash2(ivec2 c, float k) { vec3 p = fract(vec3(float(c.x), float(c.y), k) * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float lidded(ivec2 c) { return step(hash2(c, 3.0), 0.42); }                          // closed with wax when it comes into sight
float honeyed(ivec2 c) { return step(0.80, hash2(c, 3.0)); }                         // honey, no larva
// a lid's life: 0 closed, to 1 it tears, to 1.5 it is open, to 2 the wax grows back; how open that is
float openOf(float x) { return x <= 1.0 ? x : 1.0 - smoothstep(1.5, 2.0, x); }
// where the camera is over the comb
vec2 travel(float bar) { return vec2(0.55 * sin(bar * 0.7854), 1.25 * bar); }
