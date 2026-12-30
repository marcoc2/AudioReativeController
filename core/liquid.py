"""Whatever moves in a picture, turned into liquid metal. GPU (moderngl).

The motion of the picture (measured outside, ``core/video/liquid.py``) stirs a 2D fluid, the one of
``core/ink.py``: carried along by itself, kept curling, made free of divergence. Two things ride on it:

    matter   how much metal there is and the picture's own colours. The figures pour it in every step, so
             they stay solid; what the flow tears off them thins out as it goes
    slip     how far each point has been dragged from where it began. The metal is finely grooved, and the
             grooves are drawn where the matter came from: a gesture drags them into waves and long threads,
             and they heal back slowly

Then it is lit as metal, from above: a body in one colour where the metal is thick, only the white glint of
the grooves where it is thin. The flow has the same grid whatever the picture's size, so a draft and the
full-size video move alike.

Fire is the same thing with another matter: heat, which rises by itself, is lit where the picture moves and
smoulders where it does not, cools down to nothing, and is shown as flames over what burns, turned to embers.

Dots are a cloud in the shape of the figures. Each has a home on them, which goes where the picture goes, and
a spring that pulls it there; the fluid blows it off. A dot whose home is gone looks for another, near it
first: when the figure becomes another one, the dots of the first fly over and make the second.

Places are in units of the frame's short side, y up; speeds in those a second.
"""
from __future__ import annotations

import numpy as np

from core.ink import JACOBI, STEP, _CARRY, _FREE, _HEAD, _PRESS, _SHARP, _SPREAD, _VS

BURSTS = 4
SPARKS = 1024

_PUSH = _HEAD + """
uniform sampler2D flow, motion;    // motion: the picture's (velocity, how sure), rows from the top
uniform sampler2D matter;
uniform float push, grip, whirl, still, lift;       // lift: how hard the matter rises (fire)
const int BURSTS = 4;
uniform int bursts;
uniform vec4 burst[BURSTS];        // where, how wide, how hard outwards
uniform vec4 splash;               // how hard, its seed
out vec2 o;
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.0), f.x), f.y);
}
float curl(vec2 q, vec2 e) {
    return (texture(flow, q + vec2(e.x, 0.0)).y - texture(flow, q - vec2(e.x, 0.0)).y
          - texture(flow, q + vec2(0.0, e.y)).x + texture(flow, q - vec2(0.0, e.y)).x) * 0.5;
}
void main() {
    vec2 e = 1.0 / vec2(textureSize(flow, 0)), p = uv * A, v = texture(flow, uv).xy;
    float h = A.x * e.x, w = curl(uv, e) / h;
    vec2 g = vec2(abs(curl(uv + vec2(e.x, 0.0), e)) - abs(curl(uv - vec2(e.x, 0.0), e)),
                  abs(curl(uv + vec2(0.0, e.y), e)) - abs(curl(uv - vec2(0.0, e.y), e)));
    g /= length(g) + 1e-4;
    v += dt * whirl * h * w * vec2(g.y, -g.x);
    v *= exp(-dt * still);
    vec3 m = texture(motion, vec2(uv.x, 1.0 - uv.y)).xyz;
    v = mix(v, m.xy * push, clamp(m.z * grip, 0.0, 1.0));
    if (lift > 0.0) v.y += dt * lift * min(textureLod(matter, uv, 2.0).a, 1.3);
    for (int i = 0; i < bursts; i++) {
        vec2 d = p - burst[i].xy;
        float s = burst[i].z * burst[i].z;
        v += d / burst[i].z * burst[i].w * exp(-dot(d, d) / s);
    }
    if (splash.x > 0.0) {                                             // a whirl here, another there: a splash has no one way
        vec2 q = p * 7.0 + splash.y * 17.3, k = vec2(0.05, 0.0);
        vec2 way = vec2(noise(q + k.yx) - noise(q - k.yx), noise(q - k) - noise(q + k)) / 0.1;
        v += way * splash.x * smoothstep(0.02, 0.3, m.z + 0.25 * splash.z);
    }
    o = v;
}
"""
_POUR = _HEAD + """
uniform sampler2D matter, picture;                                    // picture: rows from the top
uniform float rate;
out vec4 o;
void main() {
    vec4 m = texture(matter, uv);
    vec3 c = texture(picture, vec2(uv.x, 1.0 - uv.y)).rgb;
    float there = smoothstep(0.03, 0.14, max(c.r, max(c.g, c.b)));    // a figure: what is not black
    o = mix(m, vec4(c, 1.0), there * rate);
}
"""
_KINDLE = _HEAD + """
uniform sampler2D matter, flow, picture, motion;                            // the last two: rows from the top
uniform float burn, flare, cool, now;
out vec4 o;
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.0), f.x), f.y);
}
float lit(vec2 at, out vec3 c) {                                       // how hot what is there burns, and its colour
    vec2 q = vec2(at.x, 1.0 - at.y), p = at * A;
    c = texture(picture, q).rgb;
    float there = smoothstep(0.03, 0.14, max(c.r, max(c.g, c.b)));
    if (there <= 0.0) return 0.0;
    float moves = texture(motion, q).z * min(length(texture(motion, q).xy) * 2.2, 1.0);
    float lick = noise(vec2(p.x * 17.0, p.y * 11.0 - now * 2.6)) * 0.6 + noise(vec2(p.x * 47.0 + 5.0, p.y * 31.0 - now * 5.0)) * 0.4;
    vec3 over = max(texture(picture, q - vec2(0.004, 0.022 / A.y)).rgb, texture(picture, q - vec2(-0.004, 0.022 / A.y)).rgb);
    float top = there * (1.0 - smoothstep(0.03, 0.14, max(over.r, max(over.g, over.b))));           // nothing above it: flames stand there
    return there * burn * ((0.26 + 0.95 * top) * smoothstep(0.50, 0.78, lick) + (0.75 + 0.6 * top) * moves * smoothstep(0.30, 0.62, lick)
                         + flare * (0.55 + 0.6 * top) * smoothstep(0.36, 0.66, lick));
}
void main() {
    vec4 m = texture(matter, uv);
    m *= max(1.0 - dt * cool / max(m.a, 1e-3), 0.0);                  // it cools as much whether hot or not: a flame has an end
    vec2 back = dt * texture(flow, uv).xy / A;
    vec3 c = vec3(0.0);
    float hot = 0.0;
    for (int i = 0; i < 6; i++) {                                     // all it passed over in this step: a thin thing leaves no ribs
        vec3 ci;
        float h = lit(uv - back * float(i) / 6.0, ci);
        if (h > hot) { hot = h; c = ci; }
    }
    float a = max(m.a, min(hot, 1.35));                               // lit up to that heat, never piled
    o = vec4(mix(m.rgb, c * a, clamp((a - m.a) / max(a, 1e-3), 0.0, 1.0)), a);
}
"""
_FIRE = _HEAD + """
uniform sampler2D matter, slip, picture;
uniform vec3 body, core, deep;     // the flame's colour, its heart's, its tips'
uniform float own, shine, relief, burn;
out vec4 o;
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.0), f.x), f.y);
}
float light(vec3 c) { return dot(c, vec3(0.22, 0.66, 0.12)); }
vec4 soft(vec2 q, float l) {
    vec2 h = 0.5 * exp2(l) / vec2(textureSize(matter, 0));
    return 0.25 * (textureLod(matter, q + h, l) + textureLod(matter, q - h, l)
                 + textureLod(matter, q + vec2(h.x, -h.y), l) + textureLod(matter, q + vec2(-h.x, h.y), l));
}
void main() {
    vec2 q = vec2(uv.x, 1.0 - uv.y), p = q * A;
    float unit = float(textureSize(matter, 0).x) / A.x, l = log2(max(0.0020 * unit, 1.0));
    vec4 m = texture(matter, q);
    vec2 from = p + texture(slip, q).xy;                              // torn along the way it came
    float torn = 0.45 * noise(from * vec2(21.0, 8.0)) + 0.33 * noise(from * vec2(55.0, 21.0) + 9.0) + 0.22 * noise(from * vec2(120.0, 47.0) + 3.0);
    float f = m.a * 1.12 - 0.85 * torn * (1.25 - min(m.a, 1.0));
    // what burns: coal, dark, with the fire in its hollows and along its edges
    float s = 0.0016;
    vec2 e = vec2(s, 0.0) / A.x, u = vec2(0.0, s / A.y);
    vec3 c = texture(picture, uv).rgb;
    float there = smoothstep(0.03, 0.14, max(c.r, max(c.g, c.b)));
    vec2 g = vec2(light(texture(picture, uv + e).rgb) - light(texture(picture, uv - e).rgb), light(texture(picture, uv - u).rgb) - light(texture(picture, uv + u).rgb));
    float edge = smoothstep(0.03, 0.30, length(g) * relief);
    float under = clamp(soft(q, l + 3.0).a, 0.0, 1.2), around = clamp(soft(q, l + 5.0).a, 0.0, 1.0);
    float crust = 0.35 * noise(p * 47.0) + 0.65 * noise(p * 140.0);
    float vein = smoothstep(0.16, 0.0, abs(noise(p * 13.0 + 4.0) + 0.35 * noise(p * 37.0) - 0.68)) * smoothstep(0.1, 0.8, under + 0.35 * burn);
    vec3 paint = mix(vec3(light(c)), c, clamp(own, 0.0, 1.0)) * (0.45 + 1.1 * light(c));
    vec3 coal = paint * (0.05 + 0.10 * crust) + paint * mix(mix(body, core, 0.25), vec3(1.0), 0.6 * own) * (0.16 + 0.30 * crust + 1.5 * under + 1.7 * around + 0.5 * own);
    coal += body * (edge * (0.18 + 1.0 * under) + 0.55 * vein * (0.4 + paint.g)) + core * edge * edge * 0.55 * under;
    vec3 col = coal * there;
    // the flames
    vec3 hue = mix(body, m.rgb / max(m.a, 0.05) * 1.3 + 0.05, 0.30 * clamp(own, 0.0, 1.0));
    vec3 flame = mix(deep, hue, smoothstep(0.04, 0.30, f));
    flame = mix(flame, core, smoothstep(0.34, 0.80, f));
    flame = mix(flame, mix(core, vec3(1.0), 0.55), smoothstep(0.92, 1.30, f) * 0.8);
    float solid = smoothstep(0.0, 0.10, f);
    col = mix(col, flame, solid * mix(1.0, 0.62, there * (1.0 - smoothstep(0.55, 1.2, f))));      // the figure shows through the thin ones
    vec3 halo = vec3(0.0);
    for (int i = 0; i < 3; i++) halo += hue * soft(q, l + 4.0 + float(i)).a;
    col += shine * 0.13 * halo;
    col = 1.0 - exp(-1.35 * col * (0.80 + 0.20 * col / max(max(col.r, max(col.g, col.b)), 1e-3)));     // (bright, it keeps its colour)
    float grain = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    o = vec4(clamp(col * 1.12, 0.0, 1.0) + (grain - 0.5) / 255.0, 1.0);
}
"""
_SPARK_VS = """
#version 330
in vec4 spark;                     // where, how it goes (a spark is a short streak), how bright
in vec2 more;
uniform vec2 A;
uniform float unit;
out float bright;
out vec2 way;
void main() {
    gl_Position = vec4(spark.x / A.x * 2.0 - 1.0, 1.0 - spark.y / A.y * 2.0, 0.0, 1.0);
    bright = more.x; way = spark.zw;
    gl_PointSize = max(more.y * unit, 3.0);
}
"""
_SPARK_FS = """
#version 330
in float bright;
in vec2 way;
uniform vec3 core;
out vec4 o;
void main() {
    vec2 d = gl_PointCoord * 2.0 - 1.0, w = way / max(length(way), 1e-5);
    float along = dot(d, w), off = dot(d, vec2(-w.y, w.x)), k = exp(-off * off * 60.0 - along * along * 5.0);
    o = vec4(mix(core, vec3(1.0), 0.5 * k) * k * bright, 1.0);
}
"""
_SWARM = """
#version 330
in vec2 uv;
uniform vec2 A;
uniform float dt;
uniform sampler2D where, home, flow, picture, motion;                 // where: place, speed; home: place, how lit, its own number
uniform float loose, now, fresh;   // loose 0..1: how little the springs hold; fresh 1: all of them anew
uniform vec4 box;                  // the part of the frame the figures are in
layout(location = 0) out vec4 o_where;
layout(location = 1) out vec4 o_home;
uint state;
float rnd() { state = state * 747796405u + 2891336453u; uint w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u; return float((w >> 22u) ^ w) / 4294967296.0; }
float light(vec2 at) {                                                // of the picture there; -1 off the figures
    vec2 q = at / A;
    if (any(lessThan(q, vec2(0.0))) || any(greaterThan(q, vec2(1.0)))) return -1.0;
    vec3 c = texture(picture, vec2(q.x, 1.0 - q.y)).rgb;
    return max(c.r, max(c.g, c.b)) < 0.08 ? -1.0 : dot(c, vec3(0.30, 0.55, 0.15));
}
void main() {
    ivec2 id = ivec2(gl_FragCoord.xy), n = textureSize(where, 0);
    int me = id.x + id.y * n.x;
    state = uint(me) * 1973u + uint(mod(now * 60.0 + 0.5, 65536.0)) * 9277u + 26699u;
    rnd();
    vec4 a = texelFetch(where, id, 0), h = texelFetch(home, id, 0);
    vec2 p = a.xy, v = a.zw, m = texture(motion, vec2(h.x / A.x, 1.0 - h.y / A.y)).xy;
    float own = fract(float(me) * 0.6180339887), wild = own * own * own;
    bool anew = fresh > 0.5 || rnd() < dt * 1.1;                      // now and then one goes out here and is lit elsewhere
    h.xy += dt * m;
    if (anew || light(h.xy) < 0.0) {
        vec2 was = h.xy;
        bool found = false;
        for (int i = 0; i < 14 && !found; i++) {
            float far = anew ? 9.0 : 0.012 * exp2(float(i) * 0.75);
            vec2 at = far > 0.6 ? mix(box.xy, box.zw, vec2(rnd(), rnd())) : was + far * (vec2(rnd(), rnd()) * 2.0 - 1.0);
            float l = light(at);
            if (l >= 0.0 && rnd() < 0.18 + 1.0 * l) { h.xy = at; found = true; }        // more of them where it is light
        }
        if (found && (anew || h.z < 0.02)) {                         // one that is out is lit where it belongs
            p = h.xy; v = vec2(0.0); h.z = 0.0; }
        if (!found) h.z *= exp(-dt * 6.0);
    }
    bool lit = light(h.xy) >= 0.0;
    h.z += ((lit ? 1.0 : 0.0) - h.z) * (1.0 - exp(-dt * (lit ? 9.0 : 3.0)));
    if (fresh > 0.5) h.z = lit ? 1.0 : 0.0;
    float slack = clamp(loose * (0.45 + 0.9 * own) + 0.45 * wild, 0.0, 0.985);
    float pull = lit ? 230.0 * (1.0 - slack) * (1.0 - slack) : 0.0;
    vec2 wind = texture(flow, p / A).xy;
    float sway = 6.2831853 * (own * 17.0 + now * (0.25 + 0.4 * own));
    v += dt * (pull * (h.xy - p) + 7.0 * (wind - v) - 1.5 * sqrt(pull) * (v - m) + 0.25 * slack * vec2(cos(sway), sin(sway * 1.3)));
    p += dt * v;
    o_where = vec4(p, v);
    o_home = vec4(h.xyz, own);
}
"""
_DOT_VS = """
#version 330
uniform sampler2D where, home, picture;
uniform vec2 A;
uniform float unit, size, own, twinkle, now, gain, relief;
uniform vec3 body, high, deep;     // in the middle tones, the light and the shade
out vec3 col;
out float soft_;
float hash(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
void main() {
    int w = textureSize(where, 0).x;
    ivec2 id = ivec2(gl_VertexID % w, gl_VertexID / w);
    vec4 a = texelFetch(where, id, 0), h = texelFetch(home, id, 0);
    vec3 c = texture(picture, vec2(h.x / A.x, 1.0 - h.y / A.y)).rgb;
    float l = dot(c, vec3(0.30, 0.55, 0.15)), away = length(a.xy - h.xy);
    vec3 made = mix(mix(deep, body, smoothstep(0.02, 0.30, l)), high, smoothstep(0.30, 0.62, l));
    vec2 q = vec2(h.x / A.x, 1.0 - h.y / A.y), e = vec2(0.010, 0.0);
    float round_ = 0.0;                                               // lighter or darker than what is round it: the features
    for (int i = 0; i < 4; i++) { vec2 s = (i < 2 ? e : e.yx) * (i % 2 == 0 ? 1.0 : -1.0); round_ += 0.25 * dot(texture(picture, q + s / A).rgb, vec3(0.30, 0.55, 0.15)); }
    col = mix(made, c * 1.5 + 0.03, own) * (0.25 + 0.55 * l) * clamp(1.0 + relief * 5.0 * (l - round_), 0.15, 2.4);
    col = mix(col, mix(body, c * 1.5, own) * 0.75, smoothstep(0.02, 0.25, away));      // on its way it has no shade of its own
    float flash = step(0.985, hash(h.w * 7919.0 + floor(now * 15.0) * 0.37));
    col += twinkle * flash * mix(high, vec3(1.0), 0.6) * 2.2;
    float big = size * unit * 0.0022 * (0.55 + 0.75 * h.w * h.w + 1.3 * step(0.985, fract(h.w * 61.0))), px = max(big, 1.7);
    col *= h.z * gain * min(big * big / (px * px), 1.0);
    soft_ = clamp(1.6 / px, 0.1, 0.9);
    gl_Position = vec4(a.x / A.x * 2.0 - 1.0, 1.0 - a.y / A.y * 2.0, 0.0, 1.0);
    if (h.z < 0.01) gl_Position = vec4(5.0, 5.0, 0.0, 1.0);
    gl_PointSize = px * 1.25;
}
"""
_DOT_FS = """
#version 330
in vec3 col;
in float soft_;
out vec4 o;
void main() {
    float d = length(gl_PointCoord * 2.0 - 1.0);
    o = vec4(col * smoothstep(1.0, 1.0 - soft_, d), 1.0);
}
"""
_CLOUD = _HEAD + """
uniform sampler2D matter;
uniform float shine;
out vec4 o;
vec3 soft(vec2 q, float l) {
    vec2 h = 0.5 * exp2(l) / vec2(textureSize(matter, 0));
    return 0.25 * (textureLod(matter, q + h, l) + textureLod(matter, q - h, l)
                 + textureLod(matter, q + vec2(h.x, -h.y), l) + textureLod(matter, q + vec2(-h.x, h.y), l)).rgb;
}
void main() {
    float l = log2(max(0.0020 * float(textureSize(matter, 0).x) / A.x, 1.0));
    vec3 col = texture(matter, uv).rgb, glow = vec3(0.0);
    for (int i = 0; i < 4; i++) glow += soft(uv, l + 1.0 + 1.3 * float(i));
    col = 1.0 - exp(-1.25 * (col + 0.11 * shine * glow));
    float grain = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    o = vec4(clamp(col * 1.1, 0.0, 1.0) + (grain - 0.5) / 255.0, 1.0);
}
"""
_SLIP = _HEAD + """
uniform sampler2D flow, slip;
uniform float heal;
out vec2 o;
void main() {
    vec2 v = texture(flow, uv).xy, m = uv - 0.5 * dt * v / A, from = uv - dt * texture(flow, m).xy / A;
    o = (texture(slip, from).xy + (from - uv) * A) * heal;
}
"""
_CHROME = _HEAD + """
uniform sampler2D matter, slip, flow;
uniform vec3 body, deep;           // the metal's colour, and what it falls to in the shade
uniform float own, grooves, relief, shine, swell;
out vec4 o;
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.0), f.x), f.y);
}
float light(vec3 c) { return dot(c, vec3(0.22, 0.66, 0.12)); }
float fine = 1.0;                                                     // 0 where the grooves are pressed closer than the pixels
float across(vec2 p) { return p.y + 0.022 * noise(p * 5.0) + 0.007 * noise(p * 19.0 + 7.0); }
float ridge(vec2 q) {                                                 // the grooves, where the matter came from
    vec2 p = q * A + texture(slip, q).xy;
    float y = across(p);
    float s = 0.5 + 0.5 * cos(6.2831853 * grooves * y);
    return fine * s * s * (3.0 - 2.0 * s) * (0.55 + 0.75 * noise(vec2(p.x * 13.0, floor(grooves * y + 0.5) * 3.7)));
}
vec4 soft(vec2 q, float l) {                                          // a coarse copy without its squares
    vec2 h = 0.5 * exp2(l) / vec2(textureSize(matter, 0));
    return 0.25 * (textureLod(matter, q + h, l) + textureLod(matter, q - h, l)
                 + textureLod(matter, q + vec2(h.x, -h.y), l) + textureLod(matter, q + vec2(-h.x, h.y), l));
}
float round_(vec2 q, float l) {                                       // the figure swells: thick inside, thin at its edge
    float a = 0.0;
    for (int i = 0; i < 5; i++) a += soft(q, l + 1.0 + 1.0 * float(i)).a;
    a = clamp(a * 0.2, 0.0, 1.0);
    return sqrt(a) * (0.6 + 0.4 * a);
}
float height(vec2 q, float l) {
    vec4 m = textureLod(matter, q, l);
    float a = clamp(m.a, 0.0, 1.0);
    float carved = 0.55 * light(textureLod(matter, q, l + 0.7).rgb) + 0.45 * light(soft(q, l + 2.0).rgb);
    vec2 p = q * A + texture(slip, q).xy;
    float drag = length(texture(slip, q).xy);                         // dragged metal shows its grooves, metal at rest is smoother
    float lump = noise(p * vec2(9.0, 14.0) + 3.0) + 0.5 * noise(p * vec2(23.0, 31.0));      // it was never quite flat
    float cut = mix(1.0, 0.20 + 0.42 * smoothstep(0.02, 0.14, drag), smoothstep(0.25, 0.80, a));
    return 0.150 * swell * round_(q, l) + relief * 0.085 * carved + 0.012 * lump * smoothstep(0.1, 0.6, a)
         + ridge(q) * 0.0042 * (70.0 / grooves) * cut * smoothstep(0.02, 0.35, a);
}
void main() {
    vec2 q = vec2(uv.x, 1.0 - uv.y);                                  // numpy's rows run down
    float px = 1.0 / min(float(textureSize(matter, 0).x) / A.x, float(textureSize(matter, 0).y) / A.y);
    float l = log2(max(0.0020 / px, 1.0)), s = max(0.0011, px);
    vec2 e = vec2(s) / A;
    vec4 m = texture(matter, q);
    float a = clamp(m.a, 0.0, 1.0), y = grooves * across(q * A + texture(slip, q).xy);
    fine = 1.0 - smoothstep(0.16, 0.38, length(vec2(dFdx(y), dFdy(y))));
    vec2 g = vec2(height(q + vec2(e.x, 0.0), l) - height(q - vec2(e.x, 0.0), l), height(q + vec2(0.0, e.y), l) - height(q - vec2(0.0, e.y), l)) / (2.0 * s);
    vec3 n = normalize(vec3(-g * 1.7, 1.0)), r = reflect(vec3(0.0, 0.0, -1.0), n);
    float thick = smoothstep(0.10, 0.85, a), film = smoothstep(0.015, 0.16, a);
    float lamp = max(dot(n, normalize(vec3(-0.25, 0.70, 0.66))), 0.0);
    // the studio the metal mirrors: a long softbox above, a strip at the left, a dim floor
    float box = smoothstep(0.50, 0.78, r.y) * smoothstep(0.995, 0.90, r.y), strip = smoothstep(0.55, 0.85, -r.x) * smoothstep(1.0, 0.92, -r.x);
    float floor_ = smoothstep(-0.25, -0.95, r.y);
    float lum = light(m.rgb) / max(a, 0.05);
    vec3 tint = mix(body, m.rgb / max(a, 0.05) * 1.25 + 0.04, clamp(own, 0.0, 1.0));
    vec3 dark = mix(deep, tint * 0.16, clamp(own, 0.0, 1.0));
    vec3 metal = mix(dark, tint, clamp(0.10 + 1.05 * lamp * lamp, 0.0, 1.0)) * (0.35 + 0.95 * smoothstep(0.04, 0.55, lum));
    metal += tint * (0.30 * floor_ + 0.55 * strip * lamp);
    vec3 col = mix(dark * 0.55 * film, metal, thick);
    float glint = shine * (box * (0.40 + 0.60 * smoothstep(0.55, 1.0, lamp)) + 0.10 * strip);
    col = mix(col, vec3(1.0, 0.95, 0.90), clamp(glint * film * mix(1.0, 0.72, thick), 0.0, 1.0));
    float grain = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    o = vec4(clamp(col, 0.0, 1.0) + (grain - 0.5) / 255.0, 1.0);
}
"""


class LiquidSystem:
    """The metal. ``see`` gives it the picture and its motion, ``step`` moves it on by 1/60 s, ``render`` shows it."""

    def __init__(self, width: int, height: int, flow: int = 256, motion=(180, 320)):
        from core import gpu
        self.W, self.H = int(width), int(height)
        short = min(self.W, self.H)
        self.A = (self.W / short, self.H / short)
        self.ctx = ctx = gpu.context()
        fw, fh = max(16, round(self.A[0] * flow)), max(16, round(self.A[1] * flow))
        full = (self.W, self.H)
        self._t = {}
        for name, size, comps in (("flow", (fw, fh), 2), ("flow2", (fw, fh), 2), ("spread", (fw, fh), 1), ("press", (fw, fh), 1),
                                  ("press2", (fw, fh), 1), ("slip", (2 * fw, 2 * fh), 2), ("slip2", (2 * fw, 2 * fh), 2),
                                  ("matter", full, 4), ("matter2", full, 4), ("on", full, 4), ("again", full, 4)):
            t = ctx.texture(size, comps, dtype="f4" if comps < 4 else "f2")
            t.repeat_x = t.repeat_y = False
            t.filter = (ctx.LINEAR_MIPMAP_LINEAR if name == "matter" else ctx.LINEAR, ctx.LINEAR)
            self._t[name] = [t, ctx.framebuffer([t])]
        self._t["matter2"][0].filter = (ctx.LINEAR_MIPMAP_LINEAR, ctx.LINEAR)       # (the two change places)
        for name, size, comps, kind in (("motion", tuple(motion), 3, "f4"), ("picture", full, 3, "f1")):
            t = ctx.texture(size, comps, dtype=kind, alignment=1)
            t.repeat_x = t.repeat_y = False
            t.filter = (ctx.LINEAR, ctx.LINEAR)
            self._t[name] = [t, None]
        self._out = ctx.framebuffer([ctx.texture(full, 3, dtype="f1")])
        self._p = {}
        for name, fs in dict(carry=_CARRY, sharp=_SHARP, push=_PUSH, spread=_SPREAD, press=_PRESS, free=_FREE, pour=_POUR,
                             slip=_SLIP, chrome=_CHROME, kindle=_KINDLE, fire=_FIRE, swarm=_SWARM, cloud=_CLOUD).items():
            prog = ctx.program(vertex_shader=_VS, fragment_shader=fs)
            self._p[name] = (prog, ctx.vertex_array(prog, []))
        self._sparks = ctx.buffer(reserve=SPARKS * 24)
        prog = ctx.program(vertex_shader=_SPARK_VS, fragment_shader=_SPARK_FS)
        self._p["spark"] = (prog, ctx.vertex_array(prog, [(self._sparks, "4f 2f", "spark", "more")]))
        self._dots: list = []                           # two of (where, home, both to draw in): made when asked for
        prog = ctx.program(vertex_shader=_DOT_VS, fragment_shader=_DOT_FS)
        self._p["dot"] = (prog, ctx.vertex_array(prog, []))
        self.clear()

    def clear(self) -> None:
        """No metal, nothing moving."""
        for tex, fbo in self._t.values():
            if fbo is not None:
                fbo.clear(0.0, 0.0, 0.0, 0.0)
        for name in ("matter", "matter2"):
            self._t[name][0].build_mipmaps()
        mw, mh = self._t["motion"][0].size
        self._t["motion"][0].write(np.zeros((mh, mw, 3), np.float32).tobytes())

    def _run(self, name: str, to, textures: dict, **values) -> None:
        prog, vao = self._p[name]
        fbo = self._t[to][1] if isinstance(to, str) else to
        fbo.use()
        self.ctx.viewport = (0, 0, *fbo.size)
        self.ctx.disable(self.ctx.BLEND | self.ctx.DEPTH_TEST | self.ctx.CULL_FACE)
        for unit, (key, tex) in enumerate(textures.items()):
            self._t[tex][0].use(unit)
            if key in prog:
                prog[key].value = unit
        for key, v in {"A": self.A, "dt": STEP, **values}.items():
            if key in prog:
                if isinstance(v, np.ndarray):
                    prog[key].write(v.astype("f4").tobytes())
                else:
                    prog[key].value = v
        vao.render(self.ctx.TRIANGLES, vertices=3)

    def _swap(self, a: str, b: str) -> None:
        self._t[a], self._t[b] = self._t[b], self._t[a]

    def see(self, picture: np.ndarray, motion: np.ndarray) -> None:
        """``picture``: RGB, the frame's size. ``motion``: (velocity x, y up, how sure 0..1) on the small grid; rows from the top."""
        self._t["picture"][0].write(np.ascontiguousarray(picture, np.uint8).tobytes())
        self._t["motion"][0].write(np.ascontiguousarray(motion, np.float32).tobytes())

    def _stir(self, push, grip, whirl, still, lift, rows, bursts, splash) -> None:
        """The fluid alone, one step on."""
        self._run("carry", "flow2", {"flow": "flow", "what": "flow"}, back=1.0, keep=1.0, clean=0.0)
        self._run("push", "flow", {"flow": "flow2", "motion": "motion", "matter": "matter"}, lift=float(lift), push=float(push), grip=float(grip), whirl=float(whirl),
                  still=float(still), bursts=bursts, burst=rows, splash=(*map(float, splash), 0.0))
        self._run("spread", "spread", {"flow": "flow"}, drops=0)
        for _ in range(JACOBI):
            self._run("press", "press2", {"press": "press", "spread": "spread"})
            self._swap("press", "press2")
        self._run("free", "flow2", {"flow": "flow", "press": "press"})
        self._swap("flow", "flow2")

    def step(self, push: float = 1.0, grip: float = 0.35, whirl: float = 5.0, still: float = 0.8, fade: float = 1.2,
             heal: float = 0.9, rate: float = 0.25, bursts=(), splash=(0.0, 0.0, 0.0), lift: float = 0.0, fire=None) -> None:
        """One step. ``push``: how much faster than the picture the metal is driven; ``grip``: how soon it takes the
        motion up; ``still``: how thick it is; ``fade``: metal lost a second; ``heal``: how soon the grooves straighten;
        ``rate``: how much of the figure is poured in a step; ``bursts``: up to 4 (x, y, width, speed) outwards;
        ``splash``: (speed, seed, how much of it falls where nothing moves). ``lift``: how hard the matter rises;
        ``fire``: (how fiercely it burns, a flare on top, heat lost a second, the time): the matter is heat."""
        rows = np.zeros((BURSTS, 4), np.float32)
        bursts = list(bursts)[:BURSTS]
        if bursts:
            rows[:len(bursts)] = np.asarray(bursts, np.float32)
        self._stir(push, grip, whirl, still, lift, rows, len(bursts), splash)
        self._run("carry", "on", {"flow": "flow", "what": "matter"}, back=1.0, keep=1.0, clean=1.0)
        self._run("carry", "again", {"flow": "flow", "what": "on"}, back=-1.0, keep=1.0, clean=0.0)
        self._run("sharp", "matter2", {"flow": "flow", "what": "matter", "on": "on", "again": "again"}, keep=float(np.exp(-STEP * fade)))
        if fire is None:
            self._run("pour", "matter", {"matter": "matter2", "picture": "picture"}, rate=float(rate))
        else:
            burn, flare, cool, now = map(float, fire)
            self._run("kindle", "matter", {"matter": "matter2", "flow": "flow", "picture": "picture", "motion": "motion"}, burn=burn, flare=flare, cool=cool, now=now)
            self._t["matter"][0].build_mipmaps()
        self._run("slip", "slip2", {"flow": "flow", "slip": "slip"}, heal=float(np.exp(-STEP * heal)))
        self._swap("slip", "slip2")

    def render(self, body=(0.92, 0.10, 0.07), deep=(0.16, 0.02, 0.05), own: float = 0.0, grooves: float = 70.0, relief: float = 1.0,
               shine: float = 1.0, swell: float = 1.0) -> np.ndarray:
        self._t["matter"][0].build_mipmaps()
        self._run("chrome", self._out, {"matter": "matter", "slip": "slip", "flow": "flow"}, body=tuple(map(float, body)),
                  deep=tuple(map(float, deep)), own=float(own), grooves=float(grooves), relief=float(relief), shine=float(shine),
                  swell=float(swell))
        return self._read()

    def flames(self, body, core, deep, own: float = 0.0, shine: float = 1.0, relief: float = 1.0, burn: float = 1.0, sparks=None) -> np.ndarray:
        """The heat as fire. ``sparks``: rows of (x, y up, going x, y, how bright, size)."""
        self._run("fire", self._out, {"matter": "matter", "slip": "slip", "picture": "picture"}, body=tuple(map(float, body)),
                  core=tuple(map(float, core)), deep=tuple(map(float, deep)), own=float(own), shine=float(shine), relief=float(relief), burn=float(burn))
        if sparks is not None and len(sparks):
            rows = np.ascontiguousarray(sparks[:SPARKS], np.float32)
            self._sparks.write(rows.tobytes())
            prog, vao = self._p["spark"]
            prog["A"].value, prog["unit"].value, prog["core"].value = self.A, min(self.W, self.H), tuple(map(float, core))
            ctx = self.ctx
            ctx.enable(ctx.BLEND | ctx.PROGRAM_POINT_SIZE)
            ctx.blend_func = ctx.ONE, ctx.ONE
            vao.render(ctx.POINTS, vertices=len(rows))
            ctx.disable(ctx.BLEND | ctx.PROGRAM_POINT_SIZE)
            ctx.blend_func = ctx.DEFAULT_BLENDING
        return self._read()

    def swarm(self, count: int, now: float, box, loose: float = 0.2, fresh: bool = False, push: float = 1.0, grip: float = 0.35,
              whirl: float = 5.0, still: float = 0.8, bursts=(), splash=(0.0, 0.0, 0.0)) -> None:
        """One step of the dots, ``count`` of them. ``box``: (x, y, x, y) the figures are in; ``loose``: 0 they keep to
        their homes .. 1 they go with the fluid; ``fresh``: all put on the figures anew. The rest as in ``step``."""
        ctx = self.ctx
        if not self._dots:
            w = 512
            h = max(1, round(count / w))
            for _ in range(2):
                pair = [ctx.texture((w, h), 4, dtype="f4") for _ in range(2)]
                for tex in pair:
                    tex.filter = (ctx.NEAREST, ctx.NEAREST)
                fbo = ctx.framebuffer(pair)
                fbo.clear(0.0, 0.0, 0.0, 0.0)
                self._dots.append((*pair, fbo))
        rows = np.zeros((BURSTS, 4), np.float32)
        bursts = list(bursts)[:BURSTS]
        if bursts:
            rows[:len(bursts)] = np.asarray(bursts, np.float32)
        self._stir(push, grip, whirl, still, 0.0, rows, len(bursts), splash)
        (where, home, _), (_, _, to) = self._dots
        self._t["where"], self._t["home"] = [where, None], [home, None]
        self._run("swarm", to, {"where": "where", "home": "home", "flow": "flow", "picture": "picture", "motion": "motion"},
                  loose=float(loose), now=float(now), fresh=float(fresh), box=tuple(map(float, box)))
        self._dots.reverse()

    def cloud(self, body, high, deep, now: float, own: float = 0.0, size: float = 1.0, shine: float = 1.0, twinkle: float = 0.0, relief: float = 1.0) -> np.ndarray:
        """The dots, lit."""
        where, home, _ = self._dots[0]
        self._t["where"], self._t["home"] = [where, None], [home, None]
        ctx, (tex, fbo) = self.ctx, self._t["matter"]
        prog, vao = self._p["dot"]
        fbo.use()
        ctx.viewport = (0, 0, *fbo.size)
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        for unit, name in enumerate(("where", "home", "picture")):
            self._t[name][0].use(unit)
            prog[name].value = unit
        count = where.width * where.height
        for key, v in dict(A=self.A, unit=float(min(self.W, self.H)), size=float(size), own=float(own), twinkle=float(twinkle), now=float(now),
                           relief=float(relief), gain=(200000.0 / count) ** 0.5, body=tuple(map(float, body)), high=tuple(map(float, high)), deep=tuple(map(float, deep))).items():
            prog[key].value = v
        ctx.enable(ctx.BLEND | ctx.PROGRAM_POINT_SIZE)
        ctx.blend_func = ctx.ONE, ctx.ONE
        vao.render(ctx.POINTS, vertices=count)
        ctx.disable(ctx.BLEND | ctx.PROGRAM_POINT_SIZE)
        ctx.blend_func = ctx.DEFAULT_BLENDING
        tex.build_mipmaps()
        self._run("cloud", self._out, {"matter": "matter"}, shine=float(shine))
        return self._read()

    def dots(self) -> tuple:
        """(where: place and speed, home: place, how lit, number), one row a dot: for tests."""
        return tuple(np.frombuffer(tex.read(), np.float32).reshape(-1, 4) for tex in self._dots[0][:2])

    def _read(self) -> np.ndarray:
        return np.frombuffer(self._out.read(components=3, alignment=1), np.uint8).reshape(self.H, self.W, 3).copy()

    def read(self, name: str) -> np.ndarray:
        """``matter`` (r, g, b, how much), ``flow`` or ``slip`` (x, y), rows from the top: for tests."""
        t = self._t[name][0]
        kind = np.float16 if t.components == 4 else np.float32
        return np.frombuffer(t.read(), kind).reshape(t.height, t.width, t.components)[::-1].astype(np.float32)
