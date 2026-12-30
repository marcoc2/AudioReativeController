"""A plain of mud that dries: soft and shining at first, in the end a desert of curled plates. GPU (moderngl).

Two passes a frame, and nothing kept between frames: the ground at any moment follows from the blows it took, so any frame
can be drawn on its own. The first pass bakes the ground round the camera (height, cracks, wet, river) on a grid that is fine
near and coarse far, as the picture is; the second marches each pixel's ray over it and lights what it finds.

The world is in units a little under a stride: x right, y up, z the way the camera goes. Blows are rows of numbers:

    kicks, jolts, ticks    (x, z, seconds since, how hard)
    bubbles                (x, z, seconds since it began to swell, seconds it lasts)
"""
from __future__ import annotations

import numpy as np

MAX = {"kicks": 12, "jolts": 14, "ticks": 24, "bubbles": 12, "marks": 16}
NEAR, FAR = 0.45, 30.0                    # the ground baked, ahead of the camera
RIVER = 512                               # places the river is known at, from the camera to its pen

_VS = """
#version 330
out vec2 uv;
void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }
"""
_HEAD = """
#version 330
in vec2 uv;
uniform vec3 eye;
uniform float dry;
const float NEAR = 0.45, FAR = 30.0, TAU = 6.28318530718;
float wideAt(float z) { return 0.45 + 0.95 * z; }                    // half the ground's width baked, z ahead of the camera
vec2 toMap(vec2 p) { float z = max(p.y - eye.z, 1e-3); return vec2(0.5 + 0.5 * (p.x - eye.x) / wideAt(z), log(z / NEAR) / log(FAR / NEAR)); }
vec2 toWorld(vec2 m) { float z = NEAR * pow(FAR / NEAR, m.y); return vec2(eye.x + (m.x * 2.0 - 1.0) * wideAt(z), eye.z + z); }
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec2 hash2(vec2 p) { vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.0), f.x), f.y);
}
float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 5; i++) { s += a * noise(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p + 5.3; a *= 0.5; } return s; }
"""
_GROUND = _HEAD + """
uniform int kicks_n, jolts_n, ticks_n, bubbles_n, marks_n;
uniform vec4 kicks[12], jolts[14], ticks[24], bubbles[12];
uniform float marks[16];
uniform sampler2D river;             // from the camera to the pen: x, how wide
uniform float pen;                   // how far ahead of the camera it writes
uniform vec2 size;
layout(location = 0) out vec4 shape;     // height, crack, wet, river
layout(location = 1) out vec4 look;      // the plate's own number, its second, bubble, pale crust (from 1 to 3: a fresh tick's glint)

// the distance to the nearest edge of the plate p is on; its middle from p; its number
float plates(vec2 p, out vec2 middle, out vec2 number) {
    vec2 i = floor(p), f = p - i, best = vec2(0.0), bi = vec2(0.0);
    float d = 9.0, e = 9.0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        vec2 g = vec2(x, y), r = g + 0.10 + 0.80 * hash2(i + g) - f;
        float q = dot(r, r);
        if (q < d) { d = q; best = r; bi = g; }
    }
    for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
        vec2 g = bi + vec2(x, y), r = g + 0.10 + 0.80 * hash2(i + g) - f;
        if (dot(r - best, r - best) > 1e-5) e = min(e, dot(0.5 * (r + best), normalize(r - best)));
    }
    middle = best; number = i + bi;
    return e;
}

// a crack as wide as wide, e from its middle; never thinner than the picture can show, but then fainter
float crack(float e, float wide, float px) {
    float w = max(wide, px * 0.7);
    return (1.0 - smoothstep(w * 0.30, w * 1.15, e)) * min(1.0, wide / w) * step(1e-4, wide);
}

void main() {
    vec2 p = toWorld(uv), step_ = 1.0 / size;
    float ahead = p.y - eye.z, px = max(2.0 * wideAt(ahead) * step_.x, ahead * log(FAR / NEAR) * step_.y);
    // how dry it is here: the song's, patchy, and more where a kick broke it
    float here = dry * 1.08 + 0.30 * (noise(p * 0.55) - 0.5) * (1.0 - 0.5 * dry), pit = 0.0, star = 0.0, shake = 0.0;
    vec2 wob = vec2(noise(p * 3.1), noise(p * 3.1 + 19.0)) - 0.5, wob2 = vec2(noise(p * 11.0), noise(p * 11.0 + 7.0)) - 0.5;
    for (int i = 0; i < kicks_n; i++) {
        vec4 k = kicks[i];
        vec2 d = p - k.xy + wob * 0.10;
        float r = length(d), front = 2.1 * (1.0 - exp(-k.z * 3.6)), reach = smoothstep(front, front - 0.22, r);
        here += 0.62 * k.w * reach * exp(-r * r / 1.5);
        float hold = mix(exp(-k.z * 0.55), 1.0, clamp(dry * 1.4, 0.0, 1.0)), hit = 1.0 - exp(-k.z * 40.0);
        pit += hit * hold * k.w * (-0.17 * exp(-r * r / 0.055) + 0.075 * exp(-pow((r - 0.36) / 0.10, 2.0)));
        // cracks running out from the blow
        float a = (atan(d.y, d.x) / TAU + 0.5) * 9.0, c = floor(a), j = 0.5 + 0.55 * (hash(vec2(mod(c, 9.0), k.x * 91.0)) - 0.5);
        float off = abs(fract(a) - j + 0.22 * (noise(vec2(r * 5.0, c * 7.0 + k.x)) - 0.5)) / 9.0 * TAU * r, long_ = 0.65 + 0.75 * hash(vec2(c, k.x * 37.0 + 3.0));
        star = max(star, crack(off, 0.030 * k.w * smoothstep(long_, 0.15, r) * reach * hold, px) * smoothstep(0.10, 0.20, r));
        float ring = r - k.z * 3.4;
        shake += k.w * exp(-ring * ring / 0.05) * exp(-k.z * 3.2);
    }
    here = clamp(here, 0.0, 1.25);
    float open1 = smoothstep(0.30, 0.68, here), open2 = smoothstep(0.55, 0.92, here), open3 = smoothstep(0.80, 1.12, here);
    vec2 m1, n1, m2, n2, m3, n3;
    float e1 = plates((p + wob * 0.20 + wob2 * 0.030) * 1.05, m1, n1) / 1.05;
    float e2 = plates((p + wob * 0.09 + wob2 * 0.030) * 2.7 + 11.0, m2, n2) / 2.7, e3 = 1.0;
    if (px < 0.05 && open3 > 0.0) e3 = plates((p + wob2 * 0.030) * 6.6 + 5.0, m3, n3) / 6.6;
    float big = crack(e1, 0.036 * open1, px), cut = max(max(big, star), max(crack(e2, 0.016 * open2, px) * 0.9, crack(e3, 0.0075 * open3, px) * 0.55));
    // the ground itself
    float h = 0.34 * (fbm(p * 0.20) - 0.5) + 0.10 * (fbm(p * 0.9 + 3.0) - 0.5) * (1.0 - 0.4 * dry) + pit;
    float wet = (1.0 - smoothstep(0.22, 0.60, here)) * (0.75 + 0.25 * noise(p * 1.7));
    float a1 = hash(n1), a2 = hash(n2 + 40.0);
    h += open1 * ((a1 - 0.5) * 0.055 + dot(-m1, hash2(n1 + 9.0) - 0.5) * 0.075 + 0.060 * here * exp(-max(e1 - 0.03, 0.0) * 15.0));
    h += open2 * ((a2 - 0.5) * 0.020 + 0.026 * exp(-max(e2 - 0.012, 0.0) * 34.0));
    h += 0.012 * here * (noise(p * 24.0) - 0.5) * smoothstep(0.05, 0.012, px) + 0.028 * open1 * (noise(p * 6.0) - 0.5);
    // a jolt: a wave goes out; mud ripples, plates jump
    for (int i = 0; i < jolts_n; i++) {
        vec4 k = jolts[i];
        float r = length(p - k.xy), ring = r - k.z * 4.2, w = k.w * exp(-r * 0.45) * exp(-k.z * 1.6);
        h += w * (1.0 - open1) * 0.085 * cos(ring * 15.0) * exp(-ring * ring / 0.10);
        float late = length(p + m1 / 1.05 - k.xy) - k.z * 4.2 + 0.35 * (a1 - 0.5);                          // a plate goes as one
        h += w * open1 * 0.30 * (0.45 + 0.55 * a1) * exp(-late * late / 0.09);
    }
    h += shake * (0.030 * (1.0 - open1) + 0.055 * open1 * a1);
    // ticks: drops in the mud, pocks in the crust
    float pale = 0.0, glint = 0.0;
    for (int i = 0; i < ticks_n; i++) {
        vec4 k = ticks[i];
        float r = length(p - k.xy), ring = r - 0.05 - k.z * 0.62;
        h += k.w * (1.0 - open1) * 0.026 * cos(ring * 42.0) * exp(-ring * ring / 0.006) * exp(-k.z * 2.6) - k.w * 0.030 * exp(-r * r / 0.0012) * mix(exp(-k.z * 3.0), 1.0, here);
        pale = max(pale, exp(-r * r / 0.004) * k.w * here);
        glint = max(glint, exp(-r * r / 0.0035) * k.w * exp(-k.z * 7.0));
    }
    // bubbles: a dome swells and bursts; what is left is a ring that sinks back
    float dome = 0.0;
    for (int i = 0; i < bubbles_n; i++) {
        vec4 k = bubbles[i];
        float big_ = 0.19 + 0.17 * hash(k.xy * 17.0), r = length(p - k.xy + wob2 * 0.02), u = k.z / k.w, soft = 1.0 - open1;
        if (u < 1.0) {
            float s = smoothstep(0.0, 0.9, u) * (1.0 + 0.03 * sin(k.z * 40.0)), q = r / (big_ * (0.55 + 0.45 * s));
            float up = big_ * 1.05 * s * sqrt(max(1.0 - q * q, 0.0));
            h = mix(h + 0.16 * s * soft * exp(-r * r / (big_ * big_ * 1.6)), max(h, h * 0.3 + up), soft * step(q, 1.0));
            dome = max(dome, soft * smoothstep(1.0, 0.85, q) * s);
        } else {
            float a = k.z - k.w, ring = r - big_ * (0.95 + a * 0.5);
            h += soft * (0.080 * exp(-ring * ring / 0.0030) * exp(-a * 1.5) - 0.13 * exp(-r * r / (big_ * big_ * 0.35)) * exp(-a * 1.9) + 0.022 * cos(ring * 26.0) * exp(-ring * ring / 0.06) * exp(-a * 2.4));
        }
    }
    // the shore of each bar: a line the water left
    float shore = 0.0;
    for (int i = 0; i < marks_n; i++) {
        float d = p.y - marks[i] - 0.34 * (noise(vec2(p.x * 1.1, marks[i])) - 0.5) - 0.08 * (noise(vec2(p.x * 6.0, marks[i] * 3.0)) - 0.5);
        h += 0.050 * exp(-d * d / 0.0045) * (1.0 - 0.5 * open1) - 0.022 * exp(-(d - 0.12) * (d - 0.12) / 0.006);
        shore = max(shore, exp(-d * d / (0.0016 + px * px)));
    }
    // the river: a furrow the pen has drawn
    float water = 0.0;
    if (ahead < pen + 0.35) {
        float s = clamp(ahead / pen, 0.0, 1.0), ds = 1.0 / 512.0;
        vec2 at = textureLod(river, vec2(s, 0.5), 0.0).xy, up = textureLod(river, vec2(s + ds * 2.0, 0.5), 0.0).xy, down = textureLod(river, vec2(s - ds * 2.0, 0.5), 0.0).xy;
        float lean = (up.x - down.x) / (4.0 * ds * pen), d = length(vec2(abs(p.x - at.x + 0.05 * wob.x) / sqrt(1.0 + lean * lean), max(ahead - pen, 0.0))), w = at.y;
        if (w > 0.004) {
            float in_ = smoothstep(w * 1.35, w * 0.55, d);
            h = mix(h, 0.34 * (fbm(p * 0.20) - 0.5) + 0.02, 0.85 * smoothstep(w * 4.5 + 0.10, w * 1.4, d) * smoothstep(0.0, 0.05, w));
            h += 0.030 * exp(-pow((d - w * 1.6) / (0.04 + w * 0.4), 2.0)) * smoothstep(0.0, 0.05, w);
            h = mix(h, 0.34 * (fbm(p * 0.20) - 0.5) - 0.035, in_);
            water = smoothstep(w * 1.02, w * 0.80, d);
            cut *= 1.0 - smoothstep(w * 1.7, w * 1.1, d);
        }
    }
    cut *= 1.0 - dome;
    h -= 0.125 * cut * (0.45 + 0.55 * max(big, star));
    shape = vec4(h, cut, max(wet, dome), water);
    look = vec4(mix(a1, a2, 0.35 * open2), hash(n1 + 77.0), dome, min(max(shore * 0.8, pale), 1.0) + 2.0 * glint);
}
"""
_VIEW = _HEAD + """
uniform sampler2D shape, look, river, dyes;
uniform float lean;
uniform float pen, horizon, lens, now, glow, shine, punch, haze;
uniform vec2 frame;
uniform vec3 chord[3];               // the light under the crust: the chord's notes
uniform vec3 pull;                   // sideways turn, and the sun's place on the horizon and its height
uniform int jolts_n, kicks_n, bubbles_n, AA;
uniform vec4 kicks[12], jolts[14], bubbles[12];
out vec4 o;

vec3 sunWay() { return normalize(vec3(pull.y, pull.z, 1.0)); }
vec3 sky(vec3 d, float clean) {
    float up = max(d.y, 0.0), sun = max(dot(d, sunWay()), 0.0);
    vec3 low = mix(vec3(0.46, 0.44, 0.47), vec3(1.02, 0.66, 0.40), dry), mid = mix(vec3(0.20, 0.25, 0.34), vec3(0.60, 0.36, 0.27), dry), high = mix(vec3(0.075, 0.105, 0.17), vec3(0.16, 0.13, 0.20), dry);
    low = mix(low, low * 0.55 + chord[0] * 0.40, 0.60 * haze);
    vec3 c = mix(mix(low, mid, smoothstep(0.0, 0.20, up)), high, smoothstep(0.12, 0.75, up));
    vec2 q = d.xz / (up + 0.10);
    float cloud = smoothstep(0.40, 0.85, fbm(q * vec2(0.55, 1.0) + vec2(now * 0.02, now * 0.04)));
    c = mix(c, mix(vec3(0.33, 0.34, 0.38), vec3(1.10, 0.48, 0.22), dry) * (0.55 + 0.9 * pow(sun, 6.0)), cloud * smoothstep(0.02, 0.18, up) * mix(0.75, 0.35, dry));
    vec3 hot = mix(vec3(0.95, 0.85, 0.70), vec3(1.7, 0.95, 0.42), dry);
    c += hot * (0.10 * pow(sun, 5.0) + 0.35 * pow(sun, 60.0)) * (0.8 + 0.5 * punch);
    c += hot * clean * smoothstep(0.99885, 0.99915, sun) * mix(0.7, 2.4, dry);
    return c;
}
float ground(vec2 p) { return textureLod(shape, toMap(p), 0.0).x; }

vec3 shot(vec2 at) {
    if (lean != 0.0) {                       // round the picture's middle
        float mid = (0.5 - horizon) * frame.y / (0.5 * min(frame.x, frame.y));
        at.y -= mid; at = vec2(cos(lean) * at.x + sin(lean) * at.y, cos(lean) * at.y - sin(lean) * at.x); at.y += mid;
    }
    float turn = pull.x;
    vec3 rd = normalize(vec3(at.x, at.y, lens));
    rd.y += dry * 0.0016 * sin(at.y * 260.0 + now * 9.0) * exp(-abs(at.y) * 16.0) * sin(at.x * 21.0 + now * 3.0);          // hot air
    rd = vec3(rd.x * cos(turn) + rd.z * sin(turn), rd.y, rd.z * cos(turn) - rd.x * sin(turn));
    vec3 col, sun = sunWay(), hot = mix(vec3(0.95, 0.84, 0.70), vec3(1.62, 1.13, 0.74), dry);
    // mesas far off
    float side = atan(rd.x, rd.z), rock = 0.0;
    for (int i = 0; i < 2; i++) {
        float f = 5.0 + 6.0 * float(i), n = noise(vec2(side * f + 3.0 + float(i) * 9.0, 2.0)), tall = 0.012 + (0.060 - 0.022 * float(i)) * smoothstep(0.48, 0.56, n) + 0.006 * noise(vec2(side * 90.0, float(i)));
        rock = max(rock, smoothstep(tall + 0.0015, tall - 0.0015, rd.y) * (1.0 - 0.35 * float(i)));
    }
    vec3 air = sky(normalize(vec3(rd.x, 0.015, rd.z)), 0.0);
    col = mix(sky(rd, 1.0), air * 0.62, rock * 0.75);
    float end = 1e3, t = rd.y < 0.0 ? max((0.55 - eye.y) / rd.y, 0.3) : 1e3, was = t;
    bool hit = false;
    if (rd.y < 0.05 && t < 200.0) {
        for (int i = 0; i < 110; i++) {
            vec3 p = eye + rd * t;
            float ahead = p.z - eye.z;
            if (ahead > FAR * 0.97) break;
            float d = p.y - ground(p.xz);
            if (d < 0.0004 * t) { hit = true; break; }
            was = t;
            t += clamp(d * 0.55, 0.0035 * t, 0.12 * t);
        }
        if (hit) for (int i = 0; i < 6; i++) { float m = 0.5 * (was + t); vec3 p = eye + rd * m; if (p.y < ground(p.xz)) t = m; else was = m; }
    }
    if (hit) {
        end = t;
        vec3 p = eye + rd * t;
        vec2 m = toMap(p.xz), e = vec2(max(0.007, t * 0.0022), 0.0);
        vec4 s = textureLod(shape, m, 0.0), l = textureLod(look, m, 0.0);
        vec3 n = normalize(vec3(ground(p.xz - e.xy) - ground(p.xz + e.xy), 2.0 * e.x, ground(p.xz - e.yx) - ground(p.xz + e.yx)));
        float shade = 1.0, q = 0.03;
        for (int i = 0; i < 18; i++) {
            vec3 c = p + sun * q;
            shade = min(shade, 0.5 + 0.5 * (c.y - ground(c.xz) + 0.004) / (q * 0.07));
            q *= 1.26;
        }
        shade = smoothstep(0.0, 1.0, shade);
        float open_ = clamp(1.0 - (textureLod(shape, m, 5.0).x - s.x) * 5.5, 0.22, 1.15);
        float grain = noise(p.xz * 60.0) * 0.5 + noise(p.xz * 21.0) * 0.5, wet = clamp(s.z, 0.0, 1.0);
        float glint = clamp(0.5 * (l.w - 1.0), 0.0, 1.0);
        l.w = min(l.w, 1.0);
        vec3 crust = mix(vec3(0.40, 0.27, 0.19), vec3(0.76, 0.60, 0.44), l.x) * (0.78 + 0.35 * grain) * mix(vec3(1.0), vec3(1.06, 0.90, 0.80), l.y);
        crust = mix(crust, vec3(1.0, 0.93, 0.82), 0.80 * l.w);
        vec3 mud = vec3(0.115, 0.072, 0.047) * (0.75 + 0.5 * grain) + 0.05 * l.w;
        vec3 body = mix(crust * mix(0.72, 1.0, dry), mud, wet);
        float lit = max(dot(n, sun), 0.0) * shade;
        vec3 up = sky(vec3(0.0, 1.0, 0.0), 0.0) * 0.8 + air * 0.55;
        col = body * (hot * 2.5 * lit + up * open_ * (0.6 + 0.4 * n.y) + hot * 0.16 * open_);
        vec3 r = reflect(rd, n);
        r.y = abs(r.y);
        float look_ = pow(1.0 - max(dot(-rd, n), 0.0), 5.0), film = wet * (0.05 + 0.95 * look_);
        vec3 mirror = sky(r, 0.0) + hot * (3.0 * pow(max(dot(r, sun), 0.0), 420.0) + 0.5 * pow(max(dot(r, sun), 0.0), 40.0)) * shade;
        col += mirror * film * open_ * 0.95;
        // the light under the crust: a crack shows it, and its edges catch it
        int which = int(l.y * 2.999);
        vec3 ember = which == 0 ? chord[0] : (which == 1 ? chord[1] : chord[2]);
        float near_ = textureLod(shape, m, 4.0).y, deep = smoothstep(0.15, 0.85, s.y), core = smoothstep(0.55, 1.0, s.y);
        float boil = 0.45 + 1.1 * noise(p.xz * 9.0 + vec2(now * 0.5, -now * 0.35)) * noise(p.xz * 3.1 - now * 0.3 + 4.0);
        col = mix(col, col * 0.10, deep);
        col += glow * (mix(ember, vec3(1.0, 0.93, 0.80), 0.42 * core * boil) * core * boil * (1.9 + 1.2 * punch) + ember * (deep * 0.22 + near_ * (1.0 - deep) * 0.55));
        // a kick flares the cracks it opens; a snare's light runs out with its wave
        float flare = 0.0, front = 0.0;
        for (int i = 0; i < kicks_n; i++) { vec2 d = p.xz - kicks[i].xy; flare += kicks[i].w * exp(-dot(d, d) / 0.55) * exp(-kicks[i].z * 6.0); }
        for (int i = 0; i < jolts_n; i++) { float r = length(p.xz - jolts[i].xy), ring = r - jolts[i].z * 4.2; front += jolts[i].w * exp(-ring * ring / 0.05) * exp(-r * 0.55) * exp(-jolts[i].z * 2.0); }
        // under a crust the bass has no bubble to burst: its light comes up through the cracks instead
        float well = 0.0;
        for (int i = 0; i < bubbles_n; i++) { vec2 d = p.xz - bubbles[i].xy; float a = bubbles[i].z - bubbles[i].w; well += exp(-dot(d, d) / 0.30) * (a < 0.0 ? 0.0 : exp(-a * 4.5)); }
        col += (deep * 1.9 + near_ * 1.2 + 0.05) * (1.0 - wet) * well * mix(ember, vec3(1.0), 0.25) * 1.5;
        col += (deep * 1.6 + near_ * 0.9) * (flare * mix(ember, vec3(1.0, 0.95, 0.85), 0.55) * 1.8 + front * vec3(1.0, 0.97, 0.90) * 1.5);
        col += front * (hot * 0.16 * lit + mirror * wet * 0.35) + glint * (hot * 0.9 + air * 0.4);
        col += l.z * 0.10 * (ember * glow + 0.4 * air);
        // the river
        if (s.w > 0.0) {
            float ahead = clamp((p.z - eye.z) / pen, 0.0, 1.0);
            vec3 dye = textureLod(dyes, vec2(ahead, 0.5), 0.0).rgb;
            vec3 wn = normalize(vec3(0.22 * (noise(p.xz * 13.0 + now * vec2(0.3, -2.2)) - 0.5), 1.0, 0.34 * (noise(p.xz * vec2(16.0, 9.0) + now * vec2(-0.4, -2.8)) - 0.5)));
            vec3 wr = reflect(rd, wn);
            wr.y = abs(wr.y);
            float fre = 0.06 + 0.94 * pow(1.0 - max(dot(-rd, wn), 0.0), 5.0);
            float foam = smoothstep(0.62, 0.80, noise(vec2(p.x * 26.0, p.z * 7.0 - now * 1.6))) * noise(p.xz * 4.0 + vec2(0.0, -now * 1.2));
            vec3 w = dye * (0.16 + 0.30 * noise(p.xz * vec2(7.0, 3.0) + vec2(0.0, -now * 1.5)) + 1.5 * shine * exp(-(1.0 - ahead) * 8.0)) + sky(wr, 0.0) * (fre * 1.1 + 0.05) + (dye * 0.5 + 0.5) * foam * 0.55 + hot * pow(max(dot(wr, sun), 0.0), 90.0) * 1.6;
            col = mix(col, w * mix(1.0, 1.15, dry), s.w);
        }
        col = mix(col, air, 1.0 - exp(-pow(t / mix(17.0, 11.5, dry), 1.5)));
    } else if (rd.y < 0.0) col = air;
    // dust a blow throws up from what is dry, and the drops a bubble throws
    vec3 sand = air * 0.55 + hot * vec3(0.42, 0.32, 0.22) * 0.9;
    for (int j = 0; j < jolts_n + kicks_n; j++) {
        vec4 k = j < jolts_n ? jolts[j] : kicks[j - jolts_n];
        if (k.z > 2.2) continue;
        float big = 0.16 + 0.62 * (1.0 - exp(-k.z * 2.4)), amount = clamp(dry * 1.5 - 0.35, 0.0, 1.0) * k.w * exp(-k.z * 1.9) * (1.0 - exp(-k.z * 30.0));
        vec3 c = vec3(k.x, ground(k.xy) + 0.05 + 0.26 * (1.0 - exp(-k.z * 1.8)), k.y) - eye;
        float along = dot(c, rd);
        if (amount < 0.01 || along < 0.3 || along > end + big * 0.5) continue;
        vec3 off = eye + rd * along - (c + eye);
        float body = exp(-dot(off * vec3(1.0, 1.7, 1.0), off * vec3(1.0, 1.7, 1.0)) / (big * big * 0.42));
        body *= smoothstep(0.20, 0.75, fbm(off.xy / big * 1.7 + vec2(float(j) * 7.0, -k.z * 0.9)) + 0.35 * body);
        col = mix(col, sand, clamp(body * amount * 1.15, 0.0, 0.85));
    }
    for (int j = 0; j < bubbles_n; j++) {
        float a = bubbles[j].z - bubbles[j].w;
        if (a < 0.0 || a > 0.7) continue;
        vec2 b = bubbles[j].xy;
        float base = ground(b), soft = 1.0 - textureLod(shape, toMap(b), 0.0).y;
        for (int i = 0; i < 9; i++) {
            vec2 h = hash2(b * 31.0 + float(i) * 3.7);
            vec3 v = vec3(cos(h.x * TAU) * (0.25 + 0.4 * h.y), 1.15 + 0.9 * h.y, sin(h.x * TAU) * (0.25 + 0.4 * h.y)), c = vec3(b.x, base + 0.10, b.y) + v * a - vec3(0.0, 3.2 * a * a, 0.0) - eye;
            float along = dot(c, rd), r = 0.011 + 0.016 * h.x;
            if (along < 0.3 || along > end) continue;
            vec3 off = rd * along - c;
            float in_ = smoothstep(r, r * 0.7, length(off)) * (1.0 - dry);
            col = mix(col, vec3(0.12, 0.08, 0.055) + air * 0.7 * smoothstep(0.2, 1.0, off.y / r) , in_ * soft);
        }
    }
    return col;
}

void main() {
    vec3 sum = vec3(0.0);
    for (int y = 0; y < AA; y++) for (int x = 0; x < AA; x++) {
        vec2 q = gl_FragCoord.xy + (vec2(x, y) + 0.5) / float(AA) - 0.5;
        vec3 c = shot((q - vec2(0.5 * frame.x, horizon * frame.y)) / (0.5 * min(frame.x, frame.y)));
        sum += c / (1.0 + 0.32 * max(c.r, max(c.g, c.b)));
    }
    vec3 c = sum / float(AA * AA) * 1.22;
    vec2 v = gl_FragCoord.xy / frame - 0.5;
    c *= 1.0 - 0.45 * dot(v, v);
    c = pow(clamp(c, 0.0, 1.0), vec3(0.80));
    o = vec4(c + (hash(gl_FragCoord.xy + fract(now) * 61.0) - 0.5) / 255.0, 1.0);
}
"""


class MudPlain:
    """The plain, drawn for one moment at a time (``render``)."""

    def __init__(self, width: int, height: int, samples: int = 2):
        from core import gpu
        ctx = self.ctx = gpu.context()
        self.W, self.H, self.samples = int(width), int(height), int(samples)
        fine = min(1.0, max(0.5, min(self.W, self.H) / 1080.0))
        self.map = int(2000 * fine), int(3000 * fine)
        self._ground = ctx.program(vertex_shader=_VS, fragment_shader=_GROUND)
        self._view = ctx.program(vertex_shader=_VS, fragment_shader=_VIEW)
        self._shape, self._look = (ctx.texture(self.map, 4, dtype="f2") for _ in range(2))
        for t in (self._shape, self._look):
            t.repeat_x = t.repeat_y = False
        self._shape.filter = (0x2703, 0x2601)                            # LINEAR_MIPMAP_LINEAR, LINEAR
        self._bake = ctx.framebuffer([self._shape, self._look])
        self._river, self._dyes = (ctx.texture((RIVER, 1), n, dtype="f4") for n in (2, 3))
        for t in (self._river, self._dyes):
            t.repeat_x = t.repeat_y = False
        self._out = ctx.framebuffer([ctx.texture((self.W, self.H), 3, dtype="f1")])
        self._vao = {p: ctx.vertex_array(p, []) for p in (self._ground, self._view)}

    @staticmethod
    def _set(program, **values) -> None:
        for name, v in values.items():
            if name not in program:
                continue
            if isinstance(v, np.ndarray):
                program[name].write(v.astype("f4").tobytes())
            else:
                program[name].value = v

    def render(self, eye, now: float, dry: float, kicks=(), jolts=(), ticks=(), bubbles=(), marks=(), river=None, dyes=None, pen: float = 3.3,
               chord=((1.0, 0.4, 0.2),) * 3, glow: float = 0.5, shine: float = 0.0, punch: float = 0.0, haze: float = 0.0, horizon: float = 0.7,
               lens: float = 1.35, turn: float = 0.0, lean: float = 0.0, sun=(-0.20, 0.13)) -> np.ndarray:
        """The picture (H, W, 3) uint8. ``river`` is (RIVER, 2): where it runs (x) and how wide, from the camera to the pen;
        ``dyes`` (RIVER, 3) its colours, 0..1."""
        import moderngl
        ctx, rows = self.ctx, {}
        for name, given in (("kicks", kicks), ("jolts", jolts), ("ticks", ticks), ("bubbles", bubbles)):
            a = np.zeros((MAX[name], 4), np.float32)
            given = np.asarray(list(given)[-MAX[name]:], np.float32).reshape(-1, 4)
            a[: len(given)] = given
            rows[name], rows[name + "_n"] = a, len(given)
        m = np.zeros(MAX["marks"], np.float32)
        marks = list(marks)[: MAX["marks"]]
        m[: len(marks)] = marks
        self._river.write(np.asarray(np.zeros((RIVER, 2)) if river is None else river, np.float32).tobytes())
        self._dyes.write(np.asarray(np.zeros((RIVER, 3)) if dyes is None else dyes, np.float32).tobytes())
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        eye = tuple(float(v) for v in eye)
        dry = float(np.clip(dry, 0.0, 1.0))
        self._bake.use()
        self._river.use(0)
        self._set(self._ground, eye=eye, dry=dry, marks=m, marks_n=len(marks), river=0, pen=float(pen), size=tuple(map(float, self.map)), **rows)
        self._vao[self._ground].render(moderngl.TRIANGLES, vertices=3)
        self._shape.build_mipmaps()
        self._out.use()
        for i, t in enumerate((self._shape, self._look, self._river, self._dyes)):
            t.use(i)
        self._set(self._view, eye=eye, dry=dry, shape=0, look=1, river=2, dyes=3, pen=float(pen), horizon=float(horizon), lens=float(lens), now=float(now),
                  lean=float(lean), glow=float(glow), shine=float(shine), punch=float(punch), haze=float(haze), frame=(float(self.W), float(self.H)), chord=np.asarray(chord, np.float32).reshape(3, 3),
                  pull=(float(turn), float(sun[0]), float(sun[1])), AA=self.samples, **rows)
        self._vao[self._view].render(moderngl.TRIANGLES, vertices=3)
        return np.frombuffer(self._out.read(components=3, alignment=1), np.uint8).reshape(self.H, self.W, 3)[::-1].copy()

    def ground(self) -> dict:
        """What the last picture stood on, as baked: ``height``, ``crack``, ``wet``, ``river``, each (z, x), near first."""
        a = np.frombuffer(self._shape.read(), np.float16).reshape(self.map[1], self.map[0], 4).astype(np.float32)
        return dict(zip(("height", "crack", "wet", "river"), np.moveaxis(a, 2, 0)))

    def place(self, x: float, z: float, eye) -> tuple:
        """Where a point of the plain is in ``ground()``: (row, column)."""
        ahead = max(z - eye[2], 1e-3)
        u, v = 0.5 + 0.5 * (x - eye[0]) / (0.45 + 0.95 * ahead), np.log(ahead / NEAR) / np.log(FAR / NEAR)
        return int(np.clip(v * self.map[1], 0, self.map[1] - 1)), int(np.clip(u * self.map[0], 0, self.map[0] - 1))
