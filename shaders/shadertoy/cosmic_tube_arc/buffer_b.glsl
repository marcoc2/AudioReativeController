// title: Cosmic tube: what is on its wall, and the stars behind it
// iChannel0: buffer_a

uniform float u_play = 0.5;
uniform float u_glow = 0.6;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_fine = 2.0;

#include "petals.glsl"
#include "mandala.glsl"

const vec3 GOLD = vec3(1.0, 0.62, 0.22);

void colours(float k, out vec3 a, out vec3 b, out vec3 c) {           // of the k-th stretch: the chord it came in sight with
    vec4 kept = texelFetch(iChannel0, ivec2(int(mod(k, float(KEPT))), 0), 0);
    float chord = kept.w == k ? kept.x : u_chord;
    a = noteHue(noteOf(chord, 0), 0.0); b = noteHue(noteOf(chord, 1), second()); c = noteHue(noteOf(chord, 2), third());
}

// where a ray leaves the tube of radius R, from t on
float leave(vec3 ro, vec3 rd, float R, float t) {
    for (int i = 0; i < 90; i++) {
        vec3 p = ro + rd * t;
        float d = R - length(p.xy - axis(p.z));
        if (d < 0.0008 * t || t > 44.0) break;
        t += max(d, 0.0004) * 0.78;
    }
    return t;
}

// a mandala, flat: q from its middle, its radius 1
void mandala(vec2 q, vec3 h, vec3 a, vec3 b, vec3 c, float f, inout vec3 col, inout float shade) {
    float r = length(q);
    if (r > 1.35) return;
    float flash = 1.1 * exp(-5.0 * u_snare_t), play = 0.45 + 0.45 * u_play, n = h.x < 0.35 ? 6.0 : h.x < 0.75 ? 8.0 : 10.0, half_ = 0.5 * TAU / n;
    q = mat2(cos(u_bar * 0.35), sin(u_bar * 0.35), -sin(u_bar * 0.35), cos(u_bar * 0.35)) * q;
    vec3 heart = mix(vec3(1.0, 0.66, 0.36), vec3(1.0), 0.25);
    col += shade * heart * (exp(-r * r / 0.0035) * 1.8 + exp(-r / (0.055 + 0.11 * u_level)) * (0.4 + 1.9 * u_level) + 0.5 * line(r - 0.085, 0.006, f) + 0.4 * line(r - 0.115, 0.003, f));
    ring(q, 0.30, n, half_, 3.0, b, a, f, play, flash, col, shade);
    ring(q, 0.47, n, 0.0, h.y < 0.5 ? 0.0 : 3.0, a, b, f, play, flash, col, shade);
    ring(q, 0.65, n, half_, h.y < 0.5 ? 3.0 : 0.0, c, a, f, play * 0.9, flash, col, shade);
    ring(q, 0.84, 2.0 * n, 0.0, h.z < 0.5 ? 0.0 : 1.0, b, c, f, play * 0.75, flash, col, shade);
    ring(q, 1.04, 2.0 * n, 0.5 * half_, 3.0, a, b, f, play * 0.6, flash, col, shade);
}
vec3 galaxy(vec2 q, vec3 h, vec3 a, vec3 b) {
    q.y *= 1.5;
    float r = length(q), arm = 0.5 + 0.5 * cos(2.0 * atan(q.y, q.x) + 5.5 * log(r + 0.03) * (h.x < 0.5 ? 1.0 : -1.0) - u_bar * 0.5);
    float dust = 0.55 + 0.45 * noise3(vec3(q * 11.0, h.y * 30.0));
    vec2 g = q * 34.0; vec3 s = hash32(floor(g) + 40.0 * h.xy);
    float star = smoothstep(0.20, 0.0, length(fract(g) - 0.2 - 0.6 * s.xy)) * step(0.72, s.z);
    return (mix(a, b, smoothstep(0.1, 0.8, r)) * (0.75 * pow(arm, 2.2) + 0.12) * dust + star * (0.4 + arm) * 0.8) * exp(-r * 3.1) * 1.8 + vec3(1.0, 0.80, 0.58) * exp(-r * r / 0.008) * 1.8;
}
void planet(vec2 q, vec3 h, vec3 a, vec3 b, float f, inout vec3 col, inout float shade) {
    float r = length(q), R = 0.42, in_ = smoothstep(f, -f, r - R);
    vec2 e = mat2(0.94, 0.34, -0.34, 0.94) * q; e.y *= 3.6;
    float hoop = length(e), ringed = smoothstep(0.56, 0.60, hoop) * smoothstep(0.98, 0.92, hoop) * (0.45 + 0.55 * sin(hoop * 90.0) * smoothstep(0.02, 0.006, f)), front = step(e.y, 0.0);
    vec3 n = vec3(q / R, sqrt(max(1.0 - r * r / (R * R), 0.0)));
    float day = max(dot(n, normalize(vec3(-0.6, 0.5, 0.6))), 0.0), belt = 0.6 + 0.4 * sin(q.y * 34.0 + 3.0 * noise3(vec3(q * 7.0, h.z * 20.0)));
    col += shade * mix(a, vec3(1.0), 0.25) * ringed * front * 0.8; shade *= 1.0 - 0.75 * ringed * front;
    col += shade * in_ * (mix(a, b, belt) * (0.06 + 1.0 * day) + b * pow(1.0 - n.z, 3.0) * 0.9);
    shade *= 1.0 - in_;
    col += shade * (mix(a, vec3(1.0), 0.25) * ringed * 0.6 + b * exp(-max(r - R, 0.0) / 0.05) * 0.28);
}

// a river of light down the tube: threads that wind together, spread, and are drawn into a knot again
vec3 river(float u, float v, float i, vec3 tone, vec3 other, float fu, float fv) {
    float s = hash1(i + 3.0), k = 0.36 + 0.22 * hash1(i + 9.0), ph = TAU * hash1(i + 17.0);
    float mid = TAU * (i * 0.382) + 1.15 * sin(v * k + ph) + 0.45 * sin(v * k * 2.3 + 2.0 * ph), slope = 1.15 * k * cos(v * k + ph) + 1.03 * k * cos(v * k * 2.3 + 2.0 * ph);
    float open_ = abs(sin(0.5 * (v * (0.55 + 0.25 * s) + 3.0 * ph))), W = 0.03 + (0.60 + 0.35 * u_low) * open_ * sqrt(open_);         // drawn to a point, as a field's lines are
    float d = mod(u - mid + 0.5 * TAU, TAU) - 0.5 * TAU, x = d / W;
    if (abs(x) > 2.4) return vec3(0.0);
    const float N = 13.0;
    float id = floor(x * N), h = hash1(id + 61.0 * i), room = W / N, lean = 1.0 / sqrt(1.0 + slope * slope), f = max(fu, 0.35 * fv * abs(slope)) * lean;
    float off = abs(fract(x * N) - 0.5) * room * lean, thin = min(0.0035 + 0.0045 * h, 0.24 * room), w = max(thin, 0.8 * f);
    float dense = smoothstep(1.0, 3.0, room / max(f, 1e-5)), body = exp(-x * x * 1.1);
    float on = mix(min(2.0 * thin / room, 1.0) * 0.55, exp(-off * off / (w * w)) * thin / w, dense);
    float run = v * (0.55 + 0.5 * h) + h * 9.0 - u_bar * (1.5 + 2.0 * h), fr = fract(run), lead = exp(-4.5 * (1.0 - fr)) * smoothstep(1.0, 0.985, fr);
    float along = (fr - 0.985) / (0.55 + 0.5 * h), size = min(max(0.011 + 0.012 * h * h, 1.1 * f), 0.75 * room + 0.004);
    float pearl = smoothstep(size, size * 0.3, length(vec2(off, along * 0.55))) * smoothstep(0.02, 0.05, room);
    vec3 hue = mix(tone, other, smoothstep(0.55, 0.95, h));
    if (h > 0.84) hue = GOLD;
    vec3 col = hue * on * body * (0.55 + 2.4 * lead) * (0.8 + 1.4 * u_play) * smoothstep(0.0, 0.25, W);
    col += tone * exp(-x * x * 2.0) * (0.07 + 0.16 * u_play) * min(0.30 / W, 1.0);                                              // the glow of all of them
    col += mix(hue, vec3(1.0, 0.88, 0.66), 0.6) * pearl * body * (1.6 + 2.5 * exp(-u_hat_t / 0.08) * step(0.5, h));
    return col + mix(tone, vec3(1.0, 0.9, 0.8), 0.65) * exp(-(d * d + pow(open_ / (0.275 + 0.125 * s), 2.0)) / 0.004) * 1.4;           // the knot
}

vec3 wall(vec3 p, float t, vec3 rd, float px) {
    vec2 r = p.xy - axis(p.z), out_ = normalize(r);
    float th = atan(r.y, r.x), u = th, v = p.z, here = v - way();                                   // round it, and along it
    float graze = max(abs(dot(rd, normalize(vec3(out_, -dot(out_, (axis(p.z + 0.01) - axis(p.z - 0.01)) / 0.02))))), 0.03);
    float fu = px * t, fv = px * t / graze, f = sqrt(fu * fv);
    float part = floor(v / PART);
    vec3 a, b, c, col = vec3(0.0); float shade = 1.0;
    float snare = exp(-5.0 * u_snare_t), wave = exp(-pow((here - 15.0 * u_kick_t) / 0.35, 2.0)) * exp(-2.6 * u_kick_t);

    // the crowns: petals of the lotus all round the tube, their tips towards us
    for (int i = 1; i >= 0; i--) {
        float k = part + float(i) + 0.0, at = k * PART, x = at - v, kind = mod(k, 3.0);
        if (x < -0.12 || x > 1.75) continue;
        colours(k, a, b, c);
        if (kind == 1.0) { c = a; a = GOLD; }
        float beads = kind == 0.0 ? 72.0 : 96.0, near = smoothstep(9.0, 2.0, at - way());
        float g = fract(th / TAU * beads) - 0.5, dot_ = smoothstep(0.34, 0.16, length(vec2(g, (x + 0.05) / TAU * beads))), hoop = smoothstep(0.03, 0.0, abs(length(vec2(g, (x + 0.05) / TAU * beads)) - 0.42) - 0.02);
        col += shade * (mix(a, vec3(1.0), 0.3) * dot_ * (0.7 + 1.2 * snare) + b * hoop * 0.5 + (line(x, 0.008, fv) + line(x + 0.10, 0.008, fv)) * mix(a, vec3(1.0), 0.3) * 1.3);
        shade *= 1.0 - 0.8 * smoothstep(-0.11, -0.10, x) * smoothstep(0.01, 0.0, x);
        if (x <= 0.0) continue;
        float n = kind == 2.0 ? 16.0 : 12.0, h = 0.5 * TAU / n;
        vec2 e = vec2(sin(th + 0.1 * u_bar), cos(th + 0.1 * u_bar));
        float flash = 1.1 * snare + 0.8 * wave, play = 0.5 + 0.4 * u_play, ff = f * 0.8;
        // a petal's root is hidden under the hoop: the crown is what shows from its waist on
        float len = 0.55 + 0.45 * near;
        ring(e * (0.52 + x * 0.48 / (0.55 * len)), 1.0, n, 0.0, kind == 1.0 ? 0.0 : 3.0, a, b, ff, play, flash, col, shade);
        ring(e * (0.52 + x * 0.48 / (0.95 * len)), 1.0, n, h, 0.0, b, a, ff, play * 0.9, flash, col, shade);
        if (kind != 2.0) ring(e * (0.52 + x * 0.48 / (1.40 * len)), 1.0, n, 0.0, kind == 0.0 ? 2.0 : 0.0, c, b, ff, play * 0.8, flash, col, shade);
    }

    // mandalas, galaxies and planets, pasted on it
    const float ROW = 2.0;
    float row = floor(v / ROW);
    for (int j = -1; j <= 1; j++) for (int i = 0; i < 3; i++) {
        vec2 id = vec2(mod(row + float(j), 2048.0), float(i)); vec3 h = hash32(id * 1.7 + 5.0), g = hash32(id * 2.9 + 77.0);
        float size = mix(0.42, 0.88, h.z), across = mod(u - TAU * ((float(i) + 0.35 * (h.x - 0.5)) / 3.0 + 0.19 * (row + float(j))) + 0.5 * TAU, TAU) - 0.5 * TAU;
        vec2 q = vec2(across, (v - (row + float(j) + 0.5 + 0.5 * (h.y - 0.5)) * ROW) / 1.45) / size;
        if (dot(q, q) > 1.9) continue;
        colours(floor((row + float(j) + 0.5) * ROW / PART), a, b, c);
        if (g.y > 0.72) a = mix(a, GOLD, 0.8);
        if (g.x < 0.64) mandala(q, g, a, b, c, f / size * 0.8, col, shade);
        else if (g.x < 0.86) col += shade * galaxy(q, g, mix(a, vec3(1.0, 0.5, 0.7), 0.3), b) * (0.8 + 0.4 * u_play);
        else planet(q * 1.15, g, a, b, f / size * 0.8, col, shade);
    }

    // the rivers wind over them
    colours(part, a, b, c);
    vec3 a2, b2, c2; colours(part + 1.0, a2, b2, c2);
    float m = smoothstep(0.0, 1.0, v / PART - part); a = mix(a, a2, m); b = mix(b, b2, m); c = mix(c, c2, m);
    vec3 light = river(u, v, 0.0, a, c, fu, fv) + river(u, v, 1.0, b, a, fu, fv) + river(u, v, 2.0, GOLD, c, fu, fv) + river(u, v, 3.0, c, b, fu, fv);
    col += light * mix(0.45, 1.0, shade);

    // trails: comets that run ahead down the wall, each with its tail; a crash sends many
    float burst = exp(-u_crash_t / 1.0);
    for (int i = 0; i < 2; i++) {
        float lanes = i == 0 ? 60.0 : 110.0, lane = floor(u / TAU * lanes + 0.5 * lanes), h = hash1(lane + 200.0 * float(i));
        float y = v * 0.16 - u_bar * (0.5 + 0.9 * h) + h * 31.0, id = floor(y), fr = fract(y); vec3 g = hash32(vec2(lane + 200.0 * float(i), mod(id, 4096.0)));
        if (g.x > 0.30 + 0.45 * burst) continue;
        float off = (fract(u / TAU * lanes + 0.5 * lanes) - 0.5) * TAU / lanes, w = max(0.004, 0.8 * fu), edge = smoothstep(0.5, 0.3, abs(off) * lanes / TAU), tail = exp(-7.0 * (0.9 - fr)) * step(fr, 0.9) * smoothstep(0.0, 0.2, fr), head = exp(-(off * off + pow((fr - 0.9) / 0.16 * 0.45, 2.0)) / max(0.00012, fu * fu)) * edge;
        vec3 tone = g.y < 0.35 ? GOLD : g.y < 0.7 ? b : a;
        col += (tone * exp(-off * off / (w * w)) * (0.004 / w) * tail * 1.0 + mix(tone, vec3(1.0), 0.6) * head * 1.6) * mix(0.5, 1.0, shade) * (0.8 + burst);
    }
    col += wave * (a + 0.35) * 0.45;
    return col;
}
float covered(vec3 c) { return clamp(1.3 * max(c.r, max(c.g, c.b)), 0.0, 1.0); }

// the stars and the mist behind the wall: further tubes round it, that move less
vec3 behind(vec3 p, float R, float px, float t) {
    vec2 r = p.xy - axis(p.z); float th = atan(r.y, r.x) / TAU + 0.5;
    vec3 a, b, c; colours(floor(p.z / PART), a, b, c);
    vec3 q = vec3(normalize(r) * R, p.z * 0.75), col = vec3(0.0);
    float mist = noise3(q * 0.9 + 3.0) * 0.6 + noise3(q * 2.1) * 0.3 + noise3(q * 4.7) * 0.15, dark = noise3(q * 1.6 + 20.0);
    col += mix(vec3(0.05, 0.05, 0.42), a * 0.8, smoothstep(0.4, 0.75, dark)) * pow(max(mist - 0.28, 0.0), 1.7) * 2.6 * (0.7 + 0.6 * u_low);
    for (int i = 0; i < 2; i++) {
        vec2 n = i == 0 ? vec2(70.0, 9.0) : vec2(150.0, 20.0), g = vec2(th * n.x, p.z * n.y * 0.55), id = floor(g); vec3 h = hash32(vec2(mod(id.x, n.x), mod(id.y, 4096.0)) + 300.0 * float(i) + 50.0 * R);
        vec2 d = (g - id - 0.1 - 0.8 * h.xy) / vec2(n.x / (TAU * R), n.y * 0.55);
        float size = max(0.007 + 0.010 * h.z * h.z, 1.1 * px * t), blink = 0.65 + 0.35 * sin(iTime * (2.0 + 5.0 * h.x) + 40.0 * h.y);
        col += mix(vec3(1.0), h.x < 0.5 ? b : GOLD, 0.45) * exp(-dot(d, d) / (size * size) * 2.0) * step(0.55, h.z) * blink * (0.008 / size) * 1.3 * (1.0 + 1.5 * exp(-u_hat_t / 0.08) * step(0.8, h.z));
    }
    return col;
}

vec3 look(vec2 frag) {
    vec3 ro, rd; mat3 axes; float lens;
    camera(frag, iResolution.xy, ro, rd, axes, lens);
    float px = 1.4 / (min(iResolution.x, iResolution.y) * lens), R = 1.0 + 0.05 * u_low;
    float t = leave(ro, rd, R, 0.02), t2 = leave(ro, rd, 1.45, t), t3 = leave(ro, rd, 2.2, t2);
    vec3 a, b, c; colours(floor(way() / PART) + 3.0, a, b, c);
    float seen = exp(-max(t - 3.0, 0.0) / 9.0);
    vec3 col = vec3(0.0), on = t < 43.0 ? wall(ro + rd * t, t, rd, px) : vec3(0.0);
    vec3 back = behind(ro + rd * t2, 1.45, px, t2) * exp(-t2 / 16.0) + 0.8 * behind(ro + rd * t3, 2.2, px, t3) * exp(-t3 / 18.0);
    col = on * seen + back * (1.0 - 0.85 * covered(on));
    // the light at the end of it: the voice
    float far = 1.0 - exp(-max(t - 5.0, 0.0) / 9.0);
    col += mix(a, vec3(1.0), 0.35) * pow(far, 1.7) * (0.10 + 1.9 * u_level);
    return col;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    int n = int(clamp(u_fine, 1.0, 4.0) + 0.5);
    vec3 col = vec3(0.0);
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) col += min(look(fragCoord + (vec2(i, j) + 0.5) / float(n) - 0.5), 4.0);
    col /= float(n * n);

    // what floats in the tube: bubbles and motes, out of focus as they come close
    vec3 ro, rd, a, b, c; mat3 axes; float lens;
    camera(fragCoord, iResolution.xy, ro, rd, axes, lens);
    vec2 uv = (2.0 * fragCoord - iResolution.xy) / min(iResolution.x, iResolution.y);
    colours(floor(way() / PART) + 1.0, a, b, c);
    for (int i = 0; i < 70; i++) {
        vec3 h = hash32(vec2(float(i), 3.0)), g = hash32(vec2(float(i), 19.0));
        float z = ro.z + mod(h.z * 14.0 - ro.z * (1.0 + 0.25 * g.x), 14.0), an = TAU * h.x + 0.2 * u_bar * (g.y - 0.5);
        vec3 p = (vec3(axis(z) + (0.25 + 0.68 * h.y) * vec2(cos(an), sin(an)), z) - ro) * axes;
        if (p.z < 0.12) continue;
        float blur = 0.010 * abs(1.0 / p.z - 0.45), size = (0.006 + 0.022 * g.z * g.z) * lens / p.z, R = size + blur, d = length(uv - p.xy / p.z * lens), ff = 1.5 / min(iResolution.x, iResolution.y);
        if (d > R + 2.0 * ff) continue;
        vec3 tone = g.y < 0.3 ? GOLD : g.y < 0.55 ? a : g.y < 0.8 ? b : c;
        float soft_ = max(0.25 * R, ff), disc = smoothstep(R, R - soft_, d), rim = smoothstep(soft_, 0.0, abs(d - R * 0.86));
        col += tone * (disc * 0.40 + rim * 0.38) * min(1.0, 0.0011 / (R * R) + 0.45) * smoothstep(14.0, 9.0, z - ro.z) * smoothstep(0.12, 0.35, p.z);
    }
    fragColor = vec4(col, 1.0);
}
