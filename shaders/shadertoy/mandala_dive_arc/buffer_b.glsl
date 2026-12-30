// title: Mandala dive: the worlds
// iChannel0: buffer_a

uniform float u_level = 0.3;
uniform float u_play = 0.5;
uniform float u_low = 0.4;
uniform float u_glow = 0.6;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_fine = 2.0;

#include "petals.glsl"
#include "mandala.glsl"

float noise2(vec2 p) {
    vec2 i = floor(p), f = p - i; f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2(1, 0)), f.x), mix(hash2(i + vec2(0, 1)), hash2(i + vec2(1, 1)), f.x), f.y);
}
float cloud(vec2 p) { return 0.55 * noise2(p) + 0.28 * noise2(p * 2.1 + 3.7) + 0.17 * noise2(p * 4.3 + 9.1); }

// a small lotus, open towards us: q from its middle, its radius 1
void flower(vec2 q, float k, float seed, vec3 a, vec3 b, vec3 c, float f, float open_, inout vec3 col, inout float shade) {
    float r = length(q);
    if (r > 1.5) return;
    float flash = 0.8 * exp(-5.0 * u_snare_t), n = seed < 0.5 ? 6.0 : 8.0, h = 0.5 * TAU / n;
    vec3 heart = mix(vec3(1.0, 0.72, 0.42), vec3(1.0), 0.35);
    float eye = exp(-r * r / 0.006) * 1.6 + exp(-r / 0.10) * (0.85 + 0.8 * u_level);
    col += shade * heart * eye;
    ring(q, mix(0.30, 0.42, open_), n, seed * 9.0 + h, 3.0, b, a, f, 0.7, flash, col, shade);
    ring(q, mix(0.50, 0.68, open_), n, seed * 9.0, seed < 0.35 ? 0.0 : 3.0, a, b, f, 0.6, flash, col, shade);
    ring(q, mix(0.74, 1.00, open_), n, seed * 9.0 + h, seed > 0.6 ? 0.0 : 3.0, c, a, f, 0.5, flash, col, shade);
}

// rivers of light: the lines of a flow that springs from a few points and turns round them, with pearls that run along
vec3 rivers(vec2 q, float k, float layer, float f, vec3 a, vec3 b, vec3 c, vec2 door) {
    const float LINES = 144.0, PEARLS = 10.0;
    float psi = 0.0, phi = 0.0, close = 0.0;
    vec2 g = vec2(0.0);
    for (int j = 0; j < 4; j++) {
        float s = float(j) + 10.0 * layer, an = TAU * (of(k, 20.0 + s) * 0.5 + float(j) * 0.37 + 0.5 * layer);
        vec2 at = j == 0 ? door : door + (0.46 + 0.16 * of(k, 30.0 + s)) * vec2(cos(an), sin(an));
        vec2 m = j == 0 ? vec2(1.0, (of(k, 50.0) < 0.5 ? -1.0 : 1.0) * (0.6 + 0.2 * floor(3.0 * of(k, 40.0 + layer)))) : vec2(j == 2 ? 1.0 : -1.0, 0.1 * floor(9.0 * of(k, 40.0 + s) - 4.0));
        vec2 v = q - at; float r2 = max(dot(v, v), 1e-7), lr = 0.5 * log(r2), th = atan(v.y, v.x);
        psi += m.x * th + m.y * lr; phi += m.x * lr - m.y * th;
        g += vec2(m.x * v.x + m.y * v.y, m.y * v.x - m.x * v.y) / r2;
        if (j > 0) close += 0.0007 / (r2 + 0.0006) * (0.6 + 0.8 * u_play);
    }
    float steep = max(length(g), 1e-3), wide_ = TAU / (LINES * steep);                                      // from one line to the next
    float x = psi / TAU * LINES, id = mod(floor(x), LINES), h = hash1(id + 7.0 * layer + mod(k, 512.0) * 3.0);
    float seed = of(k, 60.0 + layer);
    float even = fract(psi / TAU), herd = 0.5 + 0.5 * sin(TAU * (2.0 * even + seed)) * cos(TAU * (3.0 * even + 2.0 * seed));       // they go in bundles
    herd = smoothstep(0.34 - 0.20 * u_low, 0.90, herd);
    float bundle = 0.5 + 0.5 * sin(TAU * (fract(psi / TAU) * 3.0 + seed * 5.0));
    vec3 hue = mix(mix(a, b, smoothstep(0.35, 0.65, bundle)), c, smoothstep(0.62, 0.85, hash1(id * 1.3 + 3.0)));
    hue = mix(hue, vec3(1.0, 0.62, 0.20), step(0.80, hash1(id * 2.7 + 11.0)));                          // a thread of gold here and there
    float fat = f / 0.7 * 0.5 * min(iResolution.x, iResolution.y);                                        // half the screen's short side, in this world: a thread close by is still a thread
    float off = abs(fract(x) - 0.5) * wide_, thin = min(min(0.0010 + 0.0017 * h * h, (0.0022 + 0.0028 * h) * fat), 0.20 * wide_), w = max(thin, 0.75 * f), dense = smoothstep(1.2, 3.5, wide_ / f);
    float on = mix(0.42 * thin / max(wide_, thin) * 2.0, exp(-off * off / (w * w)) * thin / w, dense);
    float run = phi / TAU * PEARLS + h * 7.0 - u_bar * (1.0 + floor(h * 3.0)), far = TAU / (PEARLS * steep), along = (fract(run) - 0.5) * far;
    float size = min(max(min(0.0034 + 0.0040 * h * h, (0.007 + 0.007 * h) * fat), 1.1 * f), 0.48 * wide_), pearl = smoothstep(size, size * 0.35, length(vec2(off, along * 0.6))) * dense * step(size * 2.2, far);
    float lead = exp(-6.0 * (1.0 - fract(run))) * smoothstep(1.0, 0.94, fract(run));                                                        // each pearl draws a brighter thread
    float play = 0.80 + 1.3 * u_play;
    vec3 col = hue * on * herd * play * (0.55 + 1.9 * lead);
    col += mix(hue, vec3(1.0, 0.86, 0.55), 0.65) * pearl * (0.35 + herd) * (1.2 + 2.2 * exp(-u_hat_t / 0.08) * step(0.5, h)) * step(0.35, fract(h * 17.0));
    col += mix(mix(a, b, smoothstep(0.35, 0.65, bundle)), a, 0.5) * herd * herd * (0.08 + 0.40 * u_low) * (0.6 + 0.5 * u_play) * smoothstep(1.0, 5.0, steep) * (0.55 + 0.45 * noise2(vec2(mod(x, LINES) * 0.35, phi * 3.0)));
    col += mix(hue, vec3(1.0), 0.55) * close;
    return col;
}

vec3 world(vec2 q, float k, float f, float age) {
    vec4 kept = texelFetch(iChannel0, ivec2(int(mod(k, float(KEPT))), 0), 0);
    float chord = kept.w == k ? kept.x : u_chord;
    vec2 door = doorOf(k), v = q - door;
    float r = length(q), rd = length(v), kind = mod(k, 4.0);
    vec3 a = noteHue(noteOf(chord, 0), 0.0), b = noteHue(noteOf(chord, 1), second()), c = noteHue(noteOf(chord, 2), third()), gold = vec3(1.0, 0.62, 0.22);
    if (kind == 1.0) { vec3 s = a; a = gold; c = s; }
    if (kind == 2.0) { a = mix(a, vec3(0.15, 0.30, 1.0), 0.6); b = mix(b, vec3(0.05, 0.65, 1.0), 0.4); }
    float near = smoothstep(-1.6, 0.8, age), snare = exp(-5.0 * u_snare_t), wave = exp(-pow((rd - DOOR - 1.5 * u_kick_t) / 0.05, 2.0)) * exp(-4.0 * u_kick_t);
    vec3 col = vec3(0.0); float shade = 1.0;

    // the frame of the door: rings of the lotus's petals, that open as one draws near
    float rim = rd - DOOR, n = kind == 1.0 ? 12.0 : kind == 3.0 ? 16.0 : 8.0 + 2.0 * floor(2.0 * of(k, 5.0)), h = 0.5 * TAU / n;
    vec2 e = turn(0.12 * u_bar * (of(k, 6.0) < 0.5 ? 1.0 : -1.0)) * v;
    float pearls = smoothstep(0.42, 0.18, length(vec2(fract(atan(e.y, e.x) / TAU * 120.0) - 0.5, (rim - 0.008) / 0.0078 * 0.5)));
    float band = line(rim - 0.013, 0.013, f), ea = atan(e.y, e.x) * 30.0;
    float braid = max(line(rim - 0.0205 - 0.0035 * sin(ea), 0.0008, f), line(rim - 0.0205 + 0.0035 * sin(ea), 0.0008, f));
    col += braid * mix(b, vec3(1.0), 0.3) * 1.3;
    col += band * (mix(a, vec3(1.0), 0.35) * pearls * (1.1 + 1.2 * snare) + a * 0.10) + line(rim - 0.028, 0.0016, f) * b * 1.1 + line(rim - 0.001, 0.0022, f) * mix(a, vec3(1.0), 0.5) * 1.5;
    shade *= 1.0 - band * 0.9;
    float grow = 0.55 + 0.45 * near, flash = 0.9 * snare + 0.8 * wave;
    ring(e, DOOR * (1.0 + 0.36 * grow), n, 0.0, kind == 1.0 ? 0.0 : kind == 2.0 ? 3.0 : 1.0, b, a, f, 0.45 + 0.4 * u_play, flash, col, shade);
    ring(e, DOOR * (1.0 + 0.72 * grow), n, h, kind == 0.0 ? 2.0 : 0.0, a, c, f, 0.35 + 0.4 * u_play, flash, col, shade);
    if (kind != 2.0) ring(e, DOOR * (1.0 + 1.12 * grow), n, 0.0, 3.0, c, b, f, 0.25 + 0.3 * u_play, flash, col, shade);

    // flowers round it
    for (int i = 0; i < 6; i++) {
        float s = float(i), an = atan(door.y, door.x) + TAU * (0.5 + (s - 2.5) * 0.135) + 0.5 * (of(k, 70.0 + s) - 0.5), size = mix(0.11, 0.24, pow(of(k, 80.0 + s), 1.4));
        vec2 at = door + (DOOR + 0.30 + size * 0.9 + 0.12 * of(k, 90.0 + s)) * vec2(cos(an), sin(an));
        vec2 p = turn(TAU * of(k, 100.0 + s)) * (q - at) / size;
        p.y *= 1.0 + 0.7 * of(k, 110.0 + s);                                                               // some are seen from the side
        if (length(at) + size > 0.97) continue;
        flower(turn(0.25 * u_bar * (i % 2 == 0 ? 1.0 : -1.0)) * p, k, of(k, 120.0 + s), a, b, c, f / size, near, col, shade);
    }

    // bubbles, the nearer ones larger
    for (int i = 0; i < 2; i++) {
        float grid = i == 0 ? 6.0 : 11.0, up = 0.10 + 0.08 * float(i);
        vec2 p = (door + v * exp(-up * age)) * grid + vec2(0.0, -0.15 * u_bar), id = floor(p); vec3 hh = hash32(id + mod(k, 512.0) * 5.0 + 50.0 * float(i));
        float size = mix(0.05, 0.22, hh.z * hh.z), d = length(p - id - 0.3 - 0.4 * hh.xy) - size, ff = f * grid;
        vec3 tone = hh.x < 0.4 ? b : hh.x < 0.75 ? c : gold;
        if (hh.y > 0.45) col += shade * tone * (0.20 * smoothstep(ff, -ff, d) * (0.6 + 0.8 * smoothstep(-size, 0.0, d)) + 0.55 * line(d + 0.012, 0.010, ff)) * smoothstep(-0.02, 0.05, rim);
    }

    vec3 back = rivers(q, k, 0.0, f, a, b, c, door);
    if (kind != 1.0) back += 0.6 * rivers(q, k, 1.0, f, b, c, gold, door);
    // the dust and the mist behind
    float mist = cloud(q * 3.2 + mod(k, 64.0) * 7.0 + 0.10 * vec2(sin(u_bar), cos(u_bar))), veil = cloud(q * 7.0 - mod(k, 64.0) * 3.0 + mist * 2.0);
    back += (a * 0.5 + vec3(0.05, 0.03, 0.30)) * pow(mist, 3.0) * (0.55 + 0.5 * u_low) * veil * 1.6;
    vec2 g = q * 46.0, id = floor(g); vec3 hh = hash32(id + mod(k, 512.0));
    float star = smoothstep(max(0.10, f * 46.0), 0.0, length(g - id - 0.2 - 0.6 * hh.xy)) * pow(hh.z, 14.0) * min(1.0, 0.012 / f * 0.4);
    back += mix(vec3(1.0), b, 0.5) * star * 3.0;
    col += back * mix(0.30, 1.0, shade) * smoothstep(-0.004, 0.03, rim);                                  // the rivers run over the petals too
    col += wave * (a + 0.3) * 0.22 * shade;

    // what the walls of the door it is seen through leave in the dark, and their rings of light
    float wall = 1.0 - r;
    col *= smoothstep(0.0, 0.20, wall) * 0.82 + 0.18;
    float hoop = abs(fract(wall * 38.0) - 0.5) / 38.0;
    col += c * smoothstep(0.13, 0.0, wall) * (0.5 * line(hoop, 0.0010, f) * (0.4 + 0.6 * step(0.35, hash1(floor(wall * 38.0) + floor(atan(q.y, q.x) * 9.0)))) + 0.05);
    return col;
}

vec3 look(vec2 uv, float px) {
    float s = dived(), K = floor(s), f = s - K, big = WIDE * exp(-log(DOOR) * f);
    uv -= aim();
    vec2 q = endOf(K) + turn(-leanOf(K) * f) * uv / big;
    // out to the world two doors up, then in through every door this pixel lies in
    float k = K, scale = big;
    for (int i = 0; i < 2; i++) { k -= 1.0; q = doorOf(k) + DOOR * (turn(-leanOf(k)) * q); scale /= DOOR; }
    for (int i = 0; i < 8; i++) {
        vec2 v = q - doorOf(k);
        if (length(v) > DOOR) break;
        q = turn(leanOf(k)) * v / DOOR; k += 1.0; scale *= DOOR;
    }
    float r = length(uv);
    vec3 col = world(q, k, px / scale, s - k);
    col *= mix(1.0, 0.38, smoothstep(0.75, 1.9, s - k));                                                    // a world gone by is out of the light
    col *= mix(0.30, 1.0, smoothstep(-3.3, -1.5, s - k));                                                   // and one far below not yet in it
    vec3 deep = noteHue(noteOf(u_chord, 0), 0.0);
    col += mix(deep, vec3(1.0), 0.45) * ((0.15 + 1.6 * u_level) * 0.8 * exp(-r / (0.03 + 0.05 * u_level)) + 0.55 * u_level * exp(-r / 0.20));      // the light at the end of it

    // sparks that fly past, faster than the worlds do; a crash lets out many
    float an = atan(uv.y, uv.x) / TAU, burst = exp(-u_crash_t / 0.8);
    for (int i = 0; i < 3; i++) {
        float cells = 26.0 + 13.0 * float(i), y = log(max(r, 1e-3)) * 2.4 - s * (4.2 + 1.3 * float(i)), row = floor(y);
        float x = (an + hash1(row + 31.0 * float(i))) * cells, col_ = mod(floor(x), cells); vec3 h = hash32(vec2(col_ + 100.0 * float(i), mod(row, 4096.0)));
        if (h.z > 0.16 + 0.5 * burst) continue;
        vec2 d = vec2((fract(x) - 0.3 - 0.4 * h.x) / cells * TAU * r, (fract(y) - 0.3 - 0.4 * h.y) / 2.4 * r);
        float size = r * mix(0.010, 0.026, h.y), in_ = smoothstep(1.0, 0.45, length(d / vec2(size, size * (1.7 + 2.0 * burst))));
        vec3 tone = h.x < 0.35 ? vec3(1.0, 0.60, 0.20) : noteHue(noteOf(u_chord, h.x < 0.7 ? 0 : 1), h.x < 0.7 ? 0.0 : second());
        col += tone * in_ * smoothstep(0.10, 0.6, r) * (0.55 + 0.9 * burst);
    }
    return col;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = 0.5 * min(iResolution.x, iResolution.y);
    int n = int(clamp(u_fine, 1.0, 4.0) + 0.5);
    vec3 col = vec3(0.0);
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
        vec2 o = (vec2(i, j) + 0.5) / float(n) - 0.5;
        col += min(look((fragCoord + o - 0.5 * iResolution.xy) / side, 0.7 / side), 4.0);
    }
    fragColor = vec4(col / float(n * n), 1.0);
}
