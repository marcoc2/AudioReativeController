// title: Star dive: the stars
// iChannel0: buffer_a
#include "opart.glsl"

uniform float u_rings = 4.0;
uniform float u_from = -99.0;
uniform float u_colour = 1.0;
uniform float u_crash_t = 99.0;
uniform float u_hat_t = 9.0;
uniform float u_span = 0.12;
uniform float u_frame = 1.0;
uniform float u_neon = 1.0;
uniform float u_drift = 1.0;
uniform float u_kick = 1.0;
uniform float u_fine = 2.0;

const float POINTS = 8.0;                                             // to a star
const float GROW = 0.262;                                             // the next star out is e^GROW as large
const float BORN = 0.05;                                              // how large a star is when its bar plays (its hollows, in half widths)
const float FRAME = 0.135;                                            // a frame's width, in its star's size

vec3 hue(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }
float line(float d, float half_, float w) { return clamp((half_ - abs(d)) / w + 0.5, 0.0, 1.0) * min(2.0 * half_ / w, 1.0); }

void moment(float at, out vec4 a, out vec4 b) {
    int x = int(mod(at, float(KEPT)));
    a = texelFetch(iChannel0, ivec2(x % WIDE, x / WIDE), 0); b = texelFetch(iChannel0, ivec2(x % WIDE, x / WIDE + ROWS), 0);
}
void heard(float ago, out vec4 a, out vec4 b) {                       // what was played ``ago`` bars ago
    float now = floor(max(u_bar, 0.0) * SLOTS), at = clamp((max(u_bar, 0.0) - ago) * SLOTS, max(now - float(KEPT) + 2.0, 0.0), now), k = floor(at);
    vec4 a1, b1; moment(k, a, b); moment(min(k + 1.0, now), a1, b1);
    b = mix(b, b1, at - k); a.yz = mix(a.yz, a1.yz, at - k);
}
float shift(float chord) {                                            // near chords on the circle of fifths, near colours
    float k = mod((mod(chord, 128.0) - u_key) * 7.0, 12.0);
    return u_span * (k > 6.0 ? k - 12.0 : k) / 6.0;
}

struct Star { float size, turn, tip, moving, d, e, side, x, y; vec2 n; };
// star m, and the point p from it. d: how far outside its outline (its size 1), e: how far along from the hollow, x and y: across and
// out from the nearest hollow
Star star(float m, vec2 p, float flow) {
    Star s; s.size = BORN * exp(GROW * (flow - m));
    float ago = 0.30 * clamp(log(s.size / 0.07), 0.0, 5.0);           // a turn sets out from the middle, from star to star
    vec4 a, b; heard(ago, a, b);
    s.turn = 0.5 * (m + a.y);
    float mid = 4.0 * fract(a.y) * (1.0 - fract(a.y));                // while it turns, its points grow
    s.tip = 1.375 + 0.11 * mid; s.moving = mid;
    float cell = TAU / POINTS, th = atan(p.x, p.y) / cell - s.turn, near = floor(th + 0.5), at = (near + s.turn) * cell;
    vec2 out_ = vec2(sin(at), cos(at)), right = vec2(out_.y, -out_.x);
    vec2 q = vec2(dot(p, right), dot(p, out_)) / s.size; s.side = q.x < 0.0 ? -1.0 : 1.0;
    vec2 t = normalize(s.tip * vec2(sin(0.5 * cell), cos(0.5 * cell)) - vec2(0.0, 1.0)), f = vec2(abs(q.x), q.y - 1.0);
    s.d = dot(f, vec2(-t.y, t.x)); s.e = dot(f, t); s.x = q.x; s.y = q.y - 1.0;
    s.n = right * -t.y * s.side + out_ * t.x;
    return s;
}

// what fills a piece, by the ring it is in: a whirl, neon lines, a folded chequerboard, a dark one with a light running through it
vec3 inside(float m, Star s, float w, float tint, vec4 a, vec4 b) {
    float kind = mod(m, 4.0), d = s.d - FRAME * u_frame; vec3 c = vec3(0.0);
    if (kind < 0.5) {
        vec2 z = vec2(s.x, s.y - 0.41); float r = max(length(z), 1e-4), arms = 7.0;
        float v = oaWave(atan(z.x, z.y) * arms / TAU - 1.0 * log(r) - a.z, w * arms / (TAU * r) * 1.6);
        c = vec3(mix(0.03, 0.93, 0.5 + 0.5 * v)) * mix(vec3(1.0), vec3(0.74, 0.71, 0.78), smoothstep(0.08, 0.45, r));
        c = mix(c, vec3(1.0), line(d - 0.004, 0.004, w));
    } else if (kind < 1.5) {
        c = vec3(0.10, 0.012, 0.085);
        for (int i = 0; i < 6; i++) {
            float x = d - 0.034 - 0.074 * float(i), ends = smoothstep(0.62 - 0.05 * float(i), 0.20, s.e), on = ends * (1.0 - 0.10 * float(i));
            vec3 h = hue(tint - (i == 0 ? 0.0 : i == 1 ? 0.235 : 0.17 + 0.10 * float(i)));
            c += h * on * (1.15 * line(x, 0.013, w + 0.008) + 0.34 * exp(-abs(x) / 0.024)) + 0.18 * on * line(x, 0.006, w + 0.008);
            c += h * 0.30 * on * (line(x - 0.030, 0.0024, w) + line(x - 0.042, 0.0024, w));
        }
    } else if (kind < 2.5) {
        vec2 q = vec2(s.x / 0.158, d * 1.124 / 0.120);
        float v = oaWave(0.5 * q.x, 0.5 * w / 0.158) * oaWave(0.5 * q.y, 0.56 * w / 0.120);
        c = vec3(mix(0.03, 0.92, 0.5 + 0.5 * v));
    } else {
        c = vec3(0.020, 0.008, 0.045) + hue(tint - 0.42) * 0.26 * exp(-d / 0.06);
        float run = fract(u_bar * 0.5 + 0.13 * m) * 2.4 - 1.2, along = s.x;
        vec3 h = hue(tint);
        c += hue(tint + 0.17) * 0.75 * (line(d - 0.022, 0.0035, w) + line(d - 0.045, 0.0028, w));
        c += h * 0.8 * (line(d - 0.075, 0.0035, w) + 0.8 * line(d - 0.175, 0.003, w) + 0.5 * line(d - 0.095, 0.002, w));
        c += hue(tint - 0.42) * 0.7 * (line(d - 0.225, 0.0035, w) + line(d - 0.285, 0.003, w));
        float beam = smoothstep(0.075, 0.085, d) * smoothstep(0.175, 0.150, d), low = smoothstep(0.022, 0.03, d) * smoothstep(0.072, 0.06, d);
        float g = along - 0.45 * run, flash = 0.7 + 1.3 * exp(-u_hat_t / 0.10);
        c += h * beam * 1.15 * exp(-pow(g / 0.24, 2.0)) ;
        c += hue(tint + 0.17) * low * 0.95 * exp(-pow((g + 0.16) / 0.26, 2.0));
        c += vec3(1.0) * flash * exp(-pow(g / 0.060, 2.0) - pow((d - 0.120) / 0.038, 2.0));
    }
    return c;
}

vec3 draw(vec2 p, float px, float flow) {
    float r = max(length(p), 1e-5), first = ceil(flow - log(r / BORN) / GROW - 1e-4), m = first; Star s;
    for (int i = 0; i < 3; i++) { m = first + float(i); s = star(m, p, flow); if (s.d > 0.0) break; }
    Star o = star(m - 1.0, p, flow);                                  // the frame over this one
    float w = px / s.size, ago = (flow - m) / u_rings;
    vec4 a, b; heard(ago, a, b); vec4 a1, b1; heard(min(ago, 0.15), a1, b1); a.z = a1.z;
    float turn = shift(a.x), trio = mod(m, 3.0);
    float h = (trio < 0.5 ? 0.665 : trio < 1.5 ? 0.885 : 0.325) + turn * (trio < 0.5 ? 0.7 : trio < 1.5 ? -0.3 : 1.0);
    float ho = mod(m - 1.0, 3.0); ho = (ho < 0.5 ? 0.665 : ho < 1.5 ? 0.885 : 0.325) + turn;
    float thick = u_frame * (0.86 + 0.35 * b.z), d = s.d / thick, wd = w / thick;
    vec3 base = hue(h), tube = hue(h + (s.side < 0.0 ? -0.145 : 0.20));
    if (trio > 0.5 && trio < 1.5) tube = hue(h + (s.side < 0.0 ? -0.05 : 0.215));

    vec3 c = inside(m, s, w, trio < 0.5 ? 0.36 + turn : trio < 1.5 ? 0.36 + turn : 0.92 + turn, a, b);
    float under = -o.d * o.size / s.size;                             // the frame over it throws a shadow, and its own light
    c *= mix(0.16, 1.0, smoothstep(0.0, 0.24, under));
    c += hue(ho) * 0.30 * exp(-under / 0.055);
    float far = smoothstep(0.0, 1.0, (d - 0.125) / max(0.012, wd));
    float glow = (0.75 + 0.55 * b1.x + 0.5 * b1.w + 0.6 * s.moving) * u_neon;
    vec3 rim = mix(base * 0.26, tube * 0.16, 0.5) + base * 0.10 * smoothstep(0.13, 0.07, d);
    float lit = 0.62 + 0.42 * dot(s.n, normalize(vec2(0.75, 0.40)));
    vec3 face = base * lit * mix(0.95, 0.62, smoothstep(0.004, 0.052, d)) + 0.05 * lit;
    face = mix(face, vec3(1.0) * 0.6 + 0.6 * base, 0.75 * clamp((0.005 - d) / wd + 0.5, 0.0, 1.0) * min(0.005 / wd, 1.0));
    rim = mix(face, rim, clamp((d - 0.054) / wd + 0.5, 0.0, 1.0));
    c = mix(rim, c, far) * (1.0 - 0.65 * line(d - 0.0545, 0.0035, wd));
    float x = d - 0.070;
    c += tube * glow * (0.55 * exp(-abs(x) / 0.020) * smoothstep(0.050, 0.058, d) + 0.16 * 1.5 * exp(-abs(x) / 0.075) * smoothstep(0.050, 0.058, d));
    c = mix(c, mix(tube, vec3(1.0), 0.26) * (0.80 + 0.30 * glow), line(x, 0.0095, wd + 0.004));

    // the outlines alone, then the pieces, then their colours: each sets out from the middle
    float out_ = log(r / 0.02) / 4.2, open = u_bar - u_from;
    float drawn = smoothstep(0.0, 0.12, (open - 0.14) * 4.6 - out_), filled = smoothstep(0.0, 0.35, (open - 0.36) * 4.0 - out_);
    float tinted = smoothstep(0.0, 0.18, (open - u_colour) * 3.6 - out_);
    if (u_crash_t < 6.0) tinted *= smoothstep(0.0, 0.18, (u_crash_t - 0.12) * 0.9 - out_);
    float grey = 0.55 * dot(c, vec3(0.36, 0.44, 0.20)) + 0.45 * max(c.r, max(c.g, c.b));
    c = mix(vec3(1.25 * pow(grey, 1.55)), c, tinted);
    float reach = 0.60 * clamp(((open - 0.14) * 4.6 - out_) * 1.6, 0.0, 1.0);
    vec3 wire = vec3(1.0) * line(x, 0.0115, wd + 0.003) * smoothstep(0.0, 0.01, reach - s.e) + 0.25 * exp(-abs(x) / 0.02) * smoothstep(0.0, 0.05, reach - s.e) * step(0.0, x);
    c = mix(wire * drawn, c, filled);

    // too small to be seen: the light of all of it
    float lost = smoothstep(0.030, 0.10, w);
    return mix(c, mix(vec3(0.30), vec3(0.42, 0.30, 0.46), tinted) * filled, lost);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y), flow = max(u_bar, 0.0) * u_rings; int n = int(clamp(u_fine, 1.0, 4.0) + 0.5);
    float t = u_bar * TAU, punch = 1.0 + 0.045 * u_kick * exp(-u_kick_t / 0.14) * (1.0 - exp(-u_kick_t / 0.02));
    vec2 mid = u_drift * vec2(0.20 * sin(t / 7.0) + 0.07 * sin(t / 3.1), 0.26 * sin(t / 5.3 + 1.0) + 0.07 * cos(t / 2.7));
    vec2 lean = u_drift * vec2(0.20 * sin(t / 6.1 + 2.0), 0.16 * cos(t / 4.7)); float roll = u_drift * 0.30 * sin(t / 9.0);
    vec3 sum = vec3(0.0); vec2 p;
    for (int i = 0; i < n * n; i++) {
        vec2 at = fragCoord - 0.5 + (vec2(i % n, i / n) + 0.5) / float(n);
        p = flyUv((2.0 * at - iResolution.xy) / side, 1.6) - mid;
        p = mat2(cos(roll), -sin(roll), sin(roll), cos(roll)) * p / ((1.0 + dot(lean, p)) * punch);
        sum += min(draw(p, 2.0 / (side * float(n)), flow), vec3(3.0));
    }
    vec3 c = sum / float(n * n);
    float r = length(p), open = u_bar - u_from, star_ = smoothstep(0.0, 0.10, open) * (1.0 + 1.2 * exp(-u_kick_t / 0.12));
    vec2 q = abs(p);
    c += vec3(1.0, 0.97, 1.0) * star_ * (0.9 * exp(-r * r / 0.00016) + 0.16 * exp(-r / 0.035)
        + 0.22 * (exp(-q.y / 0.0035 - q.x / 0.07) + exp(-q.x / 0.0035 - q.y / 0.09)));
    fragColor = vec4(c, 1.0);
}
