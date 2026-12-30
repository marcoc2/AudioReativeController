// title: Lotus: the flower
// iChannel0: buffer_a
#include "../lib/fly.glsl"
#include "../lib/petals.glsl"

uniform float u_key = 0.0;
uniform float u_hue = 0.86;
uniform float u_petals = 8.0;
uniform float u_open = 0.5;
uniform float u_glow = 0.6;
uniform float u_twist = 0.0;

const int AA = 2;
const float GROW = 0.30;          // how much larger a ring is than the one born after it (log)
const float SEED = 0.030;         // the size a ring is born with

float placeOf(float note) { return u_hue + mod(7.0 * (floor(note + 0.5) - floor(u_key + 0.5)) + 1200.0, 12.0) / 12.0; }
vec3 noteHue(float note) { return hueOf(placeOf(note)); }
float noteOf(float packed_, int k) {
    int v = int(packed_ + 0.5);
    return float(v % 128 + (k > 0 ? (v / 128) % 32 : 0) + (k > 1 ? (v / 4096) % 32 : 0));
}

// the cup: how high a petal stands (towards the eye) at x, 0 its root .. 1 its tip. It curls up, so a ring always
// lies in front of the larger ones
float shut() { return 1.0 - clamp(u_open, 0.0, 1.0); }
float stand() { return 0.10 + 0.22 * shut(); }
float curl() { return 0.16 + 0.26 * shut(); }
float high(float x) { return stand() * x + curl() * x * x; }
float slope(float x) { return stand() + 2.0 * curl() * x; }
// where a ray from inside the cone z = m r leaves it. Every ring's cup lies between the cones of its root and of its tip
float cone(vec3 eye, vec3 dir, float m) {
    m = min(m, 0.95 * eye.z / max(length(eye.xy), 1e-4));
    float a = dir.z * dir.z - m * m * dot(dir.xy, dir.xy), b = eye.z * dir.z - m * m * dot(eye.xy, dir.xy), c = eye.z * eye.z - m * m * dot(eye.xy, eye.xy);
    float q = -(b + (b < 0.0 ? -1.0 : 1.0) * sqrt(max(b * b - a * c, 0.0))), t1 = q / (abs(a) < 1e-6 ? 1e-6 : a), t2 = c / (abs(q) < 1e-6 ? 1e-6 : q);
    if (t1 <= 0.0) t1 = 1e4;
    if (t2 <= 0.0) t2 = 1e4;
    return min(min(t1, t2), 1e4);
}

vec3 look(vec2 uv, float px) {
    vec3 eye = flying() ? flyEye() : vec3(0.0, 0.0, 3.2), to = flying() ? flyTo() : vec3(0.0);
    float lens = flying() ? u_focal : 3.2;
    vec3 fwd = normalize(to - eye), side = normalize(cross(fwd, abs(fwd.y) > 0.99 ? vec3(0.0, 0.0, -1.0) : vec3(0.0, 1.0, 0.0))), up = cross(side, fwd);
    float c = cos(u_roll), s = sin(u_roll);
    if (flying()) uv = vec2(c * uv.x + s * uv.y, c * uv.y - s * uv.x);
    vec3 dir = normalize(fwd * lens + side * uv.x + up * uv.y);

    float now = ringNow(), born = floor(now), petals = clamp(floor(u_petals + 0.5), 3.0, 16.0), half_ = 0.5 * TAU / petals;
    vec3 col = vec3(0.0), light = vec3(0.0);
    float shade = 1.0, wave = SEED * exp(7.5 * max(u_snare_t, 0.0)), hit = exp(-2.2 * max(u_snare_t, 0.0));
    float near = length((eye - dir * eye.z / min(dir.z, -1e-3)).xy);
    float t0 = cone(eye, dir, stand()), reachR = length((eye + dir * cone(eye, dir, stand() + 1.35 * curl())).xy) / (1.35 * 1.09);
    // the first ring wide enough to reach this pixel, and on outwards until one covers it
    float first = floor(now - log(max(reachR, 1e-4) / SEED) / GROW);
    bool done = false;
    for (int i = 0; i < 17 && !done; i++) {
        float k = min(first, born) - float(i), age = now - k;
        if (k > born) continue;
        vec4 a = texelFetch(iChannel0, cell(k, 0), 0), b = texelFetch(iChannel0, cell(k, 1), 0);
        bool heard = a.w == k;
        if (!heard && u_begin > 0.5) break;                                        // before the first one there was no flower
        int bits = int(b.w + 0.5);
        // what fills it is the drum it was born with: a snare, a tuft; a kick, petals in petals; none, scales or a leaf
        float kind = mod(k, 4.0);
        if (heard) kind = a.z >= 0.0 ? a.z : ((bits & 2) != 0 ? 2.0 : ((bits & 1) != 0 ? 0.0 : (kind < 2.0 ? 1.0 : 3.0)));
        float big = mod(k, ringsInBar()) < 0.5 ? 1.0 : 0.0, R = SEED * exp(GROW * age) * (1.0 + 0.09 * big);
        // where the ray meets this ring's cup
        float t = t0, x = 0.0;
        for (int j = 0; j < 7; j++) {                                              // from beyond it, so it always closes in
            vec3 p = eye + dir * t;
            x = length(p.xy) / R;
            float F = p.z - R * high(x), dF = dir.z - slope(x) * dot(p.xy, dir.xy) / max(length(p.xy), 1e-4);
            t -= F / min(dF, -1e-3);
        }
        vec3 p = eye + dir * t;
        x = length(p.xy) / R;
        if (x > 1.35) continue;
        float f = px * t / lens / R;                                              // a pixel, on this ring
        float ang = atan(p.x, p.y) + (mod(k, 2.0) < 0.5 ? 0.0 : half_) + u_twist * (x - 0.5);
        float sector = floor(ang / (2.0 * half_) + 0.5), across = ang - sector * 2.0 * half_;
        float w = wide(x, half_), dw = (wide(x + 0.01, half_) - wide(x - 0.01, half_)) / 0.02;
        float d = (w - abs(across)) * x / sqrt(1.0 + x * x * dw * dw);
        float u = clamp(abs(across) / max(w, 1e-3), 0.0, 1.0);

        // the edge is one of the chord's notes; what fills the petal, a colour well across the wheel from it
        float turn = mod(k, 3.0), at = placeOf(heard ? noteOf(a.x, int(turn)) : u_key + 5.0 * k);
        float over = mod(k, 4.0) < 0.5 ? 0.46 : (mod(k, 4.0) < 1.5 ? 0.30 : (mod(k, 4.0) < 2.5 ? -0.36 : 0.58));
        vec3 edge = hueOf(at), two = hueOf(at + over);
        float play = heard ? 0.42 + 0.60 * a.y + 0.35 * b.y : 0.5;
        float flash = hit * exp(-4.5 * abs(log(max(R, 1e-4) / wave))) * 1.7 + 0.55 * exp(-1.6 * age) + ((bits & 8) != 0 ? exp(-2.0 * u_crash_t) : 0.0);
        vec3 neon = mix(edge, vec3(1.0, 0.97, 1.0), clamp(0.22 + 0.70 * flash, 0.0, 0.88)) * (1.35 + 0.80 * play + 1.4 * flash + 0.30 * big);

        float in_ = smoothstep(-f, f, d);
        if (d < 0.0) {                                                            // beside the petal: its light and its shadow on those below
            float reach = smoothstep(1.35, 1.10, x);
            light += shade * edge * (0.30 + 0.6 * flash) * play * exp(d / 0.032) * (0.4 + u_glow) * reach;
            shade *= 1.0 - 0.66 * exp(d / 0.10) * reach;
        }
        if (in_ > 0.0) {
            // the petal: dark at its heart, its own colour towards the edge, a soft fold along its rib
            float bulge = sqrt(max(1.0 - u * u, 0.0)), lit = 0.55 + 0.45 * bulge * smoothstep(1.05, 0.55, x);
            vec3 body = mix(vec3(0.010, 0.006, 0.030), edge * 0.16 + vec3(0.012, 0.004, 0.045), smoothstep(0.16, 0.0, d)) * (0.8 + 0.6 * lit);
            float fine = smoothstep(0.022, 0.006, f), veins = line(fract(u * 6.0) - 0.5, 0.030, f * 14.0) * smoothstep(0.50, 0.95, x) * fine;
            body += edge * veins * 0.32;
            vec3 out_ = vec3(p.xy / max(length(p.xy), 1e-4), 0.0), along = normalize(out_ + vec3(0.0, 0.0, slope(x))), sideways = vec3(out_.y, -out_.x, 0.0);
            vec3 n = normalize(cross(sideways, along) * sign(cross(sideways, along).z) + sideways * across / half_ * -0.55 - along * 0.35 * smoothstep(0.75, 1.0, x));
            float gloss = pow(max(dot(n, normalize(normalize(vec3(0.25, 0.75, 0.9)) - dir)), 0.0), 26.0);
            lit *= 0.62 + 0.55 * max(dot(n, normalize(vec3(-0.35, 0.65, 0.70))), 0.0);
            vec4 art = fill(kind, vec2(across * x, x), d, u, f, edge, two);
            body = mix(body, art.rgb * lit * (0.35 + play), art.a);
            body += edge * (exp(-d / 0.022) * 0.75 + exp(-d / 0.075) * 0.16) * play * (0.6 + u_glow);        // the neon's light on the petal
            body += (edge * 0.5 + 0.5) * gloss * 0.16;
            body *= smoothstep(0.26, 0.62, x) * 0.75 + 0.25;                      // deep between the petals it is dark
            body = mix(body, neon, line(d - 0.0065, 0.0058, max(f, 0.0022)));
            body += (edge * 0.4 + 0.6) * 1.6 * exp(-16.0 * max(u_hat_t, 0.0)) * exp(-60.0 * (abs(across) * x + abs(x - 0.985)));   // the hat, on the tips
            col += shade * in_ * body;
            shade *= 1.0 - in_;
            if (shade < 0.004) done = true;
        }
    }
    // the seed they are born from
    float far = near / min(SEED, 0.04 * length(eye)) / (1.0 + 2.2 * u_level * u_level);      // the voice makes it wider; close to it, no fog
    col += light + mix(noteHue(noteOf(u_chord, 0)), vec3(1.0), 0.55) * (0.9 * exp(-0.80 * far) + 0.022 * exp(-0.16 * far)) * (0.5 + 1.5 * u_level + 0.8 * hit);
    return col;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = 0.5 * min(iResolution.x, iResolution.y);
    vec3 col = vec3(0.0);
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        col += min(look((fragCoord + o - 0.5 * iResolution.xy) / side, 0.6 / side), 4.0);
    }
    fragColor = vec4(col / float(AA * AA), 1.0);
}
