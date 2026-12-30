// title: Sphere stage (a dome of LEDs in a city at night)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: a giant sphere of LEDs by the water, with a city behind it (motif from uon.visuals's pictures of a LED dome at night;
//        written from scratch). With channel0: frame it shows the clip below; without one, an eye whose iris is the chord.
//        The clip's middle square goes on the sphere, always turned to the camera.
//        A line of light climbs the sphere once a bar and leaves the picture fresh behind it; the lamps round its foot go
//        from left to right in the same time. The city answers the drums: a kick runs out through the windows in the root's
//        colour and over the water, a snare lights other windows white and throws beams up, a hat blinks on the roofs, a
//        crash is fireworks.
//          u_video      0..1: with channel0: frame, how much of the sphere shows the clip, from its foot up
//          u_bar        the song's place in bars ({bar: {steady: true}}): the line, the lamps, the camera
//          u_kick_t     seconds since the last kick
//          u_snare_t    seconds since the last snare
//          u_hat_t      seconds since the last hat
//          u_crash_t    seconds since the last crash
//          u_chord      the chord now, packed ({struck: .., part: notes}): root the clouds and the kick, third and fifth beside
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_voice      the voice's level, 0..1: the sphere shines and its picture swells
//          u_sing       the voice's height, 0..1: where the eye looks, down to up
//          u_bass       the bass's level, 0..1: the waves; the eye's pupil
//          u_play       the guitar's level, 0..1: how many windows are lit
//          u_haze       the organ's level, 0..1: the clouds
//          u_cut        bars before the camera moves elsewhere (0: it stays on its first round)
//          u_high       how far up the frame the sphere sits, in half its short side

#include "opart.glsl"
#include "fly.glsl"

uniform float u_video = 0.0;
uniform float u_bar = 0.3;
uniform float u_kick_t = 0.12;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_chord = 12848.0;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_voice = 0.6;
uniform float u_sing = 0.5;
uniform float u_bass = 0.5;
uniform float u_play = 0.5;
uniform float u_haze = 0.5;
uniform float u_cut = 4.0;
uniform float u_high = 0.0;

const int AA = 2;                          // samples a pixel, each way
const float MID = 0.50;                    // the sphere's middle over the ground; its radius is 1
const float SHORE = -1.30, SEA = -0.05;    // land beyond this z; the water's height
const float LOT = 0.56, TALL = 2.1;        // a building's lot; nothing is taller
const float ROWS = 150.0;                  // LEDs from pole to pole

vec3 cA, cB, cC, face_, side_, avg;        // the chord; the way to the camera, its right; the picture's mean colour
float kick, snare, hat, crash;

vec3 hueOf(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }
float noteOf(int k) {
    int v = int(u_chord + 0.5), s1 = (v / 128) % 32, s2 = (v / 4096) % 32;
    if (v <= 0 || (k > 0 && s1 == 0) || (k > 1 && s2 == 0)) return -1.0;
    return float(v % 128 + (k > 0 ? s1 : 0) + (k > 1 ? s2 : 0));
}
vec3 colourOf(int k) {
    float p = noteOf(k);
    if (p < 0.0) p = max(noteOf(0), u_key);
    return hueOf(u_hue + mod(7.0 * (p - floor(u_key + 0.5)), 12.0) / 12.0) * 0.94 + 0.06;
}
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(oaHash(i), oaHash(i + vec2(1, 0)), f.x), mix(oaHash(i + vec2(0, 1)), oaHash(i + 1.0), f.x), f.y);
}
float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 5; i++) { s += a * noise(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p + 7.1; a *= 0.5; } return s; }

// ------------------------------------------------------------------ the sphere

// how far up the sphere a latitude is: 0 at its foot, 1 at its top
float upTo(float lat) { float foot = asin(-MID); return (lat - foot) / (1.5708 - foot); }

// an eye that looks where the voice goes; a its angle from the front (right, up)
vec3 eye(vec2 a, float w) {
    vec2 look = vec2(0.20 * sin(u_bar * 1.5708), 0.30 + 0.34 * (u_sing - 0.5)), d = a - look;
    float r = length(d), turn = atan(d.y, d.x), pupil = 0.16 + 0.17 * u_bass, e = max(w, 0.004);
    vec3 white = vec3(0.86) - 0.5 * smoothstep(0.7, 1.7, r);
    float vein = abs(fbm(vec2(turn * 2.5, r * 1.8)) - 0.5);
    white = mix(cA * 0.8, white, smoothstep(0.0, 0.05 + e, vein + 0.10 * smoothstep(1.2, 0.6, r)));
    float in_ = (r - pupil) / (0.60 - pupil);                             // 0 at the pupil, 1 at the iris's edge
    float ray = 0.5 + 0.5 * oaWave(turn * 18.0 / OA_TAU + 0.35 * sin(in_ * 7.0 - u_bar * OA_TAU), 18.0 * w / max(r, 0.1) / OA_TAU);
    float ring = in_ + 0.13 * (ray - 0.5) + 0.05 * sin(turn * 5.0);
    vec3 iris = mix(cC, cB, smoothstep(0.30 - e * 2.0, 0.30 + e * 2.0, ring));
    iris = mix(iris, cA, smoothstep(0.64 - e * 2.0, 0.64 + e * 2.0, ring)) * (0.40 + 0.75 * ray);
    vec3 c = mix(iris, white, smoothstep(0.60 - e, 0.60 + e, r));
    c *= 1.0 - 0.85 * smoothstep(0.05 + e, 0.02, abs(r - 0.60));
    c = mix(vec3(0.0), c, smoothstep(pupil - e, pupil + e, r));
    c = mix(c, vec3(1.0), smoothstep(0.075 + e, 0.075 - e, length(d - vec2(-0.17, 0.19))));
    float shut = exp(-max(u_snare_t, 0.0) * 6.0), bow = 1.0 - 0.42 * a.x * a.x;                          // it blinks at a snare
    float up = mix(1.12 * bow, 0.12, shut) + 0.05, low = mix(-0.42 * bow, 0.02, shut) - 0.02;
    float lid = max(a.y - up, low - a.y);
    vec3 skin = mix(vec3(0.02), mix(vec3(0.92), cA, 0.35), 0.5 + 0.5 * oaWave(lid * 7.0 - u_bar, w * 7.0));
    return mix(c, skin, smoothstep(-e, e, lid)) * (1.0 - 0.5 * smoothstep(-0.16, 0.0, lid) * step(lid, 0.0));
}

// what the LEDs show; n a place on the sphere, w a pixel there
vec3 ledsAt(vec3 n, float w) {
    float lat = asin(clamp(n.y, -1.0, 1.0)), lon = atan(dot(n, side_), dot(n, face_));
    float step_ = 3.14159 / ROWS, row = floor(lat / step_), count = max(floor(2.0 * ROWS * cos((row + 0.5) * step_)), 6.0);
    float col = floor(lon / OA_TAU * count);
    vec2 in_ = vec2(fract(lon / OA_TAU * count), fract(lat / step_)) - 0.5;
    float fine = clamp(w / step_, 0.0, 4.0), seen = smoothstep(0.75, 0.30, fine);                         // are the lamps to be told apart?
    float la = mix(lat, (row + 0.5) * step_, seen), lo = mix(lon, (col + 0.5) / count * OA_TAU, seen);
    float s = upTo(la), across = lo * mix(1.0, cos(la), 0.55) + 0.10 * sin(u_bar * 0.7854);
    vec2 a = vec2(across, la);
    float grow = 1.0 - 0.10 * u_voice - 0.05 * kick;
    vec3 c = eye(vec2(across, la) * vec2(1.0, 1.0), max(w, step_ * 0.5 * seen));
    if (u_video > 0.0) {
        float short_ = min(iResolution.x, iResolution.y);
        vec2 q = vec2(a.x / 1.28, (a.y - 0.34) / 1.02) * grow;
        q = 1.0 - abs(mod(q + 1.0, 4.0) - 2.0);                          // beyond the picture its mirror image
        vec2 f = 0.5 + 0.5 * clamp(q, -0.995, 0.995) * short_ / iResolution.xy;
        vec3 clip = textureLod(iChannel0, f, log2(max(max(w, step_ * seen) * 0.42 * short_, 1.0))).rgb;
        clip = pow(clip, vec3(1.35)) * 1.12;
        c = mix(c, clip, step(s, u_video * 1.001));
        if (u_video < 0.999) c += vec3(1.0) * exp(-pow((s - u_video) * 40.0, 2.0));
    }
    s /= 0.86;                                                            // from low down the very top is out of sight
    float at = fract(u_bar + 1e-4), old = fract(at - s);                  // the line that climbs once a bar
    c *= (0.62 + 0.50 * exp(-old * 2.2)) * (0.48 + 0.88 * u_voice + 0.12 * kick);
    c += mix(vec3(1.0), cC, 0.25) * exp(-pow((s - at) * 42.0, 2.0)) * 0.95 + cA * 0.20 * exp(-abs(s - at) * 18.0) * step(s, at);
    float lamp = smoothstep(0.50, 0.26, length(in_)) * 2.3 + 0.10;
    return (c + 0.012 + 0.02 * avg) * mix(1.0, lamp, seen);
}

// ------------------------------------------------------------------ the city

float hits_(float t, float fall) { return t < 0.0 ? 0.0 : exp(-t * fall); }

bool built(vec2 id, out vec2 mid, out vec3 half_) {
    mid = (id + 0.5) * LOT;
    float h = oaHash(id + 3.7), far = length(mid);
    if (far < 1.85 || mid.y < -0.75 || h < 0.16) return false;
    float tall = 0.16 + 0.30 * oaHash(id + 11.0) + 1.45 * pow(oaHash(id + 23.0), 3.5) * smoothstep(1.9, 4.0, far + mid.y);
    half_ = vec3(LOT * mix(0.27, 0.40, h), tall * 0.5, LOT * mix(0.27, 0.40, fract(h * 7.0)));
    mid += (vec2(oaHash(id + 5.0), oaHash(id + 6.0)) - 0.5) * 0.08;
    return true;
}

// the first building along a ray, lot by lot
float cityAt(vec3 ro, vec3 rd, float far, out vec3 n, out vec2 id, out vec3 at, out vec3 half_) {
    float t = 0.0;
    if (ro.y > TALL) { if (rd.y >= 0.0) return 1e3; t = (TALL - ro.y) / rd.y; }
    vec2 d = rd.xz + vec2(equal(rd.xz, vec2(0.0))) * 1e-5, sgn = sign(d);
    vec2 p = (ro.xz + d * t) / LOT;
    id = floor(p);
    vec2 next = (id + max(sgn, 0.0) - p) * LOT / d + t, step_ = LOT / abs(d);
    for (int i = 0; i < 60; i++) {
        vec2 mid;
        float out_ = min(next.x, next.y);
        if (built(id, mid, half_)) {
            vec3 o = ro - vec3(mid.x, half_.y, mid.y), dd = vec3(d.x, abs(rd.y) < 1e-6 ? 1e-6 : rd.y, d.y), k = abs(half_ / dd);
            vec3 a = -o / dd - k, b = -o / dd + k;
            float in_ = max(max(a.x, a.y), a.z), end = min(min(b.x, b.y), b.z);
            if (in_ < end && in_ > 0.0) {
                if (in_ > far) return 1e3;
                n = -sign(dd) * step(a.yzx, a.xyz) * step(a.zxy, a.xyz);
                at = o + dd * in_;
                return in_;
            }
        }
        if (out_ > far || (rd.y > 0.0 && ro.y + rd.y * out_ > TALL)) return 1e3;
        t = out_;
        if (next.x < next.y) { id.x += sgn.x; next.x += step_.x; } else { id.y += sgn.y; next.y += step_.y; }
    }
    return 1e3;
}

// the light the sphere throws on a place
vec3 glow(vec3 p, vec3 n) {
    vec3 d = vec3(0.0, MID, 0.0) - p;
    float r2 = dot(d, d);
    return avg * max(dot(n, d / sqrt(r2)) * 0.8 + 0.2, 0.0) / (0.6 + r2) * (0.8 + 0.6 * u_voice);
}

vec3 building(vec3 p, vec3 n, vec2 id, vec3 at, vec3 half_, float w) {
    float own = oaHash(id + 31.0), dist = length(p.xz);
    vec3 col = vec3(0.045, 0.047, 0.058) * (0.35 + 0.5 * own) * (0.35 + 1.0 * cA * 0.4 * u_haze) + vec3(0.30) * glow(p, n);
    if (n.y > 0.5) {                                                     // the roof, its edge, and a lamp on the tall ones
        float edge = max(abs(at.x) - half_.x, abs(at.z) - half_.z);
        col += 0.35 * hat * step(0.45, own) * mix(cC, vec3(1.0), 0.6) * smoothstep(-0.03, -0.005, edge);
        return col;
    }
    float along = abs(n.x) > 0.5 ? at.z : at.x, wide = abs(n.x) > 0.5 ? half_.z : half_.x;
    vec2 size = vec2(0.030 + 0.016 * own, 0.036), g = vec2(along + wide, p.y) / size, c = floor(g), f = abs(fract(g) - 0.5);
    float rim = step(0.02, min(wide - abs(along), half_.y * 2.0 - p.y)) * step(0.03, p.y);
    float blur = clamp(w / size.x, 0.0, 1.0);
    vec2 soft = vec2(blur * 0.5 + 0.02);
    float pane = smoothstep(0.34 + soft.x, 0.34 - soft.x, f.x) * smoothstep(0.30 + soft.y, 0.30 - soft.y, f.y);
    pane = mix(pane, 0.40, smoothstep(0.45, 1.0, blur));
    vec2 key = c + id * 17.0 + n.xz * 5.0;
    float dice = oaHash(key), kind = oaHash(key + 9.1), many = 0.10 + 0.48 * u_play;
    vec3 home = mix(vec3(1.0, 0.78, 0.50), vec3(0.75, 0.86, 1.0), step(0.7, kind)) * (0.35 + 0.65 * kind) * smoothstep(many + 0.04, many - 0.04, dice) * 0.62;
    float wave = hits_(u_kick_t - (dist - 1.8) * 0.030, 5.5);             // the kick goes out from the sphere
    home += cA * 1.9 * wave * step(0.42, kind) * step(0.25, dice);
    home += vec3(1.0) * 1.7 * snare * step(kind, 0.42) * step(0.35, dice);
    return col + home * pane * rim + 0.5 * hat * step(0.45, own) * mix(cC, vec3(1.0), 0.6) * smoothstep(0.022, 0.0, half_.y * 2.0 - p.y);
}

// ------------------------------------------------------------------ the sky

vec3 dusk() { return vec3(0.030, 0.022, 0.050) + 0.16 * mix(cB, cA, 0.4) * (0.35 + 0.8 * u_haze); }     // at the horizon

vec3 sky(vec3 ro, vec3 rd) {
    float up = max(rd.y, 0.0);
    vec3 col = mix(dusk(), vec3(0.004, 0.005, 0.012), pow(min(up * 2.2, 1.0), 0.75));
    vec2 c = rd.xz / (up + 0.16);
    float cloud = smoothstep(0.42, 0.80, fbm(c * 0.85 + vec2(iTime * 0.015, 0.0)) + 0.10 * u_haze);
    vec3 to = normalize(vec3(0.0, 1.3, 0.0) - ro);
    float near_ = exp(-3.5 * (1.0 - dot(rd, to)) * 6.0);
    col += cloud * smoothstep(0.0, 0.12, up) * (cA * (0.05 + 0.26 * u_haze + 0.16 * kick) * (0.3 + near_) + avg * 0.20 * near_ + vec3(0.25) * snare * near_);
    vec2 st = vec2(atan(rd.x, rd.z), asin(clamp(rd.y, -1.0, 1.0))) * 90.0;
    col += vec3(0.8) * step(0.985, oaHash(floor(st))) * smoothstep(0.35, 0.0, length(fract(st) - 0.5)) * (1.0 - cloud) * smoothstep(0.1, 0.4, up) * 0.6;
    return col;
}

// what stands in the air before the city, as far as a ray gets
vec3 lights(vec3 ro, vec3 rd, float far) {
    vec3 col = vec3(0.0);
    // a snare: beams up from the sphere's foot
    if (snare > 0.02) for (int i = 0; i < 8; i++) {
        float a = (float(i) - 3.5) * 0.17;
        vec3 from = side_ * (float(i) - 3.5) * 0.30 - face_ * 0.6, way = normalize(side_ * sin(a) + vec3(0.0, cos(a), 0.0) - face_ * 0.15);
        vec3 r = ro - from;
        float b = dot(rd, way), d = dot(rd, r), e = dot(way, r), k = max(1.0 - b * b, 1e-4), s = max((e - b * d) / k, 0.0), t = (b * e - d) / k;
        if (t < 0.0 || t > far) continue;
        float off = length(ro + rd * t - from - way * s), wide = 0.018 + 0.030 * s;
        col += vec3(0.95, 0.97, 1.0) * snare * exp(-off * off / (wide * wide)) * exp(-s * 0.42) * 0.55;
    }
    // a crash: fireworks
    if (u_crash_t < 3.0) {
        for (int i = 0; i < 4; i++) {
            float t = u_crash_t - 0.16 * float(i);
            if (t < 0.0) continue;
            vec3 mid = side_ * (vec4(-0.55, 0.75, 0.10, -1.15)[i]) + vec3(0.0, vec4(2.25, 2.05, 2.75, 1.85)[i], 0.0) - face_ * 1.4;
            float deep = dot(mid - ro, -face_), z = dot(rd, -face_);
            if (z <= 0.0 || deep / z > far) continue;
            vec3 p = ro + rd * deep / z - mid;
            vec2 q = vec2(dot(p, side_), p.y);
            float big = 0.95 * (1.0 - exp(-t * 3.2)), fade = exp(-t * 1.5);
            if (length(q) > 1.7) continue;
            vec3 tint = i % 3 == 0 ? cA : (i % 3 == 1 ? cB : cC);
            float light = 0.0;
            for (int j = 0; j < 46; j++) {                                // sparks, each with its tail
                float h1 = oaHash(vec2(float(j), float(i) + 1.0)), h2 = oaHash(vec2(float(j) + 60.0, float(i)));
                float z1 = h2 * 2.0 - 1.0, an = h1 * OA_TAU, wd = sqrt(1.0 - z1 * z1);
                vec2 w2 = vec2(cos(an), sin(an)) * wd, e1 = w2 * big, e0 = w2 * 0.95 * (1.0 - exp(-max(t - 0.13, 0.0) * 3.2));
                e1.y -= 0.16 * t * t; e0.y -= 0.16 * max(t - 0.13, 0.0) * max(t - 0.13, 0.0);
                vec2 l = e1 - e0;
                float s = clamp(dot(q - e0, l) / max(dot(l, l), 1e-5), 0.0, 1.0), d = length(q - e0 - l * s);
                light += (0.25 + s) * 0.000055 / (d * d + 0.000045) * (0.7 + 0.3 * sin(h1 * 90.0 + t * 40.0));
            }
            col += mix(tint, vec3(1.0), 0.25 + 0.6 * exp(-t * 7.0)) * light * fade + tint * 0.50 * exp(-dot(q, q) * 4.0) * smoothstep(1.7, 0.8, length(q)) * exp(-t * 5.0);
        }
    }
    return col;
}

// ------------------------------------------------------------------ all of it

// what a ray meets, but for the water (hit: 0 the sky, 1 something, 2 the water)
vec3 trace(vec3 ro, vec3 rd, float w, float gone, out float t, out int hit) {
    t = 60.0; hit = 0;
    vec3 col = vec3(0.0), o = ro - vec3(0.0, MID, 0.0);
    float b = dot(o, rd), c = dot(o, o) - 1.0, q = b * b - c;
    if (q > 0.0) {
        float s = -b - sqrt(q);
        vec3 n = o + rd * s;
        if (s > 0.0 && n.y > -MID) {
            t = s; hit = 1;
            float slant = 1.0 / max(-dot(rd, n), 0.16);
            col = ledsAt(n, (s + gone) * w * mix(1.0, slant, 0.45));
            col *= 0.55 + 0.45 * smoothstep(0.0, 0.30, -dot(rd, n));      // the lamps point outwards
        }
    }
    // its foot: a low round wall with a row of lamps
    float a2 = dot(rd.xz, rd.xz), b2 = dot(ro.xz, rd.xz), c2 = dot(ro.xz, ro.xz) - 1.08 * 1.08, q2 = b2 * b2 - a2 * c2;
    if (q2 > 0.0) {
        float s = (-b2 - sqrt(q2)) / a2;
        vec3 p = ro + rd * s;
        if (s > 0.0 && s < t && p.y > 0.0 && p.y < 0.075) {
            t = s; hit = 1;
            float an = atan(dot(p, side_), dot(p, face_)) / 3.14159 + 0.5, k = floor(an * 32.0), at = fract(u_bar + 1e-4) * 32.0;       // 0 left, 1 right
            vec2 f = vec2(fract(an * 32.0) - 0.5, (p.y - 0.040) / 0.075 * 0.9);
            float lamp = smoothstep(0.46, 0.30, max(abs(f.x), abs(f.y) * 1.25)), on = an > 0.0 && an < 1.0 ? step(k, at) * exp(-(at - k) * 0.24) : 0.0;
            col = vec3(0.02) + lamp * (mix(cC, vec3(1.0), 0.35) * (0.05 + 1.5 * on) + cA * 1.8 * kick + vec3(1.5) * snare + 0.15 * hat);
        } else {                                                         // and its top
            float u = (0.075 - ro.y) / rd.y; p = ro + rd * u;
            if (rd.y < 0.0 && u > 0.0 && u < t && dot(p.xz, p.xz) < 1.08 * 1.08) { t = u; hit = 1; col = vec3(0.25) * glow(p + vec3(0.0, 0.02, 0.0), vec3(0, 1, 0)) + cA * 0.25 * kick; }
        }
    }
    vec3 n, at, half_;
    vec2 id;
    float s = cityAt(ro, rd, min(t, 17.0), n, id, at, half_);
    if (s < t) {
        t = s; hit = 1;
        vec3 p = ro + rd * s;
        col = building(p, n, id, at, half_, (s + gone) * w);
    }
    if (rd.y < 0.0) {
        float g = -ro.y / rd.y;
        vec3 p = ro + rd * g;
        float shore = SHORE - 0.22 * smoothstep(1.6, 0.6, abs(p.x));
        if (g > 0.0 && g < t && p.z > shore) {                           // streets, with cars
            t = g; hit = 1;
            vec2 lot = abs(fract(p.xz / LOT) - 0.5);
            float far = length(p.xz), soft = (g + gone) * w / LOT + 0.012;
            col = vec3(0.05, 0.05, 0.055) * (0.4 + 0.6 * noise(p.xz * 9.0)) + 0.35 * glow(p, vec3(0, 1, 0));
            if (far > 1.75) for (int k = 0; k < 2; k++) {
                float l = k == 0 ? lot.x : lot.y, go = k == 0 ? p.z : p.x, road = floor((k == 0 ? p.x : p.z) / LOT + 0.5);
                float dir = mod(road, 2.0) < 0.5 ? 1.0 : -1.0, cars = smoothstep(0.70, 0.95, noise(vec2(go * 7.0 - dir * u_bar * 5.0, road * 7.3)));
                col += (dir > 0.0 ? vec3(1.0, 0.93, 0.80) : vec3(1.0, 0.75, 0.45)) * smoothstep(0.445 - soft, 0.455 + soft, l) * (0.10 + 1.1 * cars);
            }
            col += mix(vec3(1.0, 0.85, 0.6), cC, 0.3) * 0.65 * smoothstep(0.022, 0.006, abs(p.z - shore - 0.03)) * step(0.55, fract(p.x * 9.0));       // lamps on the quay
        } else {
            g = (SEA - ro.y) / rd.y; p = ro + rd * g;
            if (g > 0.0 && g < t) { t = g; hit = p.z > shore ? 1 : 2; col = vec3(0.012); }
        }
    }
    if (hit == 0) col = sky(ro, rd);                                      // (t is 60 there)
    else if (hit == 1) col = mix(dusk(), col, exp(-max(t - 6.0, 0.0) * 0.14) * smoothstep(24.0, 14.0, t));
    if (hit != 2) col += lights(ro, rd, t);
    return col;
}

vec3 look(vec3 ro, vec3 rd, float w) {
    float t; int hit;
    vec3 col = trace(ro, rd, w, 0.0, t, hit);
    if (hit == 2) {                                                      // the water: waves, and the rings a kick sends over it
        vec3 p = ro + rd * t;
        float r = length(p.xz), high = 0.016 + 0.040 * u_bass, e = 0.02;
        vec2 u = p.xz * vec2(2.2, 7.0), go = vec2(iTime * 0.25, iTime * 0.6);
        vec2 slope = vec2(noise(u + go + vec2(e * 9.0, 0.0)) - noise(u + go), noise(u + go + vec2(0.0, e * 9.0)) - noise(u + go)) / (e * 9.0);
        slope += 0.6 * (vec2(noise(u * 2.7 - go * 1.7 + vec2(0.2, 0.0)), noise(u * 2.7 - go * 1.7 + vec2(0.0, 0.2))) - noise(u * 2.7 - go * 1.7)) / 0.2;
        float ring = r - 1.30 - 3.4 * u_kick_t, crest = exp(-ring * ring * 22.0) * exp(-u_kick_t * 1.6);
        vec3 n = normalize(vec3(-slope.x * high, 1.0, -slope.y * high) + vec3(p.x, 0.0, p.z) / r * crest * 0.20 * cos(ring * 14.0));
        vec3 m = reflect(rd, n);
        m.y = abs(m.y) + 0.002;
        float t2; int h2;
        vec3 c = trace(p + vec3(0.0, 0.003, 0.0), normalize(m), w * 6.0, t, t2, h2);
        float fre = 0.10 + 0.90 * pow(1.0 - max(-rd.y, 0.0), 4.0);
        col = c * (0.25 + 0.75 * fre) * 0.85 + vec3(0.002, 0.004, 0.008) + cA * crest * 0.20;
    }
    if (hit == 2) col += lights(ro, rd, t);
    // the air round the sphere
    vec3 c = vec3(0.0, MID, 0.0) - ro;
    float s = clamp(dot(c, rd), 0.0, t), d = max(length(rd * s - c) - 1.0, 0.0);
    col += avg * (0.10 + 0.14 * u_voice) * exp(-d * 4.2) * step(0.001, d) * smoothstep(0.0, 0.3, (ro + rd * s).y + 0.2);
    return col;
}

void camera(out vec3 ro, out vec3 to, out float lens) {
    float k = u_cut > 0.0 ? floor(u_bar / u_cut + 1e-4) : 0.0, f = u_cut > 0.0 ? fract(u_bar / u_cut + 1e-4) : 0.5 - 0.5 * cos(u_bar * 0.3);
    int shot = int(mod(k, 4.0));
    float a, far, high;
    if (shot == 0) { a = mix(-0.34, 0.02, f); far = mix(6.6, 5.4, f); high = mix(0.22, 0.34, f); to = vec3(0.0, 0.72, 0.0); lens = 3.35; }            // over the water, coming in
    else if (shot == 1) { a = mix(0.62, 0.16, f); far = 6.8; high = mix(2.9, 2.3, f); to = vec3(0.0, 0.50, 0.3); lens = 3.3; }                      // a drone
    else if (shot == 2) { a = mix(-0.30, -0.06, f); far = mix(3.6, 3.2, f); high = 0.13; to = vec3(0.0, 0.70, 0.0); lens = 2.55; }                  // near, from below
    else { a = mix(0.12, -0.42, f); far = mix(5.6, 7.6, f); high = mix(0.6, 1.6, f); to = vec3(0.0, mix(0.70, 0.85, f), 0.0); lens = 3.2; }         // going away
    ro = vec3(far * sin(a), high, -far * cos(a));
    if (flying()) { ro = flyEye(); to = flyTo(); lens = u_focal; }
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    cA = colourOf(0); cB = colourOf(1); cC = colourOf(2);
    kick = hits_(u_kick_t, 7.0); snare = hits_(u_snare_t, 6.5); hat = hits_(u_hat_t, 12.0); crash = hits_(u_crash_t, 2.0);
    vec3 ro, to;
    float lens;
    camera(ro, to, lens);
    face_ = normalize(vec3(ro.x, 0.0, ro.z)); side_ = vec3(-face_.z, 0.0, face_.x);
    avg = mix(vec3(0.42), mix(cA, cB, 0.4), 0.55) * 0.8;
    if (u_video > 0.0) {
        vec3 sum = vec3(0.0);
        for (int i = 0; i < 4; i++) sum += textureLod(iChannel0, 0.5 + 0.22 * vec2(i % 2 * 2 - 1, i / 2 * 2 - 1) * min(iResolution.x, iResolution.y) / iResolution.xy, log2(0.14 * min(iResolution.x, iResolution.y))).rgb;
        avg = mix(avg, sum * 0.25, u_video);
    }
    vec3 f = normalize(to - ro), r = normalize(cross(vec3(0.0, 1.0, 0.0), f)), up = cross(f, r);
    float half_ = 0.5 * min(iResolution.x, iResolution.y), px = 1.4 / (half_ * lens * float(AA));
    vec3 col = vec3(0.0);
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        vec2 uv = (fragCoord + o - 0.5 * iResolution.xy) / half_ - vec2(0.0, flying() ? 0.0 : u_high);
        uv = flyUv(uv, lens);
        vec3 c = look(ro, normalize(f * lens + r * uv.x + up * uv.y), px);
        col += c / (1.0 + 0.25 * max(c.r, max(c.g, c.b)));
    }
    col = col / float(AA * AA) * 1.35;
    vec2 v = fragCoord / iResolution.xy - 0.5;
    col *= 1.0 - 0.45 * dot(v, v);
    col = pow(clamp(col, 0.0, 1.0), vec3(0.80));
    fragColor = vec4(col + (oaHash(fragCoord + fract(iTime) * 61.0) - 0.5) / 255.0, 1.0);
}
