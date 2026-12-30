// title: The cathedral of the voice
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_a
// iChannel1: none
// notes: a gothic nave whose shape is the singing mouth. The doorway in front is the mouth now: an open
//        "a" raises it tall and wide, an "i" spreads it low and round, an "u" draws it to a narrow
//        pointed arch. Each half beat it sets in stone and moves off, so that the nave behind
//        the door is the phrase just sung, the newest nearest. Where nobody sang no wall was built: bare ribs
//        and a walk of water under the stars. The windows are the chord that sounded then, a lancet for each
//        note, coloured by its place on the circle of fifths (as in stained_glass_arc). The drums are built
//        in too: a kick leaves a bar of light across the floor, a snare a white rib, a hat two candles.
//          u_open       0..1: how open the mouth is ({mouth: voice.mp3, part: open})
//          u_wide       -1 round lips .. 1 spread ({mouth: .., part: wide})
//          u_level      0..1: how loud the voice is ({mouth: .., part: level}): walls or none
//          u_chord      the chord now, packed ({struck: .., part: notes})
//          u_play       0..1: how hard the chord is played: how bright its windows are
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_kick_t     seconds since the last kick: also a wave of light running down the nave
//          u_snare_t    seconds since the last snare
//          u_hat_t      seconds since the last hat
//          u_crash      pulse 1 -> 0: the sun in every window, light pouring out of the door
//          u_bass       0..1: waves on the floor's water
//          u_bar        the song's place in bars ({bar: {steady: true}}): the nave moves off an arch a half beat
//          u_beats      beats in a bar
//          u_ink0, u_ink1, u_ink2   three colours (0xRRGGBB) in place of the wheel: one to each note of the chord,
//                       changing places with its root (-1: the wheel)
//          u_stone      the colour of the stone and the haze (0xRRGGBB; -1: grey)
//          u_high       how far up the frame the door sits, in half its short side

uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_crash = 0.0;
uniform float u_bass = 0.4;
uniform float u_high = 0.0;
uniform float u_ink0 = -1.0;
uniform float u_ink1 = -1.0;
uniform float u_ink2 = -1.0;
uniform float u_stone = -1.0;
#include "fly.glsl"

const int AA = 2;             // samples a pixel, each way
const float BAY = 1.25;       // from an arch to the next
const float DOOR = 2.35;      // the door, from the eye
const float GROUND = -1.0;
const float LENS = 1.62;
const int SEEN = 26;          // arches one can see down the nave

float now;

vec3 hueOf(float h) {
    vec3 c = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return 0.02 + 0.98 * pow(c, vec3(1.4));
}
vec3 rgbOf(float c) { return pow(vec3(floor(c / 65536.0), mod(floor(c / 256.0), 256.0), mod(c, 256.0)) / 255.0, vec3(1.4)); }
vec3 rock() { return u_stone < 0.0 ? vec3(0.46, 0.43, 0.41) : rgbOf(u_stone); }
vec3 haze() { return u_stone < 0.0 ? vec3(0.012, 0.014, 0.030) : 0.012 + 0.07 * rgbOf(u_stone); }
float hash1(float n) { return fract(sin(n * 12.9898) * 43758.5453); }
float hash2(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2(1, 0)), f.x), mix(hash2(i + vec2(0, 1)), hash2(i + vec2(1, 1)), f.x), f.y);
}

// the colour of note k of a packed chord (each step is from the note below); a chord of two or one repeats
vec3 noteHue(float packed_, int k) {
    int v = int(packed_ + 0.5), s1 = (v / 128) % 32, s2 = (v / 4096) % 32;
    if (v <= 0) return vec3(0.10, 0.12, 0.2);
    float n = float(v % 128 + (k > 0 ? s1 : 0) + (k > 1 ? s2 : 0));
    if (u_ink0 >= 0.0) {
        int i = (v % 128 + k) % 3;
        return 0.02 + 0.98 * rgbOf(i == 0 ? u_ink0 : i == 1 ? max(u_ink1, 0.0) : max(u_ink2, 0.0));
    }
    return hueOf(u_hue + mod(7.0 * (n - floor(u_key + 0.5)) + 1200.0, 12.0) / 12.0);
}

float when(float z) { return now - (z - DOOR) / BAY; }                   // the half beat that stands at depth z
float depthOf(float k) { return DOOR + (now - k) * BAY; }

// the mouth at arch k: open, wide, loud. The arch at the door is still being sung
vec3 mouthAt(float k) {
    if (k >= floor(now)) return vec3(u_open, u_wide, u_level);
    vec4 m = texelFetch(iChannel0, ivec2(column(k), 0), 0);
    return m.w == k ? m.xyz : vec3(0.0);
}

// the arch there: half its width, where it springs from, the radius of its two arcs
vec3 archOf(vec3 m) {
    float sung = smoothstep(0.03, 0.15, m.z), open = mix(0.42, m.x, sung), wide = m.y * sung;
    float w = clamp(0.44 + 0.46 * open + 0.27 * wide, 0.30, 1.15), top = 0.12 + 1.75 * open;
    float r = w * (1.0 + 1.7 * clamp(0.45 - 0.55 * wide, 0.0, 1.0));
    return vec3(w, max(top - sqrt(max(2.0 * r * w - w * w, 0.0)), -0.75), r);
}

vec3 archAt(float s) {
    float k = floor(s), f = s - k;
    return mix(archOf(mouthAt(k)), archOf(mouthAt(k + 1.0)), f * f * (3.0 - 2.0 * f));
}

float inside(vec2 p, vec3 a) {                                          // how far in from the wall; negative in the stone
    p.x = abs(p.x);
    return p.y < a.y ? a.x - p.x : a.z - length(vec2(p.x + a.z - a.x, p.y - a.y));
}

float map(vec3 p) {
    float s = when(p.z), d = p.y - GROUND, in_ = inside(p.xy, archAt(s)), front = DOOR - p.z;
    float wall = max(in_, front);
    float k = floor(s + 0.5), dz = abs(s - k) * BAY, big = mod(k, 2.0) < 0.5 ? 1.0 : 0.0;
    vec2 b = vec2(in_, dz) - mix(vec2(0.045, 0.045), vec2(0.095, 0.085), big);
    float rib = k > now ? 9.0 : max(min(max(b.x, b.y), 0.0) + length(max(b, 0.0)) - 0.012, front - 0.10);
    return min(d, min(wall, rib));
}

vec3 normalAt(vec3 p) {
    vec2 e = vec2(0.0015, -0.0015);
    return normalize(e.xyy * map(p + e.xyy) + e.yyx * map(p + e.yyx) + e.yxy * map(p + e.yxy) + e.xxx * map(p + e.xxx));
}

// the windows of the bay at s, at height y: the light they let in (soft: how blurred)
vec3 windows(float s, float y, float soft) {
    float k = floor(s);
    vec3 m = mouthAt(k), a = archOf(m);
    vec4 c = texelFetch(iChannel0, ivec2(column(k), 1), 0);
    if (s > now || k < now - 40.0 || c.x < 0.5) return vec3(0.0);
    float u = (s - k - 0.5) * BAY, i = clamp(floor(u / 0.30 + 0.5), -1.0, 1.0);
    vec2 q = vec2(abs(u - i * 0.30), y);
    float top = mix(GROUND + 0.75, a.y + 0.55 * sqrt(max(2.0 * a.z * a.x - a.x * a.x, 0.0)), 0.80) + (i == 0.0 ? 0.13 : 0.0);
    float d = q.y < top ? q.x - 0.105 : length(vec2(q.x + 0.105, q.y - top)) - 0.21;
    d = max(d, GROUND + 0.42 - q.y);
    float in_ = smoothstep(soft, -soft, d + 0.3 * soft), built = smoothstep(0.05, 0.16, m.z);
    return noteHue(c.x, int(i) + 1) * in_ * built * (0.30 + 1.15 * max(c.y, 0.0) + 1.2 * u_crash);
}

const vec3 SUN = vec3(-1.0, 0.72, 0.22);                                 // towards it: it comes in on the left

vec3 sunAt(vec3 p, float soft) {                                          // what of it gets to a point of the nave
    float s = when(p.z), w = archAt(s).x, t = p.x + w;
    if (t < 0.0 || p.z < DOOR) return vec3(0.0);
    return windows(when(p.z + SUN.z * t), p.y + SUN.y * t, soft + 0.02 * t);
}

vec3 sky(vec3 rd) {
    vec2 g = rd.xy / max(rd.z, 0.15) * 26.0, c = floor(g);
    float h = hash2(c), star = smoothstep(0.10, 0.0, length(fract(g) - 0.3 - 0.4 * vec2(hash1(h * 91.0), hash1(h * 57.0)))) * step(0.80, h);
    return vec3(0.010, 0.014, 0.034) + 0.045 * vec3(0.3, 0.45, 1.0) * noise(rd.xy * 3.0) + star * (0.35 + 0.65 * sin(iTime * 2.0 + h * 90.0) * sin(iTime * 1.3 + h * 50.0));
}

float fresh(float id, float k) { return id == k ? now - k : -1.0; }       // half beats since the drum built arch k in, or -1

float wave(float z) {                                                     // the kick's light, running down the nave
    float t = max(u_kick_t, 0.0), x = (z - DOOR - t * 17.0) / 1.5;
    return exp(-x * x) * exp(-1.6 * t);
}

vec3 paint(vec3 p, vec3 rd, vec3 n) {
    float s = when(p.z), k = floor(s), near = floor(s + 0.5), dz = abs(s - near) * BAY;
    vec3 a = archAt(s);
    vec4 kept = texelFetch(iChannel0, ivec2(column(max(min(k, floor(now)), 0.0)), 1), 0), at = texelFetch(iChannel0, ivec2(column(near), 1), 0);
    vec3 h0 = noteHue(kept.x, 0), h1 = noteHue(kept.x, 1), h2 = noteHue(kept.x, 2), tone = (h0 + h1 + h2) / 3.0;
    float rough = noise(p.zy * vec2(9.0, 9.0) + near * 3.0) * 0.5 + noise(p.xy * 21.0) * 0.5, in_ = inside(p.xy, a);
    vec3 stone = rock() * (0.65 + 0.55 * rough);
    if (p.z < DOOR + 0.02 && n.z < -0.5) {
        // the front: the door's mouldings, and dark stone away from it
        float o = -in_, ring = o < 0.42 ? cos(o / 0.42 * TAU * 3.0) : 0.0, lit = exp(-3.2 * o);
        vec2 g = vec2(p.x * 1.6 + 0.5 * mod(floor(p.y * 3.4), 2.0), p.y * 3.4), m = min(fract(g), 1.0 - fract(g));
        stone *= o > 0.42 ? 0.45 + 0.55 * smoothstep(0.0, 0.06, min(m.x * 1.3, m.y)) : 1.0;
        float turn = atan(p.x, p.y - a.y) / TAU * 3.0;
        vec3 c = mix(h0, mix(h1, h2, step(0.45, fract(o / 0.14))), step(0.14, o));
        return stone * (0.045 + 0.10 * (h0 + h1) * exp(-1.1 * o) + lit * (0.35 + 0.45 * ring) * c * (0.40 + 0.45 * u_play + 0.8 * u_level + 2.0 * u_crash + 1.4 * exp(-6.0 * u_kick_t)));
    }
    float built = smoothstep(0.05, 0.16, mouthAt(min(k, floor(now))).z);
    bool rib = in_ > 0.018 && near <= now;
    // light: the sun through the windows, what the lit walls give back, the kick's wave
    vec3 l = normalize(SUN), sun = sunAt(p + n * 0.02, 0.03) * max(dot(n, l), 0.0) * 2.6;
    float up = clamp((p.y - GROUND) / 2.6, 0.0, 1.0);
    vec3 fill = tone * (0.20 + 0.42 * max(kept.y, 0.0)) * (0.6 + 0.4 * n.y) * built + vec3(0.012, 0.015, 0.028);
    fill += (0.55 * u_crash + 1.5 * wave(p.z)) * mix(h0, vec3(1.0), 0.15) * (1.0 - 0.65 * up);
    fill *= 0.55 + 0.45 * smoothstep(0.0, 0.25, dz);
    if (rib) {
        float age = fresh(at.w, near), hot = age < 0.0 ? 0.0 : 0.16 + 1.5 * exp(-0.55 * age);
        // with no walls the ribs carry the chord themselves, a note each
        vec3 bare = noteHue(at.x, int(mod(near, 3.0))) * (1.0 - built) * (0.16 + 0.75 * max(at.y, 0.0)) * (0.6 + 0.4 * up);
        return bare + stone * (sun + fill * 1.7 + 0.035) + vec3(1.0, 0.95, 0.88) * hot * (0.55 + 0.45 * up);
    }
    // the wall: windows, and the vault's crossing ribs over them; or nothing at all
    vec3 col = stone * (sun + fill);
    if (p.y > a.y) {
        float rise = clamp(atan(p.y - a.y, abs(p.x) + a.z - a.x) / max(acos(clamp((a.z - a.x) / a.z, -1.0, 1.0)), 0.1), 0.0, 1.0);
        float cross_ = abs(abs(fract(s) - 0.5) * 2.0 - (1.0 - rise));
        col *= 0.75 + 0.9 * smoothstep(0.07, 0.03, cross_) - 0.5 * smoothstep(0.03, 0.0, abs(cross_ - 0.085));
    }
    vec3 glass = windows(s, p.y, 0.008);
    if (dot(glass, vec3(1.0)) > 0.01) {
        vec2 g = vec2(s * BAY * 7.0 + p.y * 7.0, s * BAY * 7.0 - p.y * 7.0), m = min(fract(g), 1.0 - fract(g));
        float pane = hash2(floor(g) + k * 7.0);
        glass *= (0.55 + 0.9 * pane) * smoothstep(0.03, 0.09, min(m.x, m.y));
        col = glass * 1.35;
    }
    return mix(sky(rd), col, built);
}

// candles and the floor's bars of light, as glows a ray passes by (mirror: seen in the water)
vec3 lamps(vec3 ro, vec3 rd, float reach) {
    vec3 c = vec3(0.0);
    float first = floor(now);
    for (int i = 0; i < SEEN; i++) {
        float k = first - float(i), z = depthOf(k);
        if (texelFetch(iChannel0, ivec2(column(k), 2), 0).x != k) continue;
        float w = archOf(mouthAt(k)).x - 0.15, age = now - k, t = (z - ro.z) / rd.z;
        if (t < 0.0 || t > reach + 0.15) continue;
        vec2 o = ro.xy + rd.xy * t;
        for (int e = 0; e < 2; e++) {
            vec2 d = o - vec2(e == 0 ? -w : w, GROUND + 0.20 + 0.012 * sin(iTime * 9.0 + k * 3.0));
            d.y *= d.y > 0.0 ? 0.55 : 1.0;
            float r = dot(d, d);
            c += vec3(1.0, 0.66, 0.30) * (0.45 + 2.2 * exp(-1.1 * age)) * (0.00055 / (r + 0.00035)) * smoothstep(0.35, 0.0, r) * exp(-0.05 * z);
        }
    }
    return c;
}

vec3 march(vec3 ro, vec3 rd, int steps, float jitter, bool air, out vec3 p, out vec3 n, out bool water) {
    float t = 0.02, d = 0.0, far = depthOf(floor(now) - float(SEEN));
    bool hit = false;
    for (int i = 0; i < steps; i++) {
        p = ro + rd * t;
        d = map(p);
        if (d < 0.0012 * (1.0 + t)) { hit = true; break; }
        t += d * 0.62;
        if (p.z > far) break;
    }
    water = false;
    n = vec3(0.0, 0.0, -1.0);
    vec3 col = sky(rd);
    if (p.z <= far) {
        n = normalAt(p);
        water = p.y < GROUND + 0.012;
        col = water ? vec3(0.0) : paint(p, rd, n);
    }
    float fog = exp(-0.045 * max(p.z - DOOR, 0.0));
    col = mix(haze(), col, fog);
    col += lamps(ro, rd, t);
    if (air) {
        // the sun in the dust
        vec3 beam = vec3(0.0);
        float from = max((DOOR - ro.z) / max(rd.z, 0.05), 0.0), len = min(t, from + 11.0) - from;
        for (int i = 0; i < 16; i++) {
            if (len <= 0.0) break;
            vec3 q = ro + rd * (from + len * (float(i) + jitter) / 16.0);
            beam += sunAt(q, 0.05) * (0.5 + noise(q.zy * 2.6 + iTime * vec2(0.1, 0.05)));
        }
        col += beam * max(len, 0.0) / 16.0 * (0.24 + 0.16 * u_crash);
    }
    return col;
}

vec3 look(vec3 ro, vec3 rd, float jitter) {
    vec3 p, n, q, m;
    bool water, w2;
    vec3 col = march(ro, rd, 84, jitter, true, p, n, water);
    if (water) {
        float s = when(p.z), near = floor(s + 0.5), rough = 0.012 + 0.075 * u_bass;
        vec2 g = p.xz * vec2(3.2, 1.9) + vec2(0.0, -when(0.0) * BAY * 1.9);
        vec2 slope = vec2(noise(g + iTime * 0.7) - noise(g + vec2(0.35, 0.0) + iTime * 0.7), noise(g * 1.7 - iTime * 0.9) - noise(g * 1.7 + vec2(0.0, 0.35) - iTime * 0.9)) * rough * 3.0;
        vec3 up = normalize(vec3(slope.x, 1.0, slope.y)), rr = reflect(rd, up);
        rr.y = max(rr.y, 0.01);
        float fres = 0.22 + 0.70 * pow(1.0 - max(-rd.y, 0.0), 4.0), fog = exp(-0.045 * max(p.z - DOOR, 0.0));
        vec3 back = march(p + vec3(0.0, 0.02, 0.0), normalize(rr), 46, jitter, false, q, m, w2);
        vec3 bed = vec3(0.030, 0.034, 0.045) + sunAt(p, 0.05) * 0.95;
        // a kick laid a bar of light here
        vec4 at = texelFetch(iChannel0, ivec2(column(near), 1), 0);
        float age = fresh(at.z, near), dz = abs(s - near) * BAY, in_ = p.z > DOOR - 0.12 ? 1.0 : 0.0;
        if (age >= 0.0 && near <= now) bed += in_ * mix(noteHue(at.x, 0), vec3(1.0), 0.25) * (0.30 + 2.6 * exp(-0.6 * age)) * (smoothstep(0.075, 0.055, dz) + 0.30 * exp(-9.0 * dz));
        bed += wave(p.z) * noteHue(u_chord, 0) * (p.z > DOOR ? 0.6 : 0.6 * exp(-2.5 * max(-inside(vec2(p.x, GROUND + 0.1), archAt(now)), 0.0)) * smoothstep(-1.4, 0.0, p.z - DOOR));
        col += (bed + back * fres) * fog;
    }
    return col;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    now = nowAt();
    float a = u_bar * TAU / 8.0, half_ = 0.5 * min(iResolution.x, iResolution.y);
    vec3 ro = vec3(0.24 * sin(a), -0.12 + 0.10 * sin(a * 0.5), 0.0), f = normalize(vec3(-0.35 * ro.x, 0.05, 6.0) - vec3(0.35 * ro.x, ro.y, 0.0));
    float lens = LENS, high = u_high;
    if (flying()) { ro = vec3(u_eye_x, u_eye_y, u_eye_z); f = normalize(vec3(u_to_x, u_to_y, u_to_z) - ro); lens = u_focal; high = 0.0; }
    vec3 r = normalize(cross(vec3(0.0, 1.0, 0.0), f)), up = cross(f, r);
    if (flying()) { vec3 r_ = r; r = cos(u_roll) * r - sin(u_roll) * up; up = sin(u_roll) * r_ + cos(u_roll) * up; }
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    vec3 col = vec3(0.0);
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        vec2 uv = (fragCoord + o - 0.5 * iResolution.xy) / half_ - vec2(0.0, high);
        vec3 c = look(ro, normalize(f * lens + r * uv.x + up * uv.y), fract(grain + 0.25 * float(i)));
        float top = max(c.r, max(c.g, c.b));
        col += c * (1.0 - exp(-1.7 * top)) / max(top, 1e-4);
    }
    col /= float(AA * AA);
    fragColor = vec4(pow(max(col, 0.0), vec3(0.80)) + (grain - 0.5) / 255.0, 1.0);
}
