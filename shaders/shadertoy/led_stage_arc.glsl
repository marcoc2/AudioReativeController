// title: LED stage (the bar as a chase of screens)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: a club's stage at night, seen from the crowd: one drawing cut up over dozens of LED screens (booth, head wall,
//        towers, wings that come towards you, chevrons under the ceiling), mirrored left and right, with haze, lasers and a
//        crowd (motif from the stage photographs of Pai Lactobacillus's ATLANTIS; written from scratch).
//        The screens are the bar: sixteen steps that climb from the booth to the ceiling. The light goes up them in time, and a
//        screen whose step has a hit flashes: a kick in the chord's colour, a snare white, a hat round its edge.
//          u_bar        the song's place in bars ({bar: {steady: true}}): the light climbs the screens once a bar
//          u_steps      steps in the bar ({groove: .., part: steps}), 16 or 12
//          u_kicks      the bar's kicks, a bit a step ({groove: ..})
//          u_snares     its snares
//          u_hats       its hats
//          u_kicks_was  the bar before's kicks ({groove: .., ago: 1}): its last screens are still fading
//          u_snares_was its snares
//          u_hats_was   its hats
//          u_kick_t     seconds since the last kick: two fans of lasers open, the haze lights up, the crowd jumps
//          u_kick_n     kicks so far ({count: .., per: song}): which way the lasers go
//          u_snare_t    seconds since the last snare: white beams from the ceiling
//          u_hat_t      seconds since the last hat: the rows of lamps
//          u_crash_t    seconds since the last crash: jets of smoke, and every screen full on
//          u_chord      the chord now, packed ({struck: .., part: notes}): root and third are the drawing's two colours,
//                       the fifth is the haze
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_voice      0..1: the drawing's eyes open, and the head wall lights up
//          u_play       0..1: how hard the chord is played: the light of the towers and wings
//          u_bass       0..1: the rings on the booth
//          u_haze       0..1: how much light hangs in the air (the organ, say)
//          u_phrase     bars until the drawing changes
//          u_cut        bars to a camera: front, side, from below, from the back (0: always the front)
//          u_video      0..1: with channel0: frame, the clip is what the screens show
//          u_high       how far up the frame the stage sits, in half its short side
//          u_band       a band on the stage (a Blender layer between two of these): 1 what is behind it, 2 what is before it
//                       (lasers, beams, smoke, crowd) over channel0: frame; the booth is then the front of the stage. 0: no band
//          u_eye_x      with u_lens, the band's own camera ({shot: .., part: x}), in metres of its Blender scene
//          u_eye_y      its y
//          u_eye_z      its height
//          u_to_x       what it looks at ({shot: .., part: to_x})
//          u_to_y       its y
//          u_to_z       its height
//          u_lens       the lens in mm, on a picture 36 mm high (0: the stage's own cameras)

#include "opart.glsl"

uniform float u_bar = 0.4;
uniform float u_steps = 16.0;
uniform float u_kicks = 16449.0;
uniform float u_snares = 256.0;
uniform float u_hats = 4369.0;
uniform float u_kicks_was = 16449.0;
uniform float u_snares_was = 256.0;
uniform float u_hats_was = 4369.0;
uniform float u_kick_t = 0.1;
uniform float u_kick_n = 0.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_chord = 12848.0;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_voice = 0.6;
uniform float u_play = 0.6;
uniform float u_bass = 0.6;
uniform float u_haze = 0.4;
uniform float u_phrase = 4.0;
uniform float u_cut = 2.0;
uniform float u_video = 0.0;
uniform float u_high = 0.0;
uniform float u_band = 0.0;
uniform float u_eye_x = 0.65;
uniform float u_eye_y = -8.0;
uniform float u_eye_z = 1.8;
uniform float u_to_x = 0.65;
uniform float u_to_y = 0.0;
uniform float u_to_z = 1.8;
uniform float u_lens = 0.0;

const int AA = 2;             // samples a pixel, each way
const int N = 19;             // screens on one side: 16 steps, then rows of lamps
const float LED = 0.0085;     // from one lamp of a screen to the next

vec3 pc[N], pu[N], pv[N];     // each screen: its middle, half its width, half its height
vec4 pd[N];                   // its piece of the drawing: middle, half size
float on[N];                  // how much the light has just passed
vec3 kind[N];                 // a kick's, a snare's, a hat's share of it
vec3 cA, cB, cC;              // root, third, fifth
float deck, lip;              // the stage's floor, and how near its edge is
float phraseNo, kick, snare, hat, crash;

// the band's scene (metres, z up, facing -y) on the stage: a metre is BAND of the room
const float BAND = 0.48;
vec3 onStage(vec3 p) { return vec3((p.x - 0.65) * BAND, deck + p.z * BAND, p.y * BAND - 0.62); }

vec3 hueOf(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }

float noteOf(float packed_, int k) {
    int v = int(packed_ + 0.5), s1 = (v / 128) % 32, s2 = (v / 4096) % 32;
    if (v <= 0 || (k > 0 && s1 == 0) || (k > 1 && s2 == 0)) return -1.0;
    return float(v % 128 + (k > 0 ? s1 : 0) + (k > 1 ? s2 : 0));
}

vec3 colourOf(int k) {
    float p = noteOf(u_chord, k);
    if (p < 0.0) p = max(noteOf(u_chord, 0), u_key);
    return hueOf(u_hue + mod(7.0 * (p - floor(u_key + 0.5)), 12.0) / 12.0) * 0.94 + 0.06;
}

float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(oaHash(i), oaHash(i + vec2(1, 0)), f.x), mix(oaHash(i + vec2(0, 1)), oaHash(i + 1.0), f.x), f.y);
}
float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 4; i++) { s += a * noise(p); p = p * 2.03 + 7.1; a *= 0.5; } return s; }

bool bit(float mask, int k) { return (int(mask + 0.5) >> k) % 2 == 1; }

// a screen from its inner lower corner to its outer one, h up; d the drawing there, lower inner and upper outer corner
void screen(int i, vec3 a, vec3 b, vec3 h, vec2 d0, vec2 d1) {
    pc[i] = 0.5 * (a + b + h); pu[i] = 0.5 * (b - a); pv[i] = 0.5 * h;
    pd[i] = vec4(0.5 * (d0 + d1), 0.5 * (d1 - d0));
}

void build() {
    cA = colourOf(0); cB = colourOf(1); cC = colourOf(2);
    phraseNo = floor(u_bar / max(u_phrase, 1.0) + 1e-4);
    kick = exp(-max(u_kick_t, 0.0) * 6.0); snare = exp(-max(u_snare_t, 0.0) * 8.0);
    hat = exp(-max(u_hat_t, 0.0) * 14.0); crash = exp(-max(u_crash_t, 0.0) * 1.6);
    // from the booth up to the ceiling: a step each
    screen(0, vec3(0.0, 0.10, -0.42), vec3(0.50, 0.10, -0.36), vec3(0.0, 0.30, 0.0), vec2(0.0, -1.0), vec2(0.50, -0.7));
    screen(1, vec3(0.012, 0.52, 0.0), vec3(0.36, 0.52, 0.0), vec3(0.0, 0.52, 0.0), vec2(0.0, -0.58), vec2(0.36, -0.06));
    screen(2, vec3(0.40, 0.46, -0.06), vec3(0.74, 0.46, -0.10), vec3(0.0, 0.50, 0.0), vec2(0.40, -0.64), vec2(0.74, -0.14));
    screen(3, vec3(0.012, 1.08, 0.0), vec3(0.36, 1.08, 0.0), vec3(0.0, 0.52, 0.0), vec2(0.0, -0.02), vec2(0.36, 0.50));
    screen(4, vec3(0.40, 1.00, -0.06), vec3(0.74, 1.00, -0.10), vec3(0.0, 0.52, 0.0), vec2(0.40, -0.10), vec2(0.74, 0.42));
    screen(5, vec3(0.012, 1.64, 0.0), vec3(0.36, 1.64, 0.0), vec3(0.0, 0.42, 0.0), vec2(0.0, 0.54), vec2(0.36, 0.96));
    screen(6, vec3(0.40, 1.56, -0.06), vec3(0.74, 1.56, -0.10), vec3(0.0, 0.40, 0.0), vec2(0.40, 0.46), vec2(0.74, 0.86));
    screen(7, vec3(0.82, 0.20, -0.20), vec3(1.02, 0.20, -0.30), vec3(0.0, 1.80, 0.0), vec2(0.82, -0.9), vec2(1.02, 0.9));
    screen(8, vec3(1.10, 0.62, -0.34), vec3(1.40, 0.68, -0.72), vec3(0.0, 0.34, 0.0), vec2(1.10, -0.48), vec2(1.58, -0.14));
    screen(9, vec3(1.44, 0.69, -0.78), vec3(1.66, 0.76, -1.32), vec3(0.0, 0.38, 0.0), vec2(1.62, -0.46), vec2(2.20, -0.10));
    screen(10, vec3(1.10, 1.20, -0.34), vec3(1.40, 1.32, -0.72), vec3(0.06, 0.40, 0.0), vec2(1.10, 0.10), vec2(1.58, 0.50));
    screen(11, vec3(1.44, 1.34, -0.78), vec3(1.66, 1.50, -1.32), vec3(0.07, 0.46, 0.0), vec2(1.62, 0.12), vec2(2.20, 0.58));
    screen(12, vec3(0.03, 2.44, -0.35), vec3(0.42, 2.18, -0.35), vec3(0.0, 0.13, -0.05), vec2(0.0, 1.1), vec2(0.46, 1.24));
    screen(13, vec3(0.52, 2.16, -0.55), vec3(0.94, 2.40, -0.75), vec3(0.0, 0.15, -0.06), vec2(0.5, 1.1), vec2(1.0, 1.26));
    screen(14, vec3(0.03, 2.74, -0.85), vec3(0.58, 2.38, -0.85), vec3(0.0, 0.17, -0.07), vec2(0.0, 1.35), vec2(0.66, 1.53));
    screen(15, vec3(0.70, 2.42, -1.05), vec3(1.26, 2.76, -1.30), vec3(0.0, 0.20, -0.08), vec2(0.7, 1.35), vec2(1.38, 1.56));
    // rows of lamps: along the stage, along the balcony, up in the truss
    screen(16, vec3(0.52, 0.045, -0.46), vec3(1.08, 0.045, -0.40), vec3(0.0, 0.030, 0.0), vec2(0.0), vec2(14.0, 1.0));
    screen(17, vec3(1.10, 1.080, -0.34), vec3(1.68, 1.190, -1.32), vec3(0.0, 0.030, 0.0), vec2(14.0, 0.0), vec2(40.0, 1.0));
    screen(18, vec3(0.05, 2.12, -0.12), vec3(0.98, 2.12, -0.16), vec3(0.0, 0.028, 0.0), vec2(0.0), vec2(22.0, 1.0));

    deck = 0.0; lip = -0.95;
    if (u_band > 0.5) {                                                  // the band stands where the booth was: its screen fronts the stage
        deck = 0.20; lip = -1.32;
        screen(0, vec3(0.0, 0.015, lip), vec3(0.80, 0.015, lip), vec3(0.0, 0.17, 0.0), vec2(0.0, -1.0), vec2(0.80, -0.83));
        screen(16, vec3(0.84, 0.150, lip), vec3(1.40, 0.150, lip), vec3(0.0, 0.030, 0.0), vec2(0.0), vec2(14.0, 1.0));
        pc[7].y += 0.06; pv[7].y -= 0.06;
    }

    int n = int(clamp(u_steps, 1.0, 16.0) + 0.5);
    float head = fract(u_bar) * float(n);
    for (int i = 0; i < N; i++) { on[i] = 0.0; kind[i] = vec3(0.0); }
    for (int i = 0; i < 16; i++) {
        int s = i * n / 16;                                              // in 3/4 some steps have two screens
        for (int ago = 0; ago < 2; ago++) {
            float age = head - float(s) + float(ago * n);
            if (age < 0.0) continue;
            vec3 h = ago == 0 ? vec3(bit(u_kicks, s), bit(u_snares, s), bit(u_hats, s)) : vec3(bit(u_kicks_was, s), bit(u_snares_was, s), bit(u_hats_was, s));
            on[i] = max(on[i], exp(-age * 0.75));
            kind[i] = max(kind[i], h * exp(-age * vec3(0.26, 0.34, 0.42)));
        }
    }
}

// flames and scrolls, in two colours on black with a thin white line round them; q.x is already mirrored
vec3 scrolls(vec2 q, float w) {
    float go = u_bar * 0.5;
    vec2 p = q * 1.25 + vec2(0.0, 0.1);
    p += 0.30 * sin(p.yx * vec2(2.7, 2.1) + vec2(1.3 * phraseNo + 0.5, go * 1.2));
    p += 0.17 * sin(p.yx * vec2(5.3, 4.7) + vec2(go * 1.7 + phraseNo, 2.0));
    p += 0.07 * sin(p.yx * vec2(11.0, 9.0) + vec2(3.0, -go * 2.6));
    float a = sin(p.x * 6.2 - 1.9 * p.y - go * 3.1416), b = sin(p.y * 7.4 + 2.6 * p.x + 1.7);
    float one = a * 0.75 + b * 0.5 - 0.42, two = b * 0.7 - a * 0.65 - 0.45, e = w * 9.0;
    vec3 c = mix(vec3(0.0), cA, oaInk(-one, e));
    c = mix(c, cB, oaInk(-two, e));
    float line = min(abs(one + 0.10), abs(two + 0.10));
    c = mix(c, vec3(0.92), oaInk(line - 0.026, e) * 0.85);
    return c;
}

// one drawing over all the screens; q its place (x mirrored), w a pixel there
vec3 drawing(vec2 q, float w, float side) {
    int which = int(mod(phraseNo + 2.0, 3.0));
    vec3 c;
    if (which == 0) c = scrolls(q, w);
    else if (which == 1) {
        float ink = opart(5, q * 1.55 + vec2(0.5, 0.42), u_bar * 1.0, vec2(w * 1.55));                  // squares within squares, running out
        vec2 cell = floor(q * 1.55 + vec2(0.5, 0.42));
        c = mix(mod(cell.x + cell.y, 2.0) < 0.5 ? cA : cB, vec3(0.94), ink) * (0.16 + 0.84 * max(ink, step(0.5, fract(u_bar + 0.25 * cell.x))));
        c = mix(vec3(0.0), c, mix(1.0, ink, 0.7));
    } else {
        float ink = opart(3, q.yx * vec2(1.0, 2.6), u_bar * 2.0, vec2(w * 2.6));                         // chevrons, running up
        float alt = step(0.5, fract((q.x * 2.6 + abs(fract(q.y) - 0.5) * 1.6 + u_bar * 2.0) * 0.5));
        c = ink * mix(cA, cB, alt);
    }
    // the eyes: they open with the voice
    vec2 e = q - vec2(0.375, 0.27);
    float open_ = 0.10 + 0.90 * clamp(u_voice, 0.0, 1.0), lid = 0.20 * open_ * sqrt(max(1.0 - pow(abs(e.x) / 0.31, 2.0), 0.0));
    float in_ = abs(e.y - 0.22 * e.x) - lid, r = length(e - vec2(0.0, 0.0));
    vec3 eye = mix(vec3(0.95), cB, oaInk(r - 0.150, w));
    eye = mix(eye, vec3(0.0), 0.5 + 0.5 * oaWave(r * 13.0 - u_bar * 2.0, w * 13.0));
    eye = mix(eye, vec3(0.0), oaInk(r - 0.050, w));
    eye = mix(eye, vec3(1.0), oaInk(length(e - vec2(-0.02, 0.025)) - 0.016, w));
    c = mix(c, vec3(0.0), oaInk(in_ - 0.045, w));
    c = mix(c, cA, oaInk(in_ - 0.022, w));
    c = mix(c, eye, oaInk(in_, w));
    if (u_video > 0.0) {
        vec2 f = vec2(0.5 + side * q.x * 0.30, 0.46 + q.y * 0.42);
        f = 1.0 - abs(1.0 - mod(f, 2.0));
        c = mix(c, textureLod(iChannel0, f, log2(max(w * 0.42 * iResolution.y, 1.0))).rgb, u_video);
    }
    return c;
}

// a screen at its place g (-1..1 each way), c a pixel there in the room's units
vec3 show(int i, vec2 g, float side, float c) {
    vec2 half_ = vec2(length(pu[i]), length(pv[i])), at = g * half_;
    if (i >= 16) {                                                       // a row of lamps
        vec2 q = pd[i].xy + g * pd[i].zw;
        float d = length((fract(q) - 0.5) * vec2(1.0, 0.8));
        float run = 0.5 + 0.5 * cos(OA_TAU * (floor(q.x) / 4.0 - u_bar * 4.0));
        return mix(cA, vec3(1.0), 0.35 + 0.5 * hat) * (0.10 + 0.35 * run + 2.6 * hat + crash) * smoothstep(0.46, 0.20, d);
    }
    vec2 cell = floor(at / LED) + 0.5, led = at / LED - cell;
    float seen = smoothstep(0.55, 0.22, c / LED);                        // its lamps, when they are large enough to see
    vec2 q = pd[i].xy + mix(at, cell * LED, seen) / half_ * pd[i].zw;
    float w = max(c, LED * 0.8) * pd[i].z / half_.x;
    vec3 pic = drawing(q, w, side);
    if (i == 0) {                                                        // the booth: rings as wide as the bass
        float r = length(vec2(q.x, (q.y + 0.85) * 1.6));
        float ring = 0.5 + 0.5 * oaWave(r * 13.0 - u_bar * 4.0, w * 13.0);
        pic = mix(cA, cB, step(0.5, fract(r * 6.5 - u_bar * 2.0))) * ring * smoothstep(0.02, -0.02, r - 0.08 - (u_band > 0.5 ? 0.74 : 0.46) * u_bass);
    }
    float level = i == 0 ? 0.30 + 0.6 * u_bass : (i < 7 ? 0.32 + 0.50 * u_voice : 0.24 + 0.70 * u_play);
    level *= 0.75 + 0.25 * kick;
    vec3 k = kind[i];
    vec3 o = pic * (level + 0.55 * on[i] + 1.3 * k.x + 0.9 * crash);
    // the flash itself: the whole screen, then the drawing comes out of it
    float fk = smoothstep(0.62, 1.0, k.x), fs = smoothstep(0.55, 1.0, k.y);
    o = mix(o, cA * 1.55, fk * 0.85);
    o = mix(o, vec3(1.7) * (1.0 - 0.75 * dot(pic, vec3(0.333))), max(fs, 0.45 * k.y * k.y * k.y));
    vec2 edge = half_ - abs(at);
    float rim = smoothstep(0.034, 0.026, min(edge.x, edge.y));
    o = mix(o, mix(cB, vec3(1.0), 0.5) * 1.9, rim * smoothstep(0.35, 0.9, k.z));
    o = mix(o, vec3(0.9) * (on[i] * 1.2), rim * smoothstep(0.55, 0.95, on[i]) * step(k.z, 0.3));      // no hit: only the light going by
    float lamp = smoothstep(0.52, 0.24, length(led)) * 1.75;
    return o * mix(1.0, lamp, seen) * step(0.004, min(edge.x, edge.y));
}

// the colour a screen throws into the air round it
vec3 throws(int i) {
    vec3 k = kind[i];
    if (i >= 16) return mix(cA, vec3(1.0), 0.5) * (0.05 + 0.5 * hat);
    return mix(cA, cB, 0.35) * (0.10 + 0.25 * on[i] + 1.5 * k.x * k.x + 0.5 * crash) + vec3(1.2) * k.y * k.y;
}

// the nearest screen along a ray, and the light round all of them
float stage(vec3 ro, vec3 rd, out int which, out vec2 g, out float side, out vec3 halo) {
    float best = 1e3;
    which = -1;
    halo = vec3(0.0);
    for (int i = 0; i < N; i++) for (int m = 0; m < 2; m++) {
        float sgn = m == 0 ? 1.0 : -1.0;
        vec3 mir = vec3(sgn, 1.0, 1.0), c = pc[i] * mir, u = pu[i] * mir, v = pv[i];
        vec3 n = cross(u, v);
        float t = dot(c - ro, n) / dot(rd, n);
        if (t < 0.05) continue;
        vec3 p = ro + rd * t - c;
        vec2 q = vec2(dot(p, u) / dot(u, u), dot(p, v) / dot(v, v)), far = max(abs(q) - 1.0, 0.0) * vec2(length(u), length(v));
        float d = length(far);
        if (d <= 0.0) { if (t < best) { best = t; which = i; g = q; side = sgn; } }
        halo += throws(i) * (0.020 / (0.020 + d * d * 6.0) * 0.10) * exp(-d * 3.5);
    }
    return best;
}

// light along a beam from a, way w, half as wide as wide, seen by a ray that ends at end
float beam(vec3 ro, vec3 rd, float end, vec3 a, vec3 w, float wide, float spread, float reach) {
    vec3 r = ro - a;
    float near_ = 1.0;                                                   // with a band: thin and faint before the camera
    float b = dot(rd, w), d = dot(rd, r), e = dot(w, r), k = max(1.0 - b * b, 1e-4);
    float t = (b * e - d) / k, s = (e - b * d) / k;
    s = clamp(s, 0.0, reach);
    t = clamp(dot(a + w * s - ro, rd), 0.0, end);
    float off = length(ro + rd * t - a - w * s), thick = wide + spread * s;
    if (u_band > 0.5) { thick *= mix(0.4, 1.0, smoothstep(0.6, 2.6, t)); near_ = smoothstep(0.35, 2.4, t); }
    return near_ * exp(-off * off / (thick * thick)) * wide / max(thick, wide) * exp(-s * 0.35) / sqrt(k) * step(1e-3, s) * smoothstep(end + 0.05, end - 0.05, t);
}

// heads and raised arms of a row of the crowd: > 0 inside, by how much
float row(vec2 p, float seed) {
    float cell = floor(p.x / 0.15 + seed * 3.7), h = oaHash(vec2(cell, seed)), h2 = oaHash(vec2(cell + 31.0, seed));
    float jump = 0.075 * exp(-max(u_kick_t - 0.05 * h2, 0.0) * 5.0) * sin(min(max(u_kick_t - 0.05 * h2, 0.0) * 14.0, 3.1416)) * (0.4 + h);
    vec2 q = vec2((fract(p.x / 0.15 + seed * 3.7) - 0.5) * 0.15 - 0.02 * (h - 0.5), p.y - 0.07 * h - jump);
    float head = 0.034 - length(q * vec2(1.0, 0.80)), body = 0.060 - length(max(abs(q - vec2(0.0, -0.165)) - vec2(0.022 + 0.012 * h2, 0.085), 0.0));
    float neck = 0.016 - length(max(abs(q - vec2(0.0, -0.06)) - vec2(0.003, 0.05), 0.0));
    float d = max(max(head, body), neck);
    if (h2 > 0.62) {                                                     // an arm up, waving with the beat
        float s = h > 0.5 ? 1.0 : -1.0, wave = 0.030 * sin(OA_TAU * (u_bar * 2.0 + h));
        vec2 elbow = vec2((0.052 + 0.006 * h) * s, 0.000 + 0.03 * h), hand = elbow + vec2(-0.012 * s + wave * 0.6, 0.085 + 0.03 * h);
        d = max(d, max(0.0135 - oaSeg(q, vec2(0.044 * s, -0.115), elbow), 0.0105 - oaSeg(q, elbow, hand)));
        d = max(d, 0.0155 - length((q - hand - vec2(0.0, 0.008)) * vec2(1.0, 0.8)));
    }
    return d;
}

// what is before the band: added to the picture (light) or over it (smoke, the crowd)
vec4 inFront(vec3 ro, vec3 rd, float px, float end, vec4 col, float smoke) {
    // a kick: two fans of lasers from the booth, opening
    if (kick > 0.03) {
        float open_ = 1.0 - exp(-max(u_kick_t, 0.0) * 9.0), way = mod(floor(u_kick_n + 0.5), 3.0);
        vec3 light = vec3(0.0);
        for (int m = 0; m < 2; m++) for (int i = 0; i < 9; i++) {
            float s = m == 0 ? 1.0 : -1.0, f = (float(i) - 4.0) / 4.0 * open_;
            vec3 a = u_band > 0.5 ? vec3(1.12 * s, 0.24, lip + 0.04) : vec3(0.62 * s, 0.16, -0.40);
            float az = way < 0.5 ? f * 1.15 : (way < 1.5 ? s * (0.45 + 0.75 * open_ * float(i) / 8.0) : f * 0.55 - s * 0.35);
            float up = way < 0.5 ? 0.62 : (way < 1.5 ? 0.35 + 0.35 * float(i) / 8.0 : 0.85 - 0.3 * abs(f));
            vec3 w = normalize(vec3(sin(az), up, -cos(az) * 0.55));
            light += mix(i % 2 == 0 ? cA : cB, vec3(1.0), 0.12) * beam(ro, rd, end, a, w, 0.0055, 0.0008, 5.0);
        }
        col.rgb += light * kick * (0.75 + 0.7 * smoke) * 1.5;
    }
    // a snare: white beams down from the truss
    if (snare > 0.03) {
        float light = 0.0;
        for (int i = 0; i < 6; i++) {
            float x = (float(i) - 2.5) / 2.5;
            light += beam(ro, rd, end, vec3(x * 0.95, 2.14, -0.16), normalize(vec3(x * 0.75, -0.62, -0.75)), 0.022, 0.050, 4.0);
        }
        col.rgb += vec3(1.0, 0.98, 0.95) * light * snare * (0.7 + 0.9 * smoke) * 1.5;
        for (int i = 0; i < 6; i++) {                                    // and their lamps
            vec3 to = vec3((float(i) - 2.5) / 2.5 * 0.95, 2.14, -0.16) - ro;
            float d = length(cross(rd, to)) / length(to);
            col.rgb += vec3(1.0) * snare * (0.00012 / (d * d + 0.00008)) * step(0.0, dot(to, rd));
        }
    }
    // a crash: jets of smoke from the edge of the stage
    if (u_crash_t < 2.2) {
        float rise = 1.9 * (1.0 - exp(-u_crash_t * 5.0)), fade = exp(-u_crash_t * 1.7);
        for (int i = 0; i < 4; i++) {
            float x = (float(i) - 1.5) * 0.62, tz = ((u_band > 0.5 ? lip + 0.03 : -0.55) - ro.z) / rd.z;
            float thin = 1.0;
            if (u_band > 0.5) {                                          // clear of the band, and thin before a close camera
                x = sign(x) * (abs(x) < 0.5 ? 0.92 : 1.30);
                thin = smoothstep(0.6, 2.6, tz);
            }
            if (tz < 0.0) continue;
            vec3 p = ro + rd * tz;
            float y = p.y - deck, wide = 0.045 + 0.20 * y + 0.12 * u_crash_t;
            float n = fbm(vec2((p.x - x) / (wide + 0.05) * 1.1 + float(i) * 9.0, y * 3.2 - u_crash_t * 6.0));
            float body = exp(-pow((p.x - x) / wide, 2.0) * 1.6) * smoothstep(rise, rise * 0.55, y) * step(0.0, y);
            col = mix(col, vec4(mix(vec3(0.9), cA, 0.25) * (0.55 + 1.1 * n) * (0.5 + 0.5 * exp(-u_crash_t * 2.0)), 0.0), clamp(body * (0.5 + 2.6 * n) * fade, 0.0, 0.97) * thin);
        }
    }
    // the crowd
    vec3 rim = mix(cA, cB, 0.3) * (0.16 + 0.8 * kick) + vec3(0.9) * snare + 0.4 * crash * cA;
    for (int j = 0; j < 6; j++) {
        float z = lip - 0.20 - 0.42 * float(j), tz = (z - ro.z) / rd.z;
        if (tz < 0.42) continue;
        vec3 p = ro + rd * tz;
        float d = row(vec2(p.x, p.y + 0.10 + 0.03 * float(j)), float(j) + 1.0), e = tz * px;
        float in_ = clamp(d / e + 0.5, 0.0, 1.0);
        if (in_ <= 0.0) continue;
        float lit = d - row(vec2(p.x, p.y + 0.114 + 0.03 * float(j)), float(j) + 1.0);          // light only from above
        col = mix(col, vec4(vec3(0.004) + rim * 0.55 * smoothstep(0.002, 0.014, lit) * smoothstep(0.022, 0.0, d) + cC * 0.012 * u_haze, 0.0), in_);
    }
    return col;
}

vec3 look(vec3 ro, vec3 rd, float px) {
    float smoke = fbm(rd.xy / max(rd.z, 0.2) * 2.2 + vec2(iTime * 0.05, -iTime * 0.03));
    int which;
    vec2 g;
    float side;
    vec3 halo, col = vec3(0.0);
    float t = stage(ro, rd, which, g, side, halo);
    float floor_ = rd.y < 0.0 ? (deck - ro.y) / rd.y : 1e3;
    vec3 fp = ro + rd * floor_;
    bool ground = floor_ < t && fp.z > lip && fp.z < 0.6;
    float end = min(t, 9.0);
    if (which >= 0 && !ground) {
        vec3 n = normalize(cross(pu[which], pv[which]));
        col = show(which, g, side, t * px);
    } else if (ground) {                                                 // the stage's floor mirrors the screens
        end = floor_;
        vec3 r = vec3(rd.x, -rd.y, rd.z), h2;
        float rough = (noise(fp.xz * vec2(60.0, 14.0)) - 0.5) * 0.05;
        r = normalize(r + vec3(rough, rough * 0.6, 0.0));
        int w2; vec2 g2; float s2;
        float t2 = stage(fp + vec3(0.0, 0.002, 0.0), r, w2, g2, s2, h2);
        vec3 m = w2 >= 0 ? show(w2, g2, s2, (floor_ + t2) * px * 5.0) : vec3(0.0);
        col = (m * 0.30 + h2 * 0.5) * (0.35 + 0.65 * pow(1.0 - abs(rd.y), 3.0)) + 0.004;
        if (u_band > 0.5) {                                              // the drummer's and the guitarist's shadows
            vec2 a = (fp.xz - onStage(vec3(0.15, 0.05, 0.0)).xz) / vec2(0.62, 0.50), b = (fp.xz - onStage(vec3(1.50, -0.55, 0.0)).xz) / vec2(0.26, 0.24);
            col *= 1.0 - 0.85 * exp(-1.5 * dot(a, a) * dot(a, a));
            col *= 1.0 - 0.85 * exp(-1.5 * dot(b, b) * dot(b, b));
        }
    } else {                                                             // the dark hall: beams of the roof, just seen
        float tr = (2.95 - ro.y) / max(rd.y, 1e-3);
        if (rd.y > 0.0 && tr < 9.0) {
            vec2 r = (ro + rd * tr).xz;
            float bars = max(smoothstep(0.06, 0.03, abs(fract(r.x * 0.8 + 0.5) - 0.5)), smoothstep(0.06, 0.03, abs(fract(r.y * 0.8) - 0.5)));
            col = mix(cC, vec3(1.0), 0.3) * bars * (0.012 + 0.10 * snare + 0.05 * kick) * exp(-tr * 0.25);
        }
    }
    // haze: a cloud of the fifth's colour, lit by whatever is lit
    col += halo * (0.45 + 1.9 * smoke) * (0.55 + 1.3 * u_haze);
    col += cC * smoke * smoke * (0.03 + 0.42 * u_haze + 0.20 * kick * (0.3 + u_haze)) * smoothstep(-0.35, 0.45, rd.y + 0.15);
    if (u_band < 0.5) col = inFront(ro, rd, px, end, vec4(col, 1.0), smoke).rgb;
    return col;
}

void camera(out vec3 ro, out vec3 to, out float lens) {
    if (u_lens > 0.0) {                                                  // the band's
        ro = onStage(vec3(u_eye_x, u_eye_y, u_eye_z)); to = onStage(vec3(u_to_x, u_to_y, u_to_z));
        lens = u_lens / 18.0 * iResolution.y / min(iResolution.x, iResolution.y);
        return;
    }
    float shot = u_cut > 0.0 ? floor(u_bar / u_cut + 1e-4) : 0.0, in_ = u_cut > 0.0 ? fract(u_bar / u_cut + 1e-4) : 0.5 + 0.5 * sin(u_bar * 0.4);
    int k = int(mod(shot, 5.0));
    if (k == 0) { ro = vec3(0.10 - 0.20 * in_, 0.62, -4.3 + 0.45 * in_); to = vec3(0.0, 1.18, 0.0); lens = 2.05; }
    else if (k == 1) { ro = vec3(1.25 - 0.25 * in_, 0.42, -2.9); to = vec3(-0.12, 1.20, 0.0); lens = 1.45; }
    else if (k == 2) { ro = vec3(-0.30 + 0.35 * in_, 0.22, -2.1 + 0.12 * in_); to = vec3(0.0, 1.45, -0.2); lens = 1.10; }
    else if (k == 3) { ro = vec3(-1.05 + 0.2 * in_, 1.55, -3.9); to = vec3(0.10, 1.15, 0.0); lens = 1.95; }
    else { ro = vec3(-1.15 + 0.25 * in_, 0.30, -2.2); to = vec3(0.35, 1.30, -0.1); lens = 1.15; }
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    build();
    vec3 ro, to;
    float lens;
    camera(ro, to, lens);
    if (u_lens <= 0.0) ro.y += 0.012 * kick;                                                // the floor shakes
    vec3 f = normalize(to - ro), r = normalize(cross(vec3(0.0, 1.0, 0.0), f)), up = cross(f, r);
    float half_ = 0.5 * min(iResolution.x, iResolution.y), px = 1.0 / (half_ * lens * float(AA)) * 1.4;
    vec3 col = vec3(0.0);
    float through = 0.0;                                                 // before the band: how much of it shows
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        vec2 uv = (fragCoord + o - 0.5 * iResolution.xy) / half_ - vec2(0.0, u_high);
        vec3 rd = normalize(f * lens + r * uv.x + up * uv.y), c;
        if (u_band > 1.5) {
            vec4 v = inFront(ro, rd, px, 9.0, vec4(0.0, 0.0, 0.0, 1.0), fbm(rd.xy / max(rd.z, 0.2) * 2.2 + vec2(iTime * 0.05, -iTime * 0.03)));
            c = v.rgb; through += v.a;
        } else c = look(ro, rd, px);
        col += c / (1.0 + 0.28 * max(c.r, max(c.g, c.b)));                // a camera's highlights
    }
    col = col / float(AA * AA) * 1.50;
    vec2 v = (fragCoord / iResolution.xy - 0.5);
    col *= 1.0 - 0.5 * dot(v, v);
    col = pow(clamp(col, 0.0, 1.0), vec3(0.80));
    if (u_band > 1.5) {                                                  // light adds up, smoke and crowd cover
        vec3 below = texture(iChannel0, fragCoord / iResolution.xy).rgb * through / float(AA * AA);
        col = 1.0 - (1.0 - below) * (1.0 - col);
    }
    fragColor = vec4(col, 1.0);
}
