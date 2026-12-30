// title: Stained glass (a rose window of twelve notes)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: inside a dark church, before a gothic rose window with the sun behind it. The rose has
//        twelve petals, and they are the twelve notes, round the circle of fifths with the key's
//        tonic at the top, each in its colour (as in iris_reactor_arc and opart_room_arc). The notes of the
//        chord let the sun through: their petals burn, throw shafts of coloured light across the
//        dust of the nave and lay the window down on the floor; the others stay almost dark. The
//        small petals round the middle still hold the chord before. White light is the rhythm: the roundels
//        of the rim are lit one after another by the hat, the eye in the middle by the kick.
//          u_chord      the chord now, packed ({struck: .., part: notes})
//          u_chord_was  the chord before it (ago: 1)
//          u_chord_t    seconds since the chord came ({struck: .., part: since})
//          u_play       0..1: how hard the chord is played: how much sun its petals let through
//          u_key        the key's tonic, 0..11 (C = 0): the petal at the top
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_kick       pulse 1 -> 0: the eye of the rose and a surge in the shafts
//          u_split      snares so far in this bar ({count: .., per: bar}): each breaks the glass into
//                       smaller pieces, more lead between them, until the bar ends and it is whole again
//          u_split_t    seconds since the last snare: the cracks run out from the middle
//          u_hat_n      hats so far ({count: .., per: song}): each lights the next roundel of the rim
//          u_hat_t      seconds since the last hat
//          u_crash      pulse 1 -> 0: the sun full on the window, every petal alight
//          u_voice      0..1: the dust in the air, what the shafts are seen by
//          u_bar        the song's place in bars ({bar: {steady: true}}): the sun crosses behind the
//                       window, so the shafts sweep the nave, and the camera drifts
//          u_video      0..1: with channel0: frame, the clip is the sky, seen through the panes
//          u_high       how far up the frame the rose sits, in half its short side

uniform float u_chord = 12848.0;
uniform float u_chord_was = 0.0;
uniform float u_chord_t = 9.0;
uniform float u_play = 0.7;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_kick = 0.0;
uniform float u_split = 0.0;
uniform float u_split_t = 9.0;
uniform float u_hat_n = 6.0;
uniform float u_hat_t = 0.1;
uniform float u_crash = 0.0;
uniform float u_voice = 0.5;
uniform float u_bar = 1.5;
uniform float u_video = 0.0;
uniform float u_high = 0.0;
#include "fly.glsl"

const float TAU = 6.2831853;
const int AA = 2;             // samples a pixel, each way
const int SHAFT = 26;         // samples of the air along a ray
const float STAND = 3.1;      // the camera, before the window
const float FLOOR = -1.22;    // below the rose's middle; the rose's radius is 1
const float LENS = 2.75;

float lit[12], was_[12];      // each petal: how much sun it lets through; and what is left of the last chord
vec3 stain[12], sun;          // its colour; the way the light goes, for a unit of depth
float rootLit;
vec3 rootHue;

float hash1(float n) { return fract(sin(n * 12.9898) * 43758.5453); }
vec2 hash2(vec2 p) { vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }

float noise(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n = dot(i, vec3(1.0, 57.0, 113.0));
    return mix(mix(mix(hash1(n), hash1(n + 1.0), f.x), mix(hash1(n + 57.0), hash1(n + 58.0), f.x), f.y),
               mix(mix(hash1(n + 113.0), hash1(n + 114.0), f.x), mix(hash1(n + 170.0), hash1(n + 171.0), f.x), f.y), f.z);
}

vec3 hueOf(float h) {                                                   // deep, as glass is: no grey in it, a little of its neighbours
    vec3 c = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return 0.015 + 0.985 * pow(c, vec3(1.5));
}

float noteOf(float packed_, int k) {
    int v = int(packed_ + 0.5), s1 = (v / 128) % 32, s2 = (v / 4096) % 32, s3 = (v / 131072) % 32;
    if (v <= 0 || (k > 0 && s1 == 0) || (k > 1 && s2 == 0) || (k > 2 && s3 == 0)) return -1.0;
    return float(v % 128 + (k > 0 ? s1 : 0) + (k > 1 ? s2 : 0) + (k > 2 ? s3 : 0));
}

int petalOf(float p) { return int(mod(7.0 * (p - floor(u_key + 0.5)) + 1200.0, 12.0) + 0.5) % 12; }

void build() {
    float come = 1.0 - exp(-11.0 * max(u_chord_t, 0.0)), go = exp(-9.0 * max(u_chord_t, 0.0));
    for (int i = 0; i < 12; i++) { lit[i] = 0.0; was_[i] = 0.0; stain[i] = hueOf(u_hue + float(i) / 12.0); }
    for (int k = 0; k < 4; k++) {
        float n = noteOf(u_chord_was, k);
        if (n >= 0.0) { was_[petalOf(n)] = 1.0; lit[petalOf(n)] = go; }
    }
    for (int k = 0; k < 4; k++) {
        float n = noteOf(u_chord, k);
        if (n >= 0.0) lit[petalOf(n)] = max(lit[petalOf(n)], come * (0.38 + 0.72 * u_play) + 0.5 * exp(-5.0 * max(u_chord_t, 0.0)));
    }
    for (int i = 0; i < 12; i++) lit[i] = max(lit[i], 1.15 * u_crash);
    float root = noteOf(u_chord, 0);
    rootHue = root < 0.0 ? stain[0] : stain[petalOf(root)];
    float day = u_bar * TAU / 16.0;
    sun = vec3(0.42 * sin(day), -0.36 - 0.10 * cos(day * 0.5), -1.0);
}

// the stone between the lights: the distance into it from the opening that is nearest (negative inside
// one), which kind that is (0 the eye, 1 a small petal, 2 a petal, 3 a roundel) and its number
float tracery(vec2 p, out int kind, out float num, out vec2 q) {
    float r = length(p), a = atan(p.x, p.y) / TAU * 12.0, j = floor(a + 0.5), da = (a - j) / 12.0 * TAU;
    q = r * vec2(sin(da), cos(da));
    num = mod(j, 12.0);
    float side = abs(q.x) * 0.9659258 - q.y * 0.2588190;
    float d = r - 0.140;
    kind = 0;
    float e = min(max(side + 0.014, max(0.180 - q.y, q.y - 0.295)), length(q - vec2(0.0, 0.295)) - 0.062);
    if (e < d) { d = e; kind = 1; }
    e = min(max(side + 0.019, max(0.385 - q.y, q.y - 0.600)), length(q - vec2(0.0, 0.600)) - 0.136);
    if (e < d) { d = e; kind = 2; }
    e = length(q - vec2(0.0, 0.858)) - 0.083;                           // a roundel over each petal ..
    if (e < d) { d = e; kind = 3; num = mod(2.0 * j, 24.0); q -= vec2(0.0, 0.858); }
    float j2 = floor(a) + 0.5, db = (a - j2) / 12.0 * TAU;              // .. and one between
    vec2 o = r * vec2(sin(db), cos(db)) - vec2(0.0, 0.800);
    e = length(o) - 0.088;
    if (e < d) { d = e; kind = 3; num = mod(2.0 * j2, 24.0); q = o; }
    return d;
}

// how much sun a light of the window lets in, its colour with it
vec3 through(int kind, float num) {
    int i = int(num + 0.5) % 12;
    if (kind == 2) return stain[i] * (0.085 + 1.45 * lit[i]);
    if (kind == 1) return stain[i] * (0.06 + 0.34 * was_[i] + 0.8 * u_crash);
    if (kind == 0) return mix(rootHue, vec3(1.0, 0.93, 0.80), 0.35) * (0.10 + 1.7 * u_kick);
    float ago = mod(floor(u_hat_n + 0.5) - 1.0 - num, 24.0);
    return vec3(1.0, 0.90, 0.72) * (0.035 + (ago < 6.0 ? 0.85 * exp(-0.55 * ago) * (0.55 + 0.75 * exp(-9.0 * max(u_hat_t, 0.0)) * step(ago, 0.5)) : 0.0) + u_crash);
}

// broken glass: the piece at p (its seed), and how far to the lead round it
float shards(vec2 p, out vec2 piece) {
    vec2 i = floor(p), f = fract(p), best = vec2(0.0), at = vec2(0.0);
    float near = 9.0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        vec2 g = vec2(float(x), float(y)), o = g + 0.12 + 0.76 * hash2(i + g + 7.0) - f;
        float d = dot(o, o);
        if (d < near) { near = d; best = o; at = g; }
    }
    piece = i + at;
    float edge = 9.0;
    for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
        vec2 g = at + vec2(float(x), float(y)), o = g + 0.12 + 0.76 * hash2(i + g + 7.0) - f;
        if (dot(best - o, best - o) > 1e-5) edge = min(edge, dot(0.5 * (best + o), normalize(o - best)));
    }
    return edge;
}

// how finely the glass is broken at radius r: a snare's cracks run out, the bar's end mends them the same way
float cells(float r) {
    float n = floor(u_split + 0.5), ran = max(u_split_t, 0.0) * 9.0, since = fract(u_bar);
    if (n > 0.5 && r > ran) n -= 1.0;
    if (n < 0.5 && r > since * 14.0) n = 1.0;
    return n < 0.5 ? 9.0 : n < 1.5 ? 17.0 : 27.0;
}

// the window as a surface at p, w a pixel there: what comes through it (or off its stone); v the ray's slope, for its depth
vec3 window(vec2 p, vec2 v, float w) {
    int kind; float num; vec2 q, piece;
    float d = tracery(p, kind, num, q), r = length(p);
    if (r > 0.985) d = max(d, r - 0.985);
    vec3 col;
    // the glass, set back in the wall
    vec2 g = p + v * 0.045;
    int k2; float n2; vec2 q2;
    float deep = tracery(g, k2, n2, q2);
    if (d < 0.0 && deep < 0.0) {
        float n = cells(r);
        vec2 u = k2 == 3 || k2 == 0 ? q2 * n * 1.15 + float(k2) * 3.0 : vec2(abs(q2.x), q2.y) * n + n2 * 11.0;
        float lead = shards(u, piece) / n;
        vec2 z = hash2(piece + 3.7);
        vec3 c = through(k2, n2);
        // each piece blown on its own: lighter, darker, a little off in hue; streaks and seeds in it
        c = mix(c, c.gbr, 0.13 * z.x) * (0.50 + 0.95 * z.y);
        c = mix(c, vec3(dot(c, vec3(0.45))), z.x > 0.88 ? 0.55 : 0.0);
        float grain = noise(vec3(q2 * mat2(0.8, 0.6, -0.6, 0.8) * vec2(26.0, 90.0) + z * 40.0, 1.0));
        float seed = length(fract(g * 34.0 + z) - 0.5);
        c *= 0.80 + 0.40 * grain + 0.35 * smoothstep(0.11, 0.05, seed) * step(0.72, hash2(floor(g * 34.0 + z)).x);
        vec2 disc = g - (-sun.xy * 1.9 + vec2(0.0, -0.45));               // the sun itself, blurred by the panes
        c *= 0.72 + 1.5 * exp(-5.0 * dot(disc, disc));
        if (u_video > 0.0) {
            vec2 s = (g * 0.5 * min(iResolution.x, iResolution.y) + 0.5 * iResolution.xy) / iResolution.xy + (z - 0.5) * 0.05;
            c = mix(c, (c + 0.05) * (0.15 + 2.2 * texture(iChannel0, clamp(s, 0.0, 1.0)).rgb), u_video);
        }
        float bar = clamp(0.5 + (lead - 0.0042) / max(w, 1e-4), 0.0, 1.0), rim = clamp(0.5 + (-deep - 0.006) / max(w, 1e-4), 0.0, 1.0);
        float glowed = 0.75 + 0.25 * smoothstep(0.0, 0.02, lead);
        col = mix(vec3(0.006, 0.006, 0.008), c * glowed, bar * rim);
    } else {
        // stone: rounded mouldings along the lights, blocks beyond the rose, lit by what is near
        float e = 0.004; int k3; float n3; vec2 q3;
        vec2 grad = vec2(tracery(p + vec2(e, 0.0), k3, n3, q3), tracery(p + vec2(0.0, e), k3, n3, q3)) - d;
        if (r > 0.985) grad = normalize(p) * e;
        float out_ = r > 0.985 ? r - 0.985 : d;
        float roll = r > 0.985 ? (out_ < 0.13 ? cos(out_ / 0.13 * TAU * 1.5) : 0.0) : clamp(1.0 - d / 0.022, 0.0, 1.0);
        vec3 n = normalize(vec3(-normalize(grad + 1e-6) * roll * 0.9, -1.0));
        float rough = noise(vec3(p * 38.0, 2.0)) * 0.6 + noise(vec3(p * 110.0, 5.0)) * 0.4;
        float joint = 1.0;
        if (out_ > 0.13 && r > 0.985) {
            vec2 b = p * vec2(2.6, 5.2);
            b.x += 0.5 * mod(floor(b.y), 2.0);
            vec2 m = min(fract(b), 1.0 - fract(b)) / vec2(2.6, 5.2);
            joint = smoothstep(0.002, 0.010 + w, min(m.x, m.y));
            rough *= 0.7 + 0.6 * hash2(floor(b)).x;
        }
        vec3 stone = vec3(0.40, 0.37, 0.34) * (0.55 + 0.75 * rough) * (0.35 + 0.65 * joint);
        vec3 near = through(kind, num) * exp(-max(d, 0.0) * 16.0);
        col = stone * (vec3(0.115, 0.125, 0.175) * (0.6 + 0.7 * max(dot(n, normalize(vec3(-0.4, 0.7, -0.6))), 0.0)) + 0.40 * near * (0.35 + roll));
        if (d < 0.0) col = stone * (0.02 + 0.55 * through(kind, num));     // the side of an opening, seen past the edge
    }
    return col;
}

// the same light with no glass in it, soft: what the air and the floor get of the point p of the window
vec3 beam(vec2 p, float soft) {
    if (dot(p, p) > 1.1) return vec3(0.0);
    int kind; float num; vec2 q;
    float d = tracery(p, kind, num, q);
    float rays = noise(vec3(p * 15.0, 3.0)) * 0.6 + noise(vec3(p * 34.0, 8.0)) * 0.4;      // each pane its own ray
    return max(through(kind, num) - 0.07, 0.0) * smoothstep(soft, -soft, d + 0.35 * soft) * (0.25 + 1.6 * rays * rays * 1.6);
}

// where the light at a point of the nave came through the window (its plane is z = 0, the nave z < 0)
vec2 source(vec3 p) { return p.xy + sun.xy * p.z; }

vec3 floor_(vec3 p, vec3 rd, float w) {
    vec2 t = mat2(0.7071, 0.7071, -0.7071, 0.7071) * p.xz * 3.1;
    vec2 c = floor(t), m = min(fract(t), 1.0 - fract(t));
    float joint = smoothstep(0.0, 0.02 + 3.0 * w, min(m.x, m.y)), dark = mod(c.x + c.y, 2.0);
    vec3 slab = mix(vec3(0.62, 0.58, 0.52), vec3(0.15, 0.15, 0.17), dark) * (0.75 + 0.5 * hash2(c + 9.0).x) * (0.4 + 0.6 * joint);
    vec2 s = source(p);
    vec3 pool = beam(s, 0.035 + 0.02 * abs(p.z)) * 2.4;
    // and polished: the window upside down in it
    vec3 up = vec3(rd.x, -rd.y, rd.z);
    vec2 seen = p.xy + up.xy * (-p.z / max(up.z, 0.05));
    seen += (hash2(c + 2.0) - 0.5) * 0.10;
    float fres = 0.10 + 0.55 * pow(1.0 - max(-rd.y, 0.0), 4.0);
    return slab * (pool + vec3(0.040, 0.044, 0.060)) + fres * (0.45 + 0.55 * joint) * beam(seen, 0.05) * 0.8;
}

vec3 look(vec3 ro, vec3 rd, float px, float jitter) {
    float tw = rd.z > 1e-4 ? -ro.z / rd.z : 1e3, tf = rd.y < 0.0 ? (FLOOR - ro.y) / rd.y : 1e3, t = min(tw, tf);
    vec3 p = ro + rd * t, col = tw < tf ? window(p.xy, rd.xy / rd.z, t * px) : floor_(p, rd, t * px);
    // the air: dust, seen where the light goes through it
    vec3 air = vec3(0.0);
    float step_ = min(t, 9.0) / float(SHAFT);                              // further off, along the wall, it is lost in the dark
    for (int i = 0; i < SHAFT; i++) {
        vec3 s = ro + rd * step_ * (float(i) + jitter);
        vec3 b = beam(source(s), 0.03 + 0.03 * abs(s.z));
        if (b.r + b.g + b.b < 0.01) continue;
        float dust = noise(s * vec3(3.2, 2.4, 2.2) + vec3(0.10, -0.06, 0.05) * iTime) * 0.65 + noise(s * 8.5 + vec3(-0.1, 0.16, 0.0) * iTime) * 0.35;
        air += b * (0.35 + 1.3 * dust) * step_;
    }
    float thick = (0.13 + 0.42 * u_voice) * (1.0 + 1.3 * u_kick * u_kick);
    return col * exp(-0.05 * t - 0.25 * max(t - 9.0, 0.0)) + air * thick;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    build();
    float drift = u_bar * TAU / 16.0;
    vec3 ro = vec3(0.42 * sin(drift * 0.5 + 0.4), -0.20 + 0.10 * sin(drift), -STAND + 0.28 * sin(drift * 0.5));
    vec3 f = normalize(vec3(0.0) - ro), r = normalize(cross(vec3(0.0, 1.0, 0.0), f)), up = cross(f, r);
    float lens = LENS, high = u_high;
    if (flying()) {
        ro = vec3(u_eye_x, u_eye_y, u_eye_z); f = normalize(vec3(u_to_x, u_to_y, u_to_z) - ro); lens = u_focal; high = 0.0;
        r = normalize(cross(vec3(0.0, 1.0, 0.0), f)); up = cross(f, r); vec3 r_ = r; r = cos(u_roll) * r - sin(u_roll) * up; up = sin(u_roll) * r_ + cos(u_roll) * up;
    }
    float half_ = 0.5 * min(iResolution.x, iResolution.y), px = 1.0 / (half_ * lens * float(AA));
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    vec3 col = vec3(0.0);
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        vec2 uv = (fragCoord + o - 0.5 * iResolution.xy) / half_ - vec2(0.0, high);
        col += look(ro, normalize(f * lens + r * uv.x + up * uv.y), px, fract(grain + 0.25 * float(i)));
    }
    col = 1.0 - exp(-1.55 * col / float(AA * AA));                       // bright glass keeps its colour, and never clips
    fragColor = vec4(pow(col, vec3(0.80)) + (grain - 0.5) / 255.0, 1.0);
}
