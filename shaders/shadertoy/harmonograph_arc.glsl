// title: Harmonograph (three pendulums tuned to the chord)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: a wire drawn in the air by three pendulums, one for each note of the chord, swinging at the
//        notes' true ratios (a major chord 4:5:6, a minor one 10:12:15) and dying away towards the
//        middle, as the Victorian harmonographs drew on paper. The low note swings it left and right, the
//        middle one up and down, the high one to and fro. A simple chord comes back on its own track after
//        a few swings and draws an open knot; a complex one takes many and weaves a dense one. The notes are taken in
//        the order they stand above the key's tonic, so chords of the same kind still differ. The three
//        walls behind it show the wire flat, from each side: two notes at a time, the figure of the interval
//        between them. The colour is of the note that pulls the wire hardest there, by its place on
//        the circle of fifths (as in iris_reactor_arc). On a new chord the pendulums change tune and
//        the wire swirls into the next figure.
//          u_chord      the chord now, packed ({struck: .., part: notes}); of four notes the fifth is left out
//          u_chord_was  the chord before it (ago: 1)
//          u_chord_t    seconds since the chord came ({struck: .., part: since})
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_tension    0..1: out of tune: the figure doesn't close, and slowly turns over itself
//          u_kick_t     seconds since the last kick: it pushes the pendulums, the figure leaps out and
//                       dies back, a light running down the wire
//          u_snare_t    seconds since the last snare: it plucks the wire, and the shiver runs along it
//          u_hat_n      hats so far ({count: .., per: song}): each moves the beads one step along the wire
//          u_hat_t      seconds since the last hat
//          u_crash      pulse 1 -> 0: throws all three out of tune, white hot, until they lock again
//          u_bass       0..1: how thick the wire is
//          u_play       0..1: how brightly the wire glows
//          u_voice      0..1: the light of the drawings on the walls
//          u_bar        the song's place in bars ({bar: {steady: true}}): turns the figure and the camera
//          u_high       how far up the frame the figure hangs, in half its short side

#include "fly.glsl"
uniform float u_chord = 12848.0;
uniform float u_chord_was = 0.0;
uniform float u_chord_t = 9.0;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_tension = 0.0;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_n = 3.0;
uniform float u_hat_t = 9.0;
uniform float u_crash = 0.0;
uniform float u_bass = 0.5;
uniform float u_play = 0.6;
uniform float u_voice = 0.5;
uniform float u_bar = 1.3;
uniform float u_high = 0.0;

const float TAU = 6.2831853;
const int N = 1320;           // pieces of the wire
const float SWINGS = 24.0;    // of the highest note, from end to end
const float WALL = 1.24;      // the walls, from the middle
const float LENS = 3.25;
const int BEADS = 10;

vec3 speed, phase, hue_[3];   // the pendulums: radians per piece-of-one of the wire, where each starts, its colour
float swing, wire, step_, flash;
vec3 eye, ax, ay, az;

vec3 hueOf(float h) {
    vec3 c = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return 0.02 + 0.98 * c * c * (3.0 - 2.0 * c);
}

// a packed chord's three voices above the key's tonic, low to high: their ratios (the highest 1), their hues
void tune(float packed_, out vec3 ratio, out vec3 place) {
    float just[12] = float[12](1.0, 16.0 / 15.0, 9.0 / 8.0, 6.0 / 5.0, 5.0 / 4.0, 4.0 / 3.0, 7.0 / 5.0, 3.0 / 2.0, 8.0 / 5.0, 5.0 / 3.0, 9.0 / 5.0, 15.0 / 8.0);
    int v = int(packed_ + 0.5), s1 = (v / 128) % 32, s2 = (v / 4096) % 32, s3 = (v / 131072) % 32;
    if (s1 == 0) s1 = 7;                                                // one note alone: with its fifth and octave
    int top = s3 > 0 ? s1 + s2 + s3 : s2 > 0 ? s1 + s2 : 12;            // each step is from the note below
    int root = ((v % 128) - int(u_key + 0.5) + 120) % 12;
    ivec3 up = ivec3(0, s1, top), q = (root + up) % 12;
    vec3 r = vec3(just[up.x % 12], just[up.y % 12], just[up.z % 12]), p = vec3((q * 7) % 12) / 12.0;
    for (int i = 0; i < 3; i++) if (q[i] < root) r[i] *= 0.5;
    if (up.z % 12 == 0) { q.z += 12; r.z *= 2.0; }
    // sorted, low to high
    if (q.x > q.y) { q = q.yxz; r = r.yxz; p = p.yxz; }
    if (q.y > q.z) { q = q.xzy; r = r.xzy; p = p.xzy; }
    if (q.x > q.y) { q = q.yxz; r = r.yxz; p = p.yxz; }
    ratio = r / r.z;
    place = p;
}

void build() {
    vec3 now, was, pn, pw;
    tune(u_chord, now, pn);
    tune(u_chord_was < 1.0 ? u_chord : u_chord_was, was, pw);
    float t = max(u_chord_t, 0.0), come = 1.0 - exp(-9.0 * t) * (1.0 + 9.0 * t), mixed = clamp(t * 7.0, 0.0, 1.0);
    vec3 ratio = mix(was, now, come);
    ratio *= 1.0 + vec3(0.011, -0.007, 0.0) * u_tension + vec3(0.034, -0.026, 0.0) * u_crash * u_crash;
    speed = ratio * TAU * SWINGS;
    for (int i = 0; i < 3; i++) hue_[i] = mix(hueOf(u_hue + pw[i]), hueOf(u_hue + pn[i]), mixed);
    phase = vec3(u_bar / 8.0, 0.25 - u_bar / 12.0, 0.125) * TAU;
    float k = max(u_kick_t, 0.0);
    swing = 0.74 + 0.30 * (1.0 - exp(-70.0 * k)) * exp(-3.6 * k);
    wire = 0.013 + 0.021 * clamp(u_bass, 0.0, 1.0);
    step_ = floor(u_hat_n + 0.5) - exp(-22.0 * max(u_hat_t, 0.0));
    flash = exp(-7.0 * max(u_hat_t, 0.0));
    float a = 0.66 + 0.24 * sin(u_bar * TAU / 16.0), e = 0.40 + 0.09 * sin(u_bar * TAU / 12.0 + 1.0);
    eye = 5.3 * vec3(sin(a) * cos(e), sin(e), -cos(a) * cos(e));
    if (flying()) eye = flyEye();
    az = normalize((flying() ? flyTo() : vec3(0.0)) - eye);
    ax = normalize(cross(vec3(0.0, 1.0, 0.0), az));
    ay = cross(az, ax);
}

// the place along the wire (0 its outer end, 1 the middle) .. and how the pendulums pull there
vec3 at(float u, vec3 s) {
    float size = swing * exp(-0.34 * u);
    // the pluck: a shiver running down the wire
    float run = u - max(u_snare_t, 0.0) * 2.2, pack = exp(-run * run * 40.0) * exp(-2.0 * max(u_snare_t, 0.0));
    size *= 1.0 + 0.30 * pack * sin(u * TAU * SWINGS * 5.0);
    return s * size;
}

vec3 pull(vec3 c) {                                                     // c how fast each swings, of its own fastest
    vec3 w = c * c + 1e-5;
    w /= max(w.x, max(w.y, w.z));                                       // at a standstill too
    w *= w;
    w *= w * w;
    return w / max(w.x + w.y + w.z, 1e-4);
}

vec3 colourAt(vec3 c) { vec3 w = pull(c); return hue_[0] * w.x + hue_[1] * w.y + hue_[2] * w.z; }

float surge(float u) {                                                  // the kick's light, running down the wire
    float k = max(u_kick_t, 0.0), run = u - k * 2.6;
    return exp(-run * run * 700.0) * exp(-1.5 * k) * step(k, 5.0);
}

vec2 flat_(vec3 p, int side) { return side == 0 ? p.xy : side == 1 ? p.xz : p.zy; }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    build();
    float half_ = 0.5 * min(iResolution.x, iResolution.y), px = 1.0 / half_;
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) * px - vec2(0.0, flying() ? 0.0 : u_high);
    uv = flyUv(uv, LENS);
    // the wall behind this pixel
    vec3 rd = normalize(az * LENS + ax * uv.x + ay * uv.y);
    vec3 far = vec3(rd.z > 1e-4 ? (WALL - eye.z) / rd.z : 1e3, rd.y < -1e-4 ? (-WALL - eye.y) / rd.y : 1e3, rd.x < -1e-4 ? (-WALL - eye.x) / rd.x : 1e3);
    int side = far.x < far.y && far.x < far.z ? 0 : far.y < far.z ? 1 : 2;
    float reach = min(far.x, min(far.y, far.z));
    vec3 hit = eye + rd * reach;
    vec2 wp = flat_(hit, side);
    float facing = abs(side == 0 ? rd.z : side == 1 ? rd.y : rd.x), wpx = reach * px / LENS / max(facing, 0.25);

    // one walk down the wire, for the four samples of the pixel and for the wall
    vec4 X = uv.x + px * vec4(-0.125, 0.375, 0.125, -0.375), Y = uv.y + px * vec4(-0.375, -0.125, 0.375, 0.125);
    vec4 near = vec4(1e3), place = vec4(-1.0), across = vec4(0.0);
    vec3 glow = vec3(0.0), draw = vec3(0.0);
    float du = 1.0 / float(N), drawn = 1e3;
    vec3 turnC = cos(speed * du), turnS = sin(speed * du), s = sin(phase), c = cos(phase);
    vec3 p = at(0.0, s), q = p - eye;
    vec3 a = vec3(dot(q, ax), dot(q, ay), dot(q, az));
    a.xy *= LENS / a.z;
    vec2 fa = flat_(p, side);
    for (int i = 1; i <= N; i++) {
        vec3 s2 = s * turnC + c * turnS;
        c = c * turnC - s * turnS;
        s = s2;
        float u = float(i) * du;
        p = at(u, s);
        q = p - eye;
        vec3 b = vec3(dot(q, ax), dot(q, ay), dot(q, az));
        b.xy *= LENS / b.z;
        vec2 ab = b.xy - a.xy, fb = flat_(p, side), fab = fb - fa;
        float ll = dot(ab, ab) + 1e-9, r = wire * LENS / b.z;
        vec2 m = uv - 0.5 * (a.xy + b.xy);
        float md = dot(m, m);
        if (md < 0.05) {
            float len = sqrt(ll), g = len * smoothstep(0.05, 0.0, md) / (md + 0.0009);
            glow += colourAt(c) * g * (1.0 + 5.0 * surge(u));
            if (md < (0.5 * len + r + px) * (0.5 * len + r + px) * 1.5) {
                vec4 h = clamp(((X - a.x) * ab.x + (Y - a.y) * ab.y) / ll, 0.0, 1.0);
                vec4 dx = X - a.x - h * ab.x, dy = Y - a.y - h * ab.y, z = mix(vec4(a.z), vec4(b.z), h);
                vec4 in_ = step(dx * dx + dy * dy, vec4(r * r)) * step(z, near);
                near = mix(near, z, in_);
                place = mix(place, u - du + h * du, in_);
                across = mix(across, (dx * ab.y - dy * ab.x) / (len * r), in_);
            }
        }
        vec2 fm = wp - fa;
        float k = clamp(dot(fm, fab) / (dot(fab, fab) + 1e-9), 0.0, 1.0);
        fm -= k * fab;
        float fd = dot(fm, fm);
        drawn = min(drawn, fd);
        if (fd < 0.02) draw += colourAt(c) * sqrt(dot(fab, fab)) * smoothstep(0.02, 0.0, fd) / (fd + 0.00025);
        a = b;
        fa = fb;
    }

    // the walls: squared paper, the figure drawn on them in light
    vec2 sq = abs(fract(wp / (WALL / 6.0) + 0.5) - 0.5) * (WALL / 6.0), big = abs(fract(wp / (WALL / 1.5) + 0.5) - 0.5) * (WALL / 1.5);
    float rule = smoothstep(wpx * 1.2, 0.0, min(sq.x, sq.y) - 0.0008) * 0.30 + smoothstep(wpx * 1.2, 0.0, min(big.x, big.y) - 0.0016) * 0.55;
    vec3 out_ = abs(hit);
    float corner = side == 0 ? min(hit.x + WALL, hit.y + WALL) : side == 1 ? min(hit.x + WALL, WALL - hit.z) : min(hit.y + WALL, WALL - hit.z);
    float lamp = exp(-0.22 * dot(wp, wp)) * (0.45 + 0.55 * smoothstep(0.0, 0.7, corner));
    vec3 tone = side == 0 ? hue_[0] + hue_[1] : side == 1 ? hue_[0] + hue_[2] : hue_[1] + hue_[2];      // the two notes it shows
    vec3 paper = vec3(0.020, 0.023, 0.036) + 0.012 * tone;
    vec3 back = paper * lamp + rule * lamp * (vec3(0.045, 0.050, 0.075) + 0.045 * tone);
    float line = smoothstep(0.0075 + wpx, 0.0075 - wpx, sqrt(drawn));
    vec3 ink = draw / max(max(draw.r, max(draw.g, draw.b)), 1e-3);
    float light = 0.16 + 0.95 * u_voice;
    back += (0.62 * line * ink + 0.00042 * draw) * light * (1.0 + 0.8 * u_crash);

    // the wire, a round one with a dark edge, so that it reads where it crosses itself
    vec3 col = vec3(0.0), key = normalize(vec3(-0.35, 0.75, -0.55));
    vec3 lampV = vec3(dot(key, ax), dot(key, ay), dot(key, az));
    float covered = 0.0;
    for (int i = 0; i < 4; i++) {
        if (place[i] < 0.0) continue;
        covered += 0.25;
        float u = place[i], x = clamp(across[i], -1.0, 1.0);
        vec3 co = cos(phase + speed * u) * speed, own = colourAt(co / speed);
        vec3 v = co * swing, tv = vec3(dot(v, ax), dot(v, ay), dot(v, az));
        vec2 dir = normalize(tv.xy + 1e-5);
        vec3 n = vec3(vec2(dir.y, -dir.x) * x, -sqrt(max(1.0 - x * x, 0.0)));
        float lit = max(dot(n, lampV), 0.0), shine = pow(max(dot(reflect(vec3(0.0, 0.0, 1.0), n), lampV), 0.0), 26.0);
        float depth = clamp(1.25 - 0.42 * (near[i] - 4.4), 0.35, 1.25);           // farther, darker
        float hot = surge(u);
        vec3 w = own * (0.16 + 0.50 * lit + 0.75 * u_play) + 0.55 * shine;
        w = mix(w, vec3(1.0, 0.97, 0.92), clamp(0.85 * hot + 0.75 * u_crash * (1.0 - x * x), 0.0, 1.0));
        w *= depth * smoothstep(1.0, 0.70, abs(x));
        col += 0.25 * w;
    }
    col += back * (1.0 - covered);
    // the beads, evenly spread along the wire, each hat one step on
    float ball = 0.034 + 1.25 * wire + 0.026 * flash;
    for (int k = 0; k < BEADS; k++) {
        float u = fract((float(k) + step_ * 0.25) / float(BEADS));
        vec3 q2 = at(u, sin(phase + speed * u)) - eye, own = colourAt(cos(phase + speed * u));
        float z = dot(q2, az), r = ball * LENS / z;
        vec2 o = (uv - vec2(dot(q2, ax), dot(q2, ay)) * LENS / z) / r;
        float d2 = dot(o, o), in_ = 0.0;
        glow += own * flash * 420.0 * exp(-0.40 * d2);
        if (d2 > 1.2) continue;
        for (int i = 0; i < 4; i++) in_ += 0.25 * step(z - ball, near[i]);
        in_ *= smoothstep(1.0 + 1.5 * px / r, 1.0 - 1.5 * px / r, sqrt(d2));
        vec3 n = vec3(o, -sqrt(max(1.0 - d2, 0.0)));
        float lit = max(dot(n, lampV), 0.0), shine = pow(max(dot(reflect(vec3(0.0, 0.0, 1.0), n), lampV), 0.0), 40.0);
        vec3 w = mix(own, vec3(1.0), 0.55 + 0.45 * flash) * (0.22 + 0.75 * lit + 0.35 * flash) + shine;
        col = mix(col, w, in_);
    }
    col += glow * 0.00030 * (0.25 + 1.5 * u_play + 0.8 * u_crash);
    float top = max(col.r, max(col.g, col.b));                          // brighter, never paler
    col *= (1.0 - exp(-1.6 * top)) / max(top, 1e-4);
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    fragColor = vec4(pow(col, vec3(0.84)) + (grain - 0.5) / 255.0, 1.0);
}
