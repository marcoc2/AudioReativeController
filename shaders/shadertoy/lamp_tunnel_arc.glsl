// title: Lamp tunnel (rings of coloured lamps in a tube of mirrors)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: we fly down the middle of a tube of narrow upright mirrors with rings of coloured lamps hanging in front of them, every other
//        ring turned half a step. Only the lamps shine: the rows of beads and half moons between the rings are their reflections, cut by the sides of
//        the mirrors, followed from wall to wall. Far off the tube narrows.
//          u_bar        the song's place in bars ({bar: {steady: true}}): the flight, two rings in a bar
//          u_speed      how fast we fly, 1 as drawn (hold it: it is not for a signal)
//          u_kick_t     seconds since the last kick ({since: ..}): every other ring lights up
//          u_snare_t    seconds since the last snare: the rings between those light up
//          u_hat_t      seconds since the last hat: the reflections glint
//          u_crash_t    seconds since the last crash: a white wave comes out of the depth, and the colours after it
//          u_level      how loud the voice is, 0..1: how bright the lamps stay, and the glow round them
//          u_low        how loud the bass is, 0..1: how big the lamps are
//          u_play       how loud the guitar is, 0..1: tilts the mirrors, and the beads move
//          u_chord      the chord now, packed ({struck: .., part: notes}): turns the colours
//          u_key        the key's tonic, 0..11 (C = 0): its chord leaves the colours as drawn
//          u_lamps      lamps in a ring (hold it)
//          u_mirrors    mirrors to a lamp: more is finer beads (hold it)
//          u_mirror     how much light a mirror gives back, 0..1
//          u_hue        turns all the colours, 0..1
//          u_fine       1 draft, 2 fine, 3 finer: how many times a side each point is drawn

uniform float u_bar = 20.0;
uniform float u_speed = 1.0;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_level = 0.4;
uniform float u_low = 0.3;
uniform float u_play = 0.0;
uniform float u_chord = 0.0;
uniform float u_key = 0.0;
uniform float u_lamps = 12.0;
uniform float u_mirrors = 10.0;
uniform float u_mirror = 0.42;
uniform float u_hue = 0.0;
uniform float u_fine = 2.0;

const float TAU = 6.2831853;
const float APART = 0.55, LENS = 1.16, WALL = 1.03;                   // rings apart and the mirrors' radius, when the lamps' is 1; the lens, when the picture is 1 wide
const int BOUNCES = 4;

/** Which ring hangs where a straight tube would have ring `u`: the tube gets narrower far off, so that the rings come apart there. */
float deep(float u) { return log((0.55 + 0.09 * max(u, 0.0)) / 0.8425) / 0.09 + 3.25; }

float g_pale = 1.0;                                                   // 1 for a lamp seen straight, 0 in a mirror
float g_turn;                                                         // how far the chord turns the colours

/** The light of the lamps of ring `n`, now `far` rings ahead of us; `v` -1..1 across a lamp along the tube. */
vec3 lamp(float n, float far, float v) {
    float hue = 0.236 * (far + 0.17 * v) + 0.05 * sin(0.25 * TAU * (far - 5.75)) - 0.01 + g_turn + u_hue;
    vec3 col = clamp(0.5 + 0.95 * cos(TAU * (hue + vec3(0.0, -0.3333, 0.3333))), 0.0, 1.0);
    col = mix(col, vec3(1.0), 0.45 * g_pale * smoothstep(5.0, 10.0, far));       // paler far off
    float odd = mod(n, 2.0), rest = 0.5 - 0.5 * cos(TAU * (far - 3.5) / 3.3);
    float hit = odd < 0.5 ? exp(-u_kick_t * 5.0) : exp(-u_snare_t * 5.0);
    float on = 0.12 + (0.75 + 0.50 * u_level) * mix(rest, 0.75, smoothstep(6.0, 16.0, far) * 0.6) + 0.95 * hit;
    float front = 16.0 * exp(-u_crash_t * 2.2), wave = exp(-pow((far - front) / (0.6 + 0.25 * front), 2.0)) * smoothstep(3.0, 1.0, u_crash_t);
    col = mix(col, vec3(1.0), 0.85 * wave);
    return col * (on + 1.3 * wave);
}

/** What hangs at angle `a`, `at` rings along the tube: a lamp (`w` 1), or the glow round one. */
vec4 ring(float a, float at, float fly, float blur) {
    float n = floor(at + 0.5), step_ = TAU / u_lamps, far = n - fly, size = 0.0925 * (0.90 + 0.28 * u_low);
    vec2 q = vec2((fract(a / step_ + 0.5 * mod(n, 2.0) + 0.5) - 0.5) * step_, (at - n) * APART) / size;
    float r = length(q), on = smoothstep(1.0 + blur, 1.0 - blur, r);
    if (r > 4.0) return vec4(0.0);
    vec3 col = lamp(n, far, q.y);
    float lip = smoothstep(-blur, blur, length(q + vec2(0.0, 0.10)) - 1.0);       // the edge of a lamp is another colour
    vec3 face = mix(col, lamp(n, far + 0.45, q.y) * 0.7, lip) * (1.0 - 0.10 * r * r);
    return vec4(mix(col * (0.05 + 0.10 * u_level) * exp(-1.5 * max(r - 1.0, 0.0)), face * 1.15, on), on);
}

vec3 look(vec2 p, float fly, float unit) {
    vec3 col = vec3(0.0);
    float r = max(length(p), 1e-4), sides = u_lamps * max(floor(u_mirrors + 0.5), 1.0), part = TAU / sides, flat_ = WALL * cos(0.5 * part);
    vec2 d = p / r, at = vec2(0.0);
    float climb = LENS / r, z = 0.0, much = 1.0;               // how far along for each step across
    float fine = climb * climb / (LENS * unit * APART) / (0.55 + 0.09 * climb / APART);               // rings to a point of the picture
    for (int i = 0; i < BOUNCES; i++) {
        float b = dot(at, d), in_ = b * b + 1.0 - dot(at, at), root = sqrt(max(in_, 0.0));
        float s = -b + root;                                          // the lamp on the way; the back of the one just here is not drawn
        vec2 by = at + d * s;
        float ahead = deep((z + s * climb) / APART);
        g_pale = i == 0 ? 1.0 : 0.0;
        vec4 w = ring(atan(by.x, by.y), ahead + fly, fly, clamp(fine * 1.6, 0.015, 0.9));
        col += much * w.rgb * exp(-0.008 * ahead) * (i == 0 ? 1.0 : 1.0 + 1.3 * exp(-u_hat_t * 9.0));
        much *= 1.0 - w.a;
        if (much < 0.01) break;
        // the mirror it meets: first the round wall, then the flat side there
        float t = -b + sqrt(max(b * b + WALL * WALL - dot(at, at), 0.0));
        vec2 to = at + d * t, n;
        float k = 0.0;
        for (int j = 0; j < 2; j++) {
            k = (floor(atan(to.x, to.y) / part) + 0.5) * part;
            n = vec2(sin(k), cos(k));
            t = (flat_ - dot(at, n)) / max(dot(d, n), 1e-3);
            to = at + d * t;
        }
        at = to; z += t * climb;
        float off = abs(atan(at.x, at.y) - k) / part;
        much *= (i == 0 ? sqrt(sqrt(u_mirror)) : u_mirror) * smoothstep(0.5, 0.485, off);              // mirrors do not quite meet
        float lean = k + (fract(k / part * 0.5) < 0.5 ? 1.0 : -1.0) * 0.010 * u_play;
        n = vec2(sin(lean), cos(lean));
        d -= 2.0 * dot(d, n) * n;
    }
    return mix(col, vec3(0.14), smoothstep(1.3, 4.5, fine));          // so far off that rings are finer than a point, they are one grey light
}

void mainImage(out vec4 o, in vec2 at) {
    float fly = u_bar * 2.0 * u_speed;
    fly = mod(fly, 400.0);
    g_turn = 0.0;
    if (u_chord >= 1.0) {                                             // a step round the circle of fifths is a twelfth of the wheel
        float n = mod(float(int(u_chord + 0.5) % 128) - u_key, 12.0);
        g_turn = mod(n * 7.0, 12.0) / 12.0;
    }
    float unit = min(iResolution.x, iResolution.y * 0.8);
    int n = int(clamp(u_fine, 1.0, 4.0) + 0.5);
    vec3 sum = vec3(0.0);
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
        vec2 s = (vec2(i, j) + 0.5) / float(n) - 0.5;
        vec3 c = look((at + s - 0.5 * iResolution.xy) / unit, fly, unit);
        sum += min(c, 1.25);
    }
    vec3 col = sum / float(n * n);
    o = vec4(pow(1.0 - exp(-2.6 * col * col - 0.55 * col), vec3(0.85)), 1.0);
}
