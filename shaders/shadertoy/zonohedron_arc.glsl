// title: Zonohedron (a crystal inside a turning shell of glass slabs)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: a glass icosahedron turns end over end inside a shell of 24 loose glass slabs and 6 thin blades, which turns about the line of
//        sight. Black studio, big soft lamps out of the picture. The light is followed through the glass: it bends, bounces
//        inside and comes out split in colours at the slanted sides.
//          u_bar        the song's place in bars ({bar: {steady: true}}): one whole turn in 4 bars, and it starts again without a seam
//          u_turns      whole turns in 4 bars, 1 as drawn (whole numbers; hold it)
//          u_open       how far the slabs stand from the middle, 0 as drawn, 0..0.6
//          u_kick_t     seconds since the last kick: the slabs jump outwards and fall back
//          u_kick       how far they jump, 0..2
//          u_snare_t    seconds since the last snare: the lamps behind flash through the glass
//          u_hat_t      seconds since the last hi-hat: the edges catch the light
//          u_crash_t    seconds since the last crash: the shell bursts open and closes again
//          u_level      how loud the voice is, 0..1: how bright the lamps behind are
//          u_low        how loud the bass is, 0..1: how big the crystal in the middle is
//          u_rainbow    how much the glass splits the colours, 1 as drawn
//          u_tint       colour of the lamps: 0 white, 1 two colours that turn with u_hue
//          u_hue        which colours, in turns of the wheel
//          u_zoom       how near it is, 1 as drawn (hold it)
//          u_shutter    how long the camera's eye stays open, in bars: blurs what turns fast (hold it)
//          u_fine       1 draft, 2 fine, 3 finer, 4 finest: how many times a side each point is drawn

uniform float u_bar = 20.0;
uniform float u_turns = 1.0;
uniform float u_open = 0.0;
uniform float u_kick_t = 9.0;
uniform float u_kick = 1.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_level = 0.5;
uniform float u_low = 0.4;
uniform float u_rainbow = 1.0;
uniform float u_tint = 0.0;
uniform float u_hue = 0.0;
uniform float u_zoom = 1.0;
uniform float u_shutter = 0.006;
uniform float u_fine = 2.0;

const float TAU = 6.2831853, FAR = 4.6, LENS = 2.879;                 // the camera: how far, and its focal length for half a picture's width of 1
const vec3 BLACK = vec3(0.0022, 0.0016, 0.0018);
const int NONE = -1, CORE = 24, BLADE = 25;

// Half the shell: each slab's three directions (along, across, outwards) and the middle of its outer face. The other half is
// the same turned half a turn about y.
const vec3 SX[12] = vec3[12](vec3(-0.886, -0.402, -0.233), vec3(-0.923, 0.335, -0.190), vec3(0.870, 0.400, -0.288), vec3(0.902, -0.305, -0.307),
                                vec3(0.977, 0.140, 0.160), vec3(0.630, -0.600, 0.492), vec3(-0.973, -0.144, 0.178), vec3(-0.550, 0.637, 0.540),
                                vec3(0.316, 0.412, 0.855), vec3(-0.513, -0.094, -0.853), vec3(-0.316, -0.412, 0.855), vec3(0.513, 0.094, -0.853));
const vec3 SY[12] = vec3[12](vec3(-0.312, 0.886, -0.342), vec3(-0.236, -0.882, -0.408), vec3(0.248, -0.860, -0.445), vec3(0.173, 0.905, -0.389),
                                vec3(-0.041, -0.615, 0.787), vec3(0.726, 0.232, -0.647), vec3(0.045, 0.643, 0.765), vec3(-0.761, -0.116, -0.638),
                                vec3(-0.585, 0.794, -0.166), vec3(-0.421, -0.839, 0.345), vec3(0.585, -0.794, -0.166), vec3(0.421, 0.839, 0.345));
const vec3 SN[12] = vec3[12](vec3(-0.344, 0.230, 0.910), vec3(-0.304, -0.331, 0.893), vec3(0.426, -0.316, 0.848), vec3(0.396, 0.298, 0.869),
                                vec3(-0.209, 0.776, 0.595), vec3(0.274, 0.765, 0.583), vec3(0.224, -0.753, 0.619), vec3(-0.344, -0.762, 0.549),
                                vec3(-0.747, -0.448, 0.492), vec3(-0.748, 0.536, 0.391), vec3(0.747, 0.448, 0.492), vec3(0.748, -0.536, 0.391));
const vec3 SC[12] = vec3[12](vec3(-0.261, 0.258, 0.722), vec3(-0.261, -0.250, 0.655), vec3(0.236, -0.258, 0.750), vec3(0.262, 0.250, 0.695),
                                vec3(-0.327, 0.599, 0.735), vec3(0.327, 0.633, 0.447), vec3(0.262, -0.644, 0.517), vec3(-0.329, -0.621, 0.467),
                                vec3(-0.717, -0.368, 0.321), vec3(-0.628, 0.451, 0.329), vec3(0.717, 0.368, 0.321), vec3(0.628, -0.451, 0.329));
// A slab: four sides (which way they look, how far out they are) and how thick it is.
const vec3 SIDE[4] = vec3[4](vec3(-0.9094, -0.4158, 0.2404), vec3(-0.3974, 0.9176, 0.1218), vec3(0.6682, 0.7439, 0.1941), vec3(0.0, -1.0, 0.0948));
const float THICK = 0.1, BEVEL = 0.015, PILLOW = 0.30;
const float PH = 1.618034, IP = 0.618034, R3 = 0.57735;
const vec3 FACE[10] = vec3[10](vec3(R3), vec3(-R3, R3, R3), vec3(R3, -R3, R3), vec3(R3, R3, -R3),
                               vec3(IP, 0, PH) * R3, vec3(-IP, 0, PH) * R3, vec3(0, PH, IP) * R3, vec3(0, PH, -IP) * R3, vec3(PH, IP, 0) * R3, vec3(PH, -IP, 0) * R3);
const mat3 SHELL0 = mat3(0.978, 0.059, -0.200,  -0.059, 0.998, 0.006,  0.200, 0.006, 0.980);
const mat3 BLADE0 = mat3(0.991, 0.023, -0.133,  -0.023, 1.0, 0.0,  0.133, 0.003, 0.991);
const mat3 CORE0 = mat3(0.914, 0.335, -0.230,  -0.136, 0.786, 0.603,  0.383, -0.520, 0.763);

mat3 g_shell, g_blade, g_core;                                         // where each of the three has turned to (columns: its axes, seen by the camera)
float g_push, g_size, g_flash, g_back, g_hat;

mat3 spin(vec3 a, float t) {
    float c = cos(t), s = sin(t); vec3 b = a * (1.0 - c);
    return mat3(c + b.x * a.x, b.x * a.y + s * a.z, b.x * a.z - s * a.y,  b.y * a.x - s * a.z, c + b.y * a.y, b.y * a.z + s * a.x,
                b.z * a.x + s * a.y, b.z * a.y - s * a.x, c + b.z * a.z);
}

vec3 wheel(float h) { return 0.5 + 0.5 * cos(TAU * (h + vec3(0.0, 0.333, 0.667))); }

/** A soft lamp in direction c, `u` its long side: bright at one end, fading to the other. */
float lamp(vec3 d, vec3 c, vec3 u, vec2 size, float fade) {
    float k = dot(d, c); if (k < 0.05) return 0.0;
    u = normalize(u - c * dot(u, c)); vec2 p = vec2(dot(d, u), dot(d, cross(c, u))) / (k * size);
    vec2 e = smoothstep(vec2(1.0), vec2(0.55), abs(p)); float g = clamp(0.5 + 0.5 * p.x, 0.0, 1.0);
    return e.x * e.y * mix(1.0, g * g * g, fade);
}

/** What a ray that has left the glass in direction d sees: lamps round a black room. */
vec3 room(vec3 d) {
    vec3 a = mix(vec3(1.0, 0.995, 0.99), 1.5 * wheel(u_hue), u_tint), b = mix(vec3(0.985, 0.99, 1.0), 1.5 * wheel(u_hue + 0.45), u_tint);
    vec3 c = BLACK;
    c += a * 46.0 * lamp(d, normalize(vec3(-0.42, 0.50, 0.74)), vec3(0.75, 1, 0), vec2(0.60, 0.62), 1.0);       // the big one, over the camera's left shoulder
    c += b * 14.0 * lamp(d, normalize(vec3(0.15, 0.97, 0.05)), vec3(1, 0, 0.3), vec2(0.75, 0.30), 0.8);
    c += b * 24.0 * lamp(d, normalize(vec3(0.84, -0.38, 0.38)), vec3(0.2, 1, 0), vec2(0.70, 0.36), 1.0);
    c += a * 15.0 * lamp(d, normalize(vec3(-0.92, -0.38, 0.05)), vec3(0, 1, 0.3), vec2(0.70, 0.34), 0.9);
    c += b * 6.0 * lamp(d, normalize(vec3(0.15, -0.97, 0.20)), vec3(1, 0, 0), vec2(0.80, 0.30), 0.8);
    c += a * g_back * 1.9 * lamp(d, normalize(vec3(-0.72, 0.35, -0.60)), vec3(0.2, 1, 0), vec2(0.60, 0.28), 0.8);
    c += b * g_back * 1.6 * lamp(d, normalize(vec3(0.74, -0.25, -0.62)), vec3(-0.2, 1, 0), vec2(0.62, 0.26), 0.8);
    c += a * g_back * 1.2 * lamp(d, normalize(vec3(0.10, 0.80, -0.60)), vec3(1, 0, 0), vec2(0.70, 0.22), 0.7);
    return c;
}

/** Into a slab's own frame, and back out of it. */
vec3 into(vec3 v, int i) { int k = i % 12; if (i >= 12) v.xz = -v.xz; return vec3(dot(v, SX[k]), dot(v, SY[k]), dot(v, SN[k])); }
vec3 outof(vec3 v, int i) { int k = i % 12; v = v.x * SX[k] + v.y * SY[k] + v.z * SN[k]; if (i >= 12) v.xz = -v.xz; return v; }
vec3 middle(int i) { int k = i % 12; return vec3(dot(SC[k], SX[k]), dot(SC[k], SY[k]), dot(SC[k], SN[k]) + g_push); }

vec3 slabside(int j) { return j < 4 ? vec3(SIDE[j].xy, 0.0) : vec3(0.0, 0.0, j == 4 ? 1.0 : -1.0); }
float slabat(int j) { return j < 4 ? SIDE[j].z : (j == 4 ? 0.0 : THICK); }
vec3 coreside(int j) { return j < 10 ? FACE[j] : -FACE[j - 10]; }

/** Where a line goes into and comes out of a solid with flat sides (x in, y out), and by which side. */
vec2 cut(vec3 o, vec3 d, bool core, out ivec2 by) {
    vec2 t = vec2(-1e9, 1e9); by = ivec2(0);
    int n = core ? 20 : 6;
    for (int j = 0; j < n; j++) {
        vec3 m = core ? coreside(j) : slabside(j); float h = (core ? g_size : slabat(j)) - dot(m, o), k = dot(m, d);
        if (abs(k) < 1e-6) { if (h < 0.0) return vec2(1.0, -1.0); continue; }
        h /= k;
        if (k < 0.0) { if (h > t.x) { t.x = h; by.x = j; } } else if (h < t.y) { t.y = h; by.y = j; }
    }
    return t;
}

/** The way side j looks at p, rounded near its edges as cut glass is. */
vec3 rounded(vec3 p, int j, bool core, bool edge) {
    vec3 m = core ? coreside(j) : slabside(j), add = vec3(0.0); int n = core ? 20 : 6;
    for (int i = 0; i < n; i++) {
        if (i == j || !edge) continue;
        vec3 q = core ? coreside(i) : slabside(i); float gap = (core ? g_size : slabat(i)) - dot(q, p);
        if (gap < BEVEL && dot(q, m) > -0.9) { float k = 1.0 - max(gap, 0.0) / BEVEL; add += q * k * k; }
    }
    if (!core) { vec3 c = p - vec3(0.05, 0.03, -0.05); add += PILLOW * (c - m * dot(c, m)); }        // cut and polished by hand: no side is quite flat
    return normalize(m + add);
}

struct Hit { float t; int id; vec3 n, flat_n; };

/** The first glass a ray in the open meets. */
Hit meet(vec3 o, vec3 d, bool edge) {
    Hit h = Hit(1e9, NONE, vec3(0), vec3(0)); ivec2 by; int side = 0; vec3 lo = vec3(0), ld = vec3(0);
    float b = dot(o, d), rest = dot(o, o) - b * b, far = 1.25 + g_push;
    if (rest > far * far) return h;
    float ball = g_size * 1.2585;
    if (rest < ball * ball) {
        vec3 p = o * g_core, q = d * g_core; vec2 t = cut(p, q, true, by);
        if (t.x < t.y && t.x > 1e-4) { h.t = t.x; h.id = CORE; side = by.x; lo = p; ld = q; }
    }
    vec3 so = o * g_shell, sd = d * g_shell;
    for (int i = 0; i < 24; i++) {
        int k = i % 12; vec3 c = SC[k] + SX[k] * 0.055 + SN[k] * (g_push - 0.05); if (i >= 12) c.xz = -c.xz;
        vec3 w = c - so; float a = dot(w, sd); if (a < -0.37 || a - 0.37 > h.t || dot(w, w) - a * a > 0.137) continue;
        vec3 p = into(so, i) - middle(i), q = into(sd, i); vec2 t = cut(p, q, false, by);
        if (t.x < t.y && t.x > 1e-4 && t.x < h.t) { h.t = t.x; h.id = i; side = by.x; lo = p; ld = q; }
    }
    so = o * g_blade; sd = d * g_blade;
    for (int a = 0; a < 3; a++) {                                       // a blade lies in the plane of its axis and its length
        int out_ = (a + 2) % 3, len = (a + 1) % 3, thin = a;           // z holds y, x holds z, y holds x
        float t = -so[thin] / sd[thin]; vec3 p = so + sd * t;
        if (t > 1e-4 && t < h.t && abs(abs(p[out_]) - 0.955 - g_push) < 0.046 && abs(p[len]) < 0.36) {
            h.t = t; h.id = BLADE; vec3 m = vec3(0); m[thin] = -sign(sd[thin]); h.flat_n = g_blade * m; m[len] += 0.9 * p[len]; h.n = g_blade * normalize(m);
        }
    }
    if (h.id == CORE) { h.n = g_core * rounded(lo + ld * h.t, side, true, edge); h.flat_n = g_core * coreside(side); }
    else if (h.id >= 0 && h.id < 24) { h.n = g_shell * outof(rounded(lo + ld * h.t, side, false, edge), h.id); h.flat_n = g_shell * outof(slabside(side), h.id); }
    return h;
}

/** From inside glass `id`: where the ray reaches its skin. */
Hit leave(vec3 o, vec3 d, int id, bool edge) {
    Hit h = Hit(0.0, id, vec3(0), vec3(0)); ivec2 by; bool core = id == CORE;
    vec3 p = core ? o * g_core : into(o * g_shell, id) - middle(id), q = core ? d * g_core : into(d * g_shell, id);
    h.t = max(cut(p, q, core, by).y, 0.0); vec3 m = rounded(p + q * h.t, by.y, core, edge), f = core ? coreside(by.y) : slabside(by.y);
    h.n = core ? g_core * m : g_shell * outof(m, id); h.flat_n = core ? g_core * f : g_shell * outof(f, id);
    return h;
}

float mirror(float c, float n1, float n2) {                            // how much a surface sends back
    float s2 = n1 * n1 / (n2 * n2) * (1.0 - c * c); if (s2 >= 1.0) return 1.0;
    float k = sqrt(1.0 - s2), a = (n1 * c - n2 * k) / (n1 * c + n2 * k), b = (n1 * k - n2 * c) / (n1 * k + n2 * c);
    return 0.5 * (a * a + b * b);
}

/** Follow one ray through everything. `n` how much the glass bends it. Only the first glass shows its rounded edges: seen again through
 *  more glass they are finer than a point, and would only glitter. */
vec3 follow(vec3 o, vec3 d, float n, int steps) {
    vec3 sum = vec3(0); float w = 1.0; int in_ = NONE;
    for (int i = 0; i < steps; i++) {
        if (in_ == NONE) {
            Hit h = meet(o, d, i == 0);
            if (h.id == NONE) return sum + w * room(d);
            vec3 m = dot(h.n, d) < 0.0 ? h.n : h.flat_n; float f = mirror(-dot(m, d), 1.0, n); if (h.id == BLADE) f = min(f, 0.25);
            vec3 r = reflect(d, m); if (dot(r, h.flat_n) < 0.0) r = reflect(d, h.flat_n);
            sum += w * f * room(r);
            if (h.id == BLADE) { sum += w * (1.0 - f) * 0.45 * (room(refract(d, m, 1.0 / n)) * 0.6 + 0.05); w *= 0.55 * (1.0 - f); o += d * (h.t + 3e-4); continue; }   // thin: half of what is behind shows
            w *= 1.0 - f; o += d * h.t; d = refract(d, m, 1.0 / n); if (dot(d, h.flat_n) > -0.001) d = normalize(d - h.flat_n * (dot(d, h.flat_n) + 0.02));
            in_ = h.id; o += d * 2e-4;
        } else {
            Hit h = leave(o, d, in_, i == 1); o += d * h.t;
            vec3 m = dot(h.n, d) > 0.0 ? h.n : h.flat_n; float f = mirror(dot(m, d), n, 1.0);
            w *= exp(-0.10 * h.t);
            if (f > 0.5) { d = reflect(d, m); if (dot(d, h.flat_n) > -0.001) d = reflect(d, h.flat_n); w *= f; o += d * 2e-4; }
            else { sum += w * f * 0.35 * room(reflect(d, m)); w *= 1.0 - f; d = refract(d, -m, n); if (dot(d, h.flat_n) < 0.001) d = normalize(d + h.flat_n * 0.02); in_ = NONE; o += d * 2e-4; }
        }
        if (w < 0.01) return sum;
    }
    return sum + w * room(d);
}

vec3 look(vec3 o, vec3 d, float j) {
    Hit h = meet(o, d, true); float split = (h.id == CORE ? 0.004 : 0.009) * u_rainbow;                       // the way through the crystal is long: it splits more by itself
    if (h.id == NONE) return BLACK;
    vec3 c;                                                             // red bends least and blue most; j spreads the three over the whole band
    c.r = follow(o, d, 1.52 + split * (j - 1.0), 9).r; c.g = follow(o, d, 1.52 + split * j, 9).g; c.b = follow(o, d, 1.52 + split * (j + 1.0), 9).b;
    vec3 m = dot(h.n, d) < 0.0 ? h.n : h.flat_n, r = reflect(d, m); float f = mirror(-dot(m, d), 1.0, 1.52);
    if (h.id != BLADE) c += f * (follow(o + d * h.t + h.flat_n * 3e-4, r, 1.52, 6) - room(r));       // the first mirror image shows the other slabs, not only the room
    c += g_hat * (1.0 - smoothstep(0.90, 0.995, dot(h.n, h.flat_n))) * vec3(1.1, 1.15, 1.25);
    return max(c, 0.0);
}

/** Where everything has turned to at `bar`. */
void pose(float bar) {
    float x = fract(bar * 0.25 * u_turns), a = TAU * (x + 0.07 * sin(TAU * x)), burst = exp(-u_crash_t * 1.3) * smoothstep(0.0, 0.09, u_crash_t);
    vec3 axis = normalize(vec3(0.2, 0.0, 0.98));
    mat3 sway = spin(vec3(1, 0, 0), 0.30 * sin(TAU * x)) * spin(vec3(0, 1, 0), 0.22 * sin(2.0 * TAU * x));
    g_shell = spin(axis, a) * sway * SHELL0;
    g_blade = spin(axis, a + 0.10 * sin(TAU * x)) * transpose(sway) * BLADE0;
    g_core = spin(normalize(vec3(0.96, 0.02, -0.28)), TAU * x) * CORE0;
    g_push = u_open + 0.075 * u_kick * exp(-u_kick_t * 9.0) * smoothstep(0.0, 0.025, u_kick_t) + 0.55 * burst;
    g_size = 0.3497 * (0.96 + 0.10 * u_low);
    g_back = 1.5 + 3.5 * u_level + 34.0 * exp(-u_snare_t * 10.0);
    g_hat = 0.55 * exp(-u_hat_t * 22.0);
}

void mainImage(out vec4 o_, in vec2 at) {
    vec2 half_ = iResolution.xy * 0.5; float unit = min(half_.x, half_.y * 0.8) * u_zoom;              // the picture is 4 wide by 5 high, and goes on beyond
    int n = int(clamp(u_fine, 1.0, 4.0)); vec3 sum = vec3(0);
    for (int i = 0; i < n * n; i++) {
        vec2 s = (vec2(i % n, i / n) + 0.5) / float(n); float j = fract(float(i) * 0.618034 + 0.31) - 0.5, late = fract(float(i) * 0.754878 + 0.5) - 0.5;
        if (n > 1 || i == 0) pose(u_bar + (n > 1 ? u_shutter * late : 0.0));                                    // each look a moment later: what moves fast is blurred, as on film
        vec2 p = (floor(at) + s - half_) / unit * (1.0 / (2.0 * LENS));
        vec3 c = look(vec3(0, 0, FAR), normalize(vec3(p * 1.0, -1.0) * vec3(1, 1, 1)), n == 1 ? 0.0 : j);
        c = c / (1.0 + 0.42 * max(c.r, max(c.g, c.b))) * 1.15;                                           // a lamp seen in the glass is white, not burnt
        sum += pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
    }
    o_ = vec4(sum / float(n * n), 1.0);
}
