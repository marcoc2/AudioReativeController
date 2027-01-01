// title: Pin tunnel: the ring and its pins
// iChannel0: buffer_a

uniform float u_key = 0.0;
uniform float u_span = 0.12;
uniform float u_turn = 4.0;
uniform float u_level = 0.5;
uniform float u_play = 0.4;
uniform float u_kick_t = 9.0;
uniform float u_kick = 1.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 99.0;
uniform float u_folds = 1.0;
uniform float u_pins = 1.0;
uniform float u_view = 0.46;
uniform float u_roll = 0.0;
uniform float u_fine = 2.0;

const float ACROSS = 120.0, ROUND = 120.0;                             // pins along the ring and round its wall
const float WIDTH = 0.74;                                             // of the tunnel, the ring's radius being 1
const float EYE = 1.22;                                               // how far from the middle of the ring we stand

float gone;                                                           // how far the wall has slid along the ring

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
vec3 hue(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }

// once round: cyan, white, orange, red, magenta, indigo, blue
vec3 wheel(float x) {
    const vec3 C[8] = vec3[8](vec3(0.18, 0.62, 0.86), vec3(0.96, 0.98, 0.95), vec3(0.98, 0.62, 0.24), vec3(0.96, 0.20, 0.07), vec3(0.86, 0.05, 0.22), vec3(0.50, 0.05, 0.62), vec3(0.16, 0.08, 0.66), vec3(0.10, 0.28, 0.86));
    x = fract(x) * 8.0; int i = int(x); float f = fract(x); return mix(C[i], C[(i + 1) % 8], f * f * (3.0 - 2.0 * f));
}
vec4 heard(float ago) {                                               // what was played ``ago`` bars ago
    float now = floor(max(u_bar, 0.0) * SLOTS), k = clamp(floor((max(u_bar, 0.0) - ago) * SLOTS), max(now - float(KEPT) + 2.0, 0.0), now);
    int x = int(mod(k, float(KEPT))); return texelFetch(iChannel0, ivec2(x % WIDE, x / WIDE), 0);
}
float shift(float chord) {                                            // near chords on the circle of fifths, near colours
    float k = mod((mod(chord, 128.0) - u_key) * 7.0, 12.0);
    return u_span * (k > 6.0 ? k - 12.0 : k) / 6.0;
}

// along the ring (0 in front of us, right is more), round the tunnel (0 away from the middle), how far from its middle line
vec3 place(vec3 p) { float r = length(p.xz); vec2 q = vec2(r - 1.0, p.y); return vec3(atan(p.x, -p.z), atan(q.y, q.x), length(q)); }
float lobes(vec3 k) { return cos(6.0 * k.y + 4.0 * k.x + 0.7 + 0.9 * sin(2.0 * k.y - k.x)); }
float ripples(vec3 k) { return cos(11.0 * (k.x - gone) + 1.3 * sin(3.0 * k.y) + 0.8 * sin(5.0 * k.y + 1.0)); }
float wall(vec3 k) { return WIDTH * (0.83 + 0.13 * u_folds * lobes(k) + 0.030 * (0.6 + 0.8 * u_play) * ripples(k)); }

float lift(vec3 k) {                                                  // how much the pins stand out here
    float a = u_snare_t / 0.55, ring = -2.6 + 5.2 * a, hit = a < 1.0 ? exp(-pow((k.x - ring) / 0.16, 2.0)) * (1.0 - a * a) : 0.0;
    return 1.0 + 0.7 * u_kick * exp(-u_kick_t / 0.12) + 1.6 * hit;
}

bool among(vec3 p, float tall, float fat, out vec3 at, out vec2 id, out float deep) {      // inside a pin? how far below its top?
    at = place(p); deep = (at.z - wall(at)) / tall;
    vec2 u = vec2(at.x - gone, at.y) / TAU * vec2(ACROSS, ROUND); id = floor(u);
    return deep > -0.02 && deep <= 1.0 && length(u - id - 0.5) < fat * (0.86 + 0.14 * deep);
}

vec3 shade(vec3 o, vec3 d) {
    float t = 0.0; vec3 k; float w, gap = 1.0;
    for (int i = 0; i < 90; i++) {                                    // up to the tops of the pins
        k = place(o + d * t); w = wall(k); gap = w - k.z;
        if (gap < 0.0008 * (1.0 + t)) break;
        t += clamp(gap * 0.55, 0.0008, 0.25);
        if (t > 5.0) return vec3(0.0);
    }
    float ago = max(k.x + 2.1, 0.0) / TAU * u_turn;           // since it came into sight, down in the first mouth
    vec4 then = heard(ago);
    float tall = 0.085 * u_pins * lift(k) * (0.72 + 0.7 * then.y), fold = lobes(k), fat = mix(0.35, 0.64, smoothstep(0.05, 0.75, fold));
    vec3 col = vec3(0.0); float got = 0.0, dt = 0.12 * TAU * WIDTH / ROUND, deep = 0.0; vec2 id = vec2(0.0); vec3 at = k;
    for (int i = 0; i < 80; i++) {                                    // and down among them
        if (among(o + d * t, tall, fat, at, id, deep)) { got = 1.0; break; }
        if (deep > 1.0) break;
        dt *= 1.02; t += dt;
    }
    if (got > 0.0 && deep > 0.0) {                                    // where exactly, between the last two steps
        float lo = t - dt, hi = t; vec3 a; vec2 b; float c;
        for (int i = 0; i < 6; i++) { float mid = 0.5 * (lo + hi); if (among(o + d * mid, tall, fat, a, b, c)) { hi = mid; at = a; id = b; deep = c; } else lo = mid; }
    }
    float s = -(at.x - gone) / TAU + shift(then.x);
    vec3 top = wheel(s), side = hue(s + at.y / TAU * -1.0 + 0.45);
    float dent = 0.5 + 0.5 * ripples(at), light = mix(0.38, 1.0, smoothstep(0.0, 0.6, dent)) * mix(1.0, 0.60, smoothstep(-0.1, 0.9, fold));
    if (got > 0.0) col = mix(top * light, mix(vec3(dot(side, vec3(0.333))), side, 0.85) * 0.80 * pow(1.0 - 0.92 * min(deep, 1.0), 1.3), smoothstep(0.02, 0.12, deep));
    else col = top * 0.05;
    if (got > 0.0 && deep < 0.05) {                                   // a hat: some of the tops glint
        float g = hash(vec2(mod(id.x, ACROSS), mod(id.y, ROUND)) + floor(u_bar * 16.0));
        col += vec3(0.9) * 0.7 * step(0.975, g) * exp(-u_hat_t / 0.06);
    }
    // a crash takes the colour; it comes back along the tunnel, out of the first mouth and into the other
    float front = -0.5 * TAU + TAU * u_crash_t / 1.4, grey = smoothstep(-0.25, 0.25, at.x - front);
    col = mix(col, vec3(dot(col, vec3(0.40, 0.40, 0.30))), grey);
    col *= mix(1.0, 0.70, smoothstep(1.2, 2.6, t));
    return col * (0.74 + 0.42 * u_level) * (1.0 + 0.30 * u_kick * exp(-u_kick_t / 0.14)) * (1.0 + 0.9 * (lift(at) - 1.0) * step(0.001, 0.55 - u_snare_t));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    gone = TAU * fract(u_bar / u_turn);
    float side = min(iResolution.x, iResolution.y), a = TAU * u_roll, n = clamp(floor(u_fine), 1.0, 4.0);
    vec3 col = vec3(0.0);
    for (float i = 0.0; i < n * n; i++) {
        vec2 p = (fragCoord + (vec2(mod(i, n), floor(i / n)) + 0.5) / n - 0.5 - 0.5 * iResolution.xy) / side;
        p = mat2(cos(a), sin(a), -sin(a), cos(a)) * p;
        col += shade(vec3(0.0, 0.0, -EYE), normalize(vec3(p, u_view)));
    }
    fragColor = vec4(col / (n * n), 1.0);
}
