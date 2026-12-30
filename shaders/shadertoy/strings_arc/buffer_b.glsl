// title: Strings: the instrument
// iChannel0: buffer_a

uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_organ = 0.4;
uniform float u_crash_t = 9.0;
uniform float u_high = 0.0;

const float LONG = 1.02;                // half a string
const float DEEP = 0.34;                // from the strings down to the soundboard
const float SWING = 0.125;              // how far a loud bass string swings
const int MODES = 6;
const int GHOSTS = 14;                  // moments of a swing that make up its blur

vec3 hueOf(float h) {
    vec3 c = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return 0.02 + 0.98 * pow(c, vec3(1.4));
}
vec3 ink(float note) { return hueOf(u_hue + mod(7.0 * (floor(note + 0.5) - u_key), 12.0) / 12.0); }

// the low strings lie further apart
float yOf(float i) { float s = i / float(STRINGS - 1); return -1.12 + 2.24 * s * (1.42 - 0.42 * s); }
float iOf(float y) { float v = clamp((y + 1.12) / 2.24, -0.2, 1.0); return float(STRINGS - 1) * (1.42 - sqrt(max(1.42 * 1.42 - 1.68 * v, 0.0))) / 0.84; }
float thick(float i) { return mix(0.0100, 0.0028, pow(i / float(STRINGS - 1), 0.7)); }

// the shape of a string: each mode's share, plucked near the end or bowed
float share(int n, bool bowed, float age) {
    float f = float(n);
    return bowed ? (n % 2 == 1 ? 1.2 : -1.2) / (f * f) : 1.18 * sin(f * PI * 0.22) / (f * f) * exp(-(f - 1.0) * 1.8 * age);
}
float bump(float x) { return exp(-x * x); }
float crashOf(float i, out float age) { age = u_crash_t - 0.5 * i / float(STRINGS); return age < 0.0 ? 0.0 : 0.55 * exp(-age * 2.6); }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float half_ = 0.5 * min(iResolution.x, iResolution.y), bar = max(u_bar, 0.0);
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / half_ - vec2(0.0, flying() ? 0.0 : u_high);
    uv = flyUv(uv, 2.55);
    // the camera swings round the instrument, there and back in eight bars
    float yaw = 0.34 * sin(bar * TAU / 8.0), tilt = 0.16 + 0.20 * sin(bar * TAU / 16.0 + 1.0), far = 2.85 - 0.30 * cos(bar * TAU / 8.0);
    vec3 eye = far * vec3(sin(yaw) * cos(tilt), -sin(tilt), cos(yaw) * cos(tilt)), fwd = -normalize(eye);
    vec3 side = normalize(cross(fwd, vec3(0.05 * sin(bar * TAU / 8.0), 1.0, 0.0))), up = cross(side, fwd), ray;
    if (flying()) { eye = flyEye(); fwd = normalize(flyTo() - eye); side = normalize(cross(fwd, vec3(0.0, 1.0, 0.0))); up = cross(side, fwd); }
    ray = normalize(uv.x * side + uv.y * up + 2.55 * fwd);
    float dt = 0.0, t = -eye.z / ray.z, jolt = exp(-u_kick_t * 9.0) * sin(min(u_kick_t * 30.0, 3.0));
    vec2 p = (eye + ray * t).xy;                                                      // where the ray meets the strings
    float deep = DEEP - 0.12 * jolt;
    vec2 q = (eye + ray * (-(eye.z + deep) / ray.z)).xy;                               // and the board
    float px = t / (2.55 * half_) * 1.15, qx = px * 1.2;
    vec3 col;

    // the board: black lacquer, a rosette of three rings round the hole, a cell for each step of the bar
    float r = length(q), a = fract(0.25 - atan(q.y, q.x) / TAU), hole = 0.54 + 0.025 * jolt, cell = a * u_steps;
// round it the inlay goes on to the edge of the board, dark, and a kick runs out through it
    float ro = (r - hole - 0.32) / 0.085, kr = floor(ro), kf = fract(ro), wedge = a * (u_steps + 8.0 * max(kr, 0.0)) * 2.0, cw = qx * (u_steps + 8.0 * max(kr, 0.0)) * 2.0 / (TAU * max(r, 0.1));
    float wf = fract(wedge) + 0.0, tooth = smoothstep(-cw, cw, wf - (mod(kr, 2.0) < 0.5 ? 0.5 : kf * 0.5 + 0.25)) * smoothstep(0.0, 2.0 * cw, 1.0 - wf), line = smoothstep(0.0, 0.10, kf) * smoothstep(1.0, 0.82, kf);
    float wave = exp(-pow(abs(r - 0.5 - u_kick_t * 3.4) / 0.13, 2.0)) * exp(-u_kick_t * 2.4) * step(0.001, 9.0 - u_kick_t);
    col = vec3(0.006) + vec3(0.95, 0.97, 1.0) * tooth * line * step(0.0, ro) * (0.030 + 0.75 * wave);
    float now = fract(bar) * u_steps;
    for (int k = 0; k < 3; k++) {
        float r0 = hole + 0.035 + 0.085 * float(k), ring = smoothstep(-qx, qx, r - r0) * smoothstep(-qx, qx, r0 + 0.070 - r);
        float n = floor(cell), f = cell - n, cx = qx * u_steps / (TAU * max(r, 0.1));
        vec4 heard = texelFetch(iChannel0, ivec2(int(n), 4), 0);
        float back = mod(now - n, u_steps) / u_steps, hit = (int(heard.x + 0.5) >> k) % 2 == 1 && bar - heard.y < 1.6 ? 1.0 : 0.0;
        float check = mod(n + float(k), 2.0), gap = smoothstep(0.0, cx * 2.0 + 0.04, min(f, 1.0 - f));
        vec3 c = vec3(mix(0.06, 0.20, check));
        // inlaid op-art: each ring its own weave
        float weave = k == 0 ? step(0.5, fract(f * 4.0)) : k == 1 ? step(0.5, fract(f * 3.0 + (r - r0) * 28.0)) : mod(floor(f * 4.0) + floor((r - r0) * 57.0), 2.0);
        c *= mix(0.3, 1.0, weave);
        c = mix(c, vec3(0.95) * mix(0.25, 1.0, weave) * (0.35 + 2.2 * exp(-back * 7.0)), hit);
        col = mix(col, c * gap, ring);
    }
    float inside = smoothstep(qx, -qx, r - hole);
    // down in it the organ: a ring of light for each note of the chord, the low one deepest
    vec3 dark = vec3(0.004);
    for (int k = 0; k < 3; k++) {
        vec2 well = (eye + ray * (-(eye.z + deep + 0.95 - 0.36 * float(k)) / ray.z)).xy;
        float at = length(well) - 0.50 + 0.06 * jolt;
        dark += (u_chord > 1.0 ? ink(noteOf(u_chord, k)) : vec3(0.8)) * u_organ * (1.6 * exp(-abs(at) * 60.0) + 0.16 * exp(-abs(at) * 7.0)) * (1.0 + 0.8 * max(jolt, 0.0));
    }
    col = mix(col, dark, inside);
    col += 0.10 * exp(-abs(r - hole) / 0.006) * (0.4 + jolt);

    // what the sounding strings throw on it, and the shadow of them all
    float ends = smoothstep(LONG + 0.02, LONG - 0.02, abs(q.x)), along = cos(0.5 * PI * clamp(q.x / LONG, -1.0, 1.0));
    vec3 cast = vec3(0.0);
    for (int i = 0; i < STRINGS; i++) {
        float y = yOf(float(i)), d = q.y - y;
        if (abs(d) > 0.30) continue;
        float amp = texelFetch(iChannel0, ivec2(i, 0), 0).x + 0.8 * texelFetch(iChannel0, ivec2(i, 1), 0).x + 0.35 * texelFetch(iChannel0, ivec2(i, 2), 0).x;
        if (amp > 0.01) cast += ink(u_low + float(i)) * amp * (0.22 * exp(-d * d * 90.0) + 0.10 * exp(-d * d * 1200.0));
    }
    col += cast * along * along * (1.0 - 0.75 * inside) * ends;
    float sh = q.y + 0.03, si = floor(iOf(sh) + 0.5);
    if (si >= 0.0 && si < float(STRINGS)) col *= 1.0 - 0.5 * ends * smoothstep(thick(si) * 1.8 + qx, 0.0, abs(sh - yOf(si)));

    // the strings
    float u = (p.x + LONG) / (2.0 * LONG);
    if (u > 0.0 && u < 1.0) {
        float S[MODES];
        for (int n = 0; n < MODES; n++) S[n] = sin(float(n + 1) * PI * u);
        int mid = int(floor(iOf(p.y) + 0.5));
        float pulse = 0.030 * exp(-u_snare_t * 3.0) * (bump((u - 1.0 + u_snare_t * 3.2) / 0.026) - bump((u + 1.0 - u_snare_t * 3.2) / 0.026));
        float white = min(abs(pulse) * 30.0, 0.8);
        vec3 veil = vec3(0.0), wire = vec3(0.0);
        float solid = 0.0;
        for (int i = max(mid - 7, 0); i <= min(mid + 7, STRINGS - 1); i++) {
            float y0 = yOf(float(i)), w = thick(float(i)), d0 = p.y - y0, y = pulse, loud = 0.0, age, cr = crashOf(float(i), age);
            vec3 tint = ink(u_low + float(i));
            for (int k = 0; k < 4; k++) {
                vec4 s = k < 3 ? texelFetch(iChannel0, ivec2(i, k), 0) : vec4(cr, fract(age * 5.0), age, 0.0);
                float amp = s.x * SWING * (k == 0 ? 1.0 : k == 1 ? 0.72 : k == 2 ? 0.34 : 0.22);
                if (amp < 2e-4) continue;
                bool bowed = k == 1;
                loud = max(loud, s.x * (k == 3 ? 0.4 : 1.0));
                float A[MODES];
                for (int n = 0; n < MODES; n++) { A[n] = amp * share(n + 1, bowed, s.z) * S[n]; y += A[n] * (bowed ? sin(float(n + 1) * TAU * s.y) : cos(float(n + 1) * TAU * s.y)); }
                if (abs(d0) > amp * 1.4 + w + 3.0 * px) continue;
                // the blur: how long the string stays over this pixel in one swing
                float before = 0.0, stay = 0.0;
                for (int g = 0; g <= GHOSTS; g++) {
                    float th = (bowed ? 0.25 : 0.0) + (bowed ? 1.0 : 0.5) * float(g) / float(GHOSTS), yy = 0.0;
                    for (int n = 0; n < MODES; n++) yy += A[n] * (bowed ? sin(float(n + 1) * TAU * th) : cos(float(n + 1) * TAU * th));
                    if (g > 0) { float lo = min(before, yy) - w, hi = max(before, yy) + w; stay += max(min(hi, d0 + 0.5 * px) - max(lo, d0 - 0.5 * px), 0.0) / px * (2.0 * w) / (hi - lo); }
                    before = yy;
                }
                stay /= float(GHOSTS);
                veil += (k == 3 ? vec3(0.9) : tint) * stay * (k == 2 ? 2.2 : k == 1 ? 3.0 : k == 3 ? 1.2 : 2.4) * (1.0 - exp(-s.x * 7.0));   // nearly still: no light left in it
            }
            // the wire itself, a round bar of metal; the low ones are wound
            float d = d0 - y, cover = clamp((w - abs(d)) / px + 0.5, 0.0, 1.0) * min(1.0, 2.0 * w / px);
            float over_ = d / w, nz = sqrt(max(1.0 - over_ * over_, 0.0)), lamp = pow(max(0.75 * over_ + 0.66 * nz, 0.0), 14.0), rim = pow(max(-0.8 * over_ + 0.6 * nz, 0.0), 20.0);
            float wound = i < 20 ? 0.55 + 0.45 * smoothstep(0.25, 0.75, abs(fract(p.x * 62.0 + over_ * 0.35) * 2.0 - 1.0)) : 1.0;
            float shine = 0.35 + 0.65 * pow(0.5 + 0.5 * cos(p.x * 2.2 - yaw * 5.0 + float(i) * 0.06), 3.0);
            float tonic = mod(u_low + float(i) - u_key, 12.0) < 0.5 ? 1.5 : 1.0;
            vec3 steel = vec3(0.050, 0.052, 0.058) + (vec3(0.62, 0.65, 0.70) * lamp + 0.16 * rim) * wound * shine * tonic;
            float hot = clamp(loud * 1.6, 0.0, 1.0);
            vec3 c = mix(steel, mix(tint * 1.6, vec3(1.7), 0.55 * smoothstep(0.55, 0.0, abs(over_))), hot) + 1.6 * white;
            wire = mix(wire, c, cover); solid = max(solid, cover);
        }
        col = mix(col, wire, solid) + veil * (1.0 - 0.6 * solid);
    }
    // the bridges, and a pin for each string that lights with it
    float bx = abs(p.x) - LONG - 0.022, bridge = smoothstep(px, -px, abs(bx) - 0.030) * smoothstep(px, -px, abs(p.y) - 1.17);
    if (bridge > 0.0) {
        float i = clamp(floor(iOf(p.y) + 0.5), 0.0, float(STRINGS - 1)), amp = max(texelFetch(iChannel0, ivec2(int(i), 0), 0).x, max(texelFetch(iChannel0, ivec2(int(i), 1), 0).x, texelFetch(iChannel0, ivec2(int(i), 2), 0).x));
        float pin = smoothstep(px, -px, length(vec2(bx, p.y - yOf(i))) - 0.011);
        vec3 c = vec3(0.022) + 0.10 * smoothstep(0.024, 0.030, abs(bx));
        c = mix(c, mix(vec3(0.75), ink(u_low + i) * 2.4, smoothstep(0.02, 0.35, amp)), pin);
        col = mix(col, c, bridge);
    }
    fragColor = vec4(max(col, 0.0), 1.0);
}
