// title: Mandelbulb tunnel
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: a flight down an endless tunnel lined with Mandelbulbs: the space round the axis is
//        folded into sectors, one bulb in each, and repeated along the axis, ring after ring,
//        with a closed shell behind them. The camera flies forward; the tunnel can twist into
//        a spiral and the camera roll (written from scratch).
//          u_fly      how far down the tunnel the camera has gone, in rings (rate: to drive it: a
//                     steady flight, faster on the kick)
//          u_sectors  bulbs round each ring, 3..8 (whole numbers; a fraction is rounded)
//          u_power    the bulbs' power, 2..12 (8 the classic cauliflower; lower: smooth seeds)
//          u_twist    turns the tunnel makes per ring, -0.25..0.25 (0 straight; a spiral otherwise)
//          u_spin     the camera's roll, in turns (0..1 once round)
//          u_kick     pulse 1 -> 0: the bulbs swell and a light runs down the tunnel
//          u_hue      the colour, 0..1 round the colour wheel (harmony:)
//          u_steps    quality, 0.25..3: 1 normal, 0.5 fast (the Live preview), 2 fine

#include "fly.glsl"
uniform float u_fly = 0.0;
uniform float u_sectors = 5.0;
uniform float u_power = 8.0;
uniform float u_twist = 0.0;
uniform float u_spin = 0.0;
uniform float u_kick = 0.0;
uniform float u_hue = 0.08;
uniform float u_steps = 1.0;

const float RADIUS = 2.0;     // where the bulbs sit, from the axis
const float RING = 1.8;       // the length of one ring along the axis
const float SIZE = 0.66;      // the bulbs' scale: a bulb reaches ~1.15 at scale 1, so 0.76 stays inside its ring

vec3 hsv(float h, float s, float v) {
    vec3 k = fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0;
    return v * mix(vec3(1.0), clamp(abs(k - 3.0) - 1.0, 0.0, 1.0), s);
}

float gTrap, gShell;

float bulb(vec3 p) {
    float n = clamp(u_power + 1.5 * u_kick, 2.0, 16.0);
    vec3 z = p;
    float dr = 1.0, r = length(z), trap = 1e9;
    for (int i = 0; i < 7; i++) {
        r = length(z);
        if (r > 2.0) break;
        float theta = acos(clamp(z.z / max(r, 1e-6), -1.0, 1.0)) * n;
        float phi = atan(z.y, z.x) * n;
        dr = pow(r, n - 1.0) * n * dr + 1.0;
        z = pow(r, n) * vec3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)) + p;
        trap = min(trap, dot(z, z));
    }
    gTrap = trap;
    return 0.5 * log(max(r, 1e-6)) * r / dr;
}

float de(vec3 p) {
    float sectors = clamp(floor(u_sectors + 0.5), 3.0, 8.0);
    float slice = 6.2831853 / sectors;
    float r = length(p.xy);
    float a = atan(p.y, p.x) + 6.2831853 * u_twist * p.z / RING;   // the twist: angle grows along the axis
    float cell = floor(p.z / RING);
    a += 0.5 * slice * mod(cell, 2.0);                    // every other ring turned half a sector: a brick pattern
    a = mod(a + 0.5 * slice, slice) - 0.5 * slice;        // folded into one sector
    vec3 q = vec3(r * cos(a) - RADIUS, r * sin(a), mod(p.z, RING) - 0.5 * RING);
    vec3 b = vec3(q.y, q.z, -q.x) / SIZE;                 // the bulb's pole points at the axis
    float d = bulb(b) * SIZE * 0.6;                       // 0.6: the fold bends space, so step short
    // a step may not leave the cell: past its walls stands a neighbour's bulb this cell cannot see
    float wall = min(0.5 * RING - abs(q.z), r * sin(0.5 * slice - abs(a)));
    d = min(d, max(wall, 0.0) + 0.05);
    float shell = RADIUS + 0.35 - r;                      // a closed wall behind the bulbs
    gShell = shell < d ? 1.0 : 0.0;
    return min(d, shell);
}

vec3 normalAt(vec3 p, float e) {
    vec2 k = vec2(1.0, -1.0);
    return normalize(k.xyy * de(p + k.xyy * e) + k.yyx * de(p + k.yyx * e) +
                     k.yxy * de(p + k.yxy * e) + k.xxx * de(p + k.xxx * e));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / min(iResolution.x, iResolution.y);
    float roll = 6.2831853 * u_spin;
    uv = mat2(cos(roll), -sin(roll), sin(roll), cos(roll)) * uv;
    vec3 ro = vec3(0.25 * sin(0.4 * iTime), 0.25 * cos(0.3 * iTime), u_fly * RING);   // a gentle sway
    vec3 rd = normalize(vec3(uv, 0.9));
    if (flying()) {                                      // off the axis, and on from where u_fly has come to
        vec3 f = normalize(flyTo() - flyEye()), r = normalize(cross(vec3(0.0, 1.0, 0.0), f));
        ro = vec3(flyEye().xy, ro.z + u_eye_z);
        uv = flyUv(2.0 * uv, 1.8); rd = normalize(f * 1.8 + r * uv.x + cross(f, r) * uv.y);
    }
    float quality = clamp(u_steps, 0.25, 3.0);
    float pixel = 1.0 / (0.9 * min(iResolution.x, iResolution.y));
    int maxSteps = int(140.0 * quality);
    float t = 0.0, far = 14.0 * RING;
    bool hit = false;
    int steps = 0;
    for (int i = 0; i < 420; i++) {
        if (i >= maxSteps) break;
        float d = de(ro + rd * t);
        if (d < pixel * t / quality) { hit = true; break; }
        t += d;
        steps = i;
        if (t > far) break;
    }
    // the far end: a glow down the axis, brighter on the kick
    vec3 deep = hsv(u_hue + 0.5, 0.5, 0.25 + 0.6 * u_kick) * exp(-6.0 * length(uv));
    vec3 col = deep;
    if (hit) {
        vec3 p = ro + rd * t;
        vec3 n = normalAt(p, max(pixel * t, 1e-3));
        de(p);
        float trap = gTrap, shell = gShell;
        vec3 base = shell > 0.5                                 // the wall behind: dark, ribbed by ring
            ? hsv(u_hue + 0.5, 0.4, 0.04 + 0.03 * sin(6.2831853 * p.z / RING * 4.0))
            : hsv(u_hue + 0.2 * sqrt(trap), 0.7, 1.0);
        vec3 l = normalize(ro + vec3(0.0, 0.0, 0.6) - p);          // a headlight just ahead of the camera
        float dif = clamp(dot(n, l), 0.0, 1.0);
        float spec = pow(clamp(dot(reflect(rd, n), l), 0.0, 1.0), 24.0);
        float ao = 1.0 - float(steps) / float(maxSteps);
        float rim = pow(1.0 - abs(dot(n, rd)), 3.0);
        // the kick's light: a band that runs from the camera down the tunnel
        float band = u_kick * exp(-2.0 * abs(t - (1.0 - u_kick) * 10.0 * RING / 2.0));
        col = base * (0.04 + 0.96 * dif) * (0.2 + 0.8 * ao * ao) + 0.5 * spec * ao;
        col += rim * hsv(u_hue + 0.5, 0.5, 0.4) + band * hsv(u_hue + 0.5, 0.4, 1.2);
        col = mix(deep, col, exp(-0.05 * t * t / (RING * RING)));   // the far rings fade into the glow
    }
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(0.4545)), 1.0);
}
