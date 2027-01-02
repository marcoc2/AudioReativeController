// title: Layer dive: the layers, seen from above
// iChannel0: buffer_a
// iChannel1: buffer_b

uniform float u_key = 0.0;
uniform float u_span = 0.06;
uniform float u_level = 0.5;
uniform float u_play = 0.4;
uniform float u_kick_t = 99.0;
uniform float u_kick = 1.0;
uniform float u_snare_t = 99.0;
uniform float u_hat_t = 99.0;
uniform float u_crash_t = 99.0;
uniform float u_steep = 1.0;
uniform float u_sway = 1.0;
uniform float u_fine = 2.0;

const float EYE = 3.4;                                                // how high above the ground we are
const float TOP = 0.60;                                               // no wall is further than this from its pit

float gFlow, gSide, gStep;                                            // colours risen so far; short side in points; a layer's height

vec2 ground(vec2 p) { return textureLod(iChannel1, p * gSide / ROOM / iResolution.xy + 0.5, 0.0).xy; }

// The layer at this distance from the pit, and how far across it: red is the widest, then blue and green.
float layer(float far) {
    float c = far * u_rings - gFlow, turn = floor(c), f = c - turn;
    return 3.0 * turn + (f < 0.40 ? f / 0.40 : f < 0.70 ? 1.0 + (f - 0.40) / 0.30 : 2.0 + (f - 0.70) / 0.30);
}
float at(vec2 p) { return layer(ground(p).x); }
float height(float k) { return (k + 3.0 * gFlow) * gStep; }           // of the top of layer k: it rises as the colours do

vec3 turned(vec3 c, float a) {                                        // the colour, its hue turned, its grey kept
    vec3 k = vec3(0.57735);
    return max(c * cos(a) + cross(k, c) * sin(a) + k * dot(k, c) * (1.0 - cos(a)), 0.0);
}
float fifths(float chord) {                                           // the chord's root, in fifths from the key, -5..6
    return mod(mod((mod(floor(chord), 128.0) - u_key) * 7.0, 12.0) + 5.0, 12.0) - 5.0;
}
vec4 moment(float bar) {
    float n = clamp(floor(bar * SLOTS), 0.0, floor(u_bar * SLOTS) - 1.0);
    int i = int(mod(n, float(KEPT)));
    vec4 m = texelFetch(iChannel0, ivec2(i % WIDE, i / WIDE), 0);
    return m.w == n ? m : vec4(u_chord, u_low, 0.0, 0.0);
}
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

vec3 shade(vec3 ro, vec3 rd) {
    float k = floor(layer(TOP)), t = (ro.z - height(k)) / -rd.z, before = t, l = 0.0, wall = 0.0;
    for (int i = 0; i < 110; i++) {                                   // down from one layer's top to the next
        float to = (ro.z - height(k)) / -rd.z;
        l = at((ro + rd * to).xy);
        if (l >= k + 1.0) {                                           // went into the side of the layer above
            float a = before, b = to;
            for (int j = 0; j < 7; j++) { float m = 0.5 * (a + b); if (at((ro + rd * m).xy) >= k + 1.0) b = m; else a = m; }
            t = b; wall = 1.0; k += 1.0; break;
        }
        t = to; before = to;
        if (l >= k) break;
        k -= 1.0;
    }
    vec3 p = ro + rd * t;
    vec2 here = ground(p.xy);
    float e = 1.5 * ROOM / gSide;
    vec2 g = vec2(ground(p.xy + vec2(e, 0)).x - ground(p.xy - vec2(e, 0)).x, ground(p.xy + vec2(0, e)).x - ground(p.xy - vec2(0, e)).x);
    vec2 up = g / max(length(g), 1e-5);
    float across = wall > 0.5 ? 0.0 : clamp(l - k, 0.0, 1.0);         // 0 at the lip, 1 at the foot of the next layer up

    // the layer came out of its pit this many bars ago, and wears the chord of then
    float ago = max(here.x - here.y, 0.0) / (FLOW / u_rings + (here.y > 0.0 ? SINK : 0.0)) / max(u_speed, 0.05);
    vec4 m = moment(u_bar - ago);
    int which = int(mod(k, 3.0));
    vec3 paint = which == 0 ? vec3(1.0, 0.045, 0.055) : which == 1 ? vec3(0.045, 0.030, 0.85) : vec3(0.075, 0.86, 0.060);
    paint = turned(paint, fifths(m.x) / 6.0 * 0.5 * TAU * u_span);
    if (u_crash_t < 90.0) paint = mix(paint, vec3(dot(paint, vec3(0.3)) * 0.7 + 0.03), smoothstep(-0.03, 0.03, here.x - here.y - u_crash_t * 0.28));

    vec3 sun = normalize(vec3(-0.52, 0.62, 0.80));
    float lip = 1.0 - smoothstep(0.0, 0.30, across);
    vec3 n = wall > 0.5 ? vec3(-up, 0.0) : normalize(vec3(-up * lip * 0.9, 1.0));
    float lit = max(dot(n, sun), 0.0), open = 1.0;
    vec3 s = p + n * 0.0006;
    for (float j = k + 1.0; j < k + 10.0; j += 1.0) {                 // the shadow of the layers above
        float rise = height(j) - s.z;
        open = min(open, 1.0 - smoothstep(-0.2, 0.25 + 0.15 * (j - k), at((s + sun * rise / sun.z).xy) - j));
        if (open < 0.01) break;
    }
    float foot = wall > 0.5 ? 0.16 : mix(1.0, 0.035, smoothstep(0.12, 0.80, across));
    float beat = u_kick * exp(-max(u_kick_t, 0.0) * 6.0);
    vec3 col = paint * foot * (0.30 + 1.30 * lit * (0.15 + 0.85 * open)) * (0.95 + 0.6 * u_level + 0.55 * beat);
    float edge = wall > 0.5 ? 0.0 : lip * (0.3 + 0.7 * open);
    col += (paint * 0.45 + 0.03) * edge * (0.25 + 0.8 * u_play);
    if (which == int(mod(floor(u_bar * 4.0), 3.0))) col += (paint * 0.7 + 0.05) * exp(-max(u_snare_t, 0.0) * 7.0) * foot;
    col += edge * step(0.86, hash(floor(p.xy * u_rings * 0.8) + k)) * 1.2 * exp(-max(u_hat_t, 0.0) * 14.0);
    return col * mix(0.60, 1.10, smoothstep(0.0, 0.30, here.x));      // the pits are a little darker
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    gFlow = u_bar * u_speed * FLOW;
    gSide = min(iResolution.x, iResolution.y);
    gStep = 0.80 * u_steep / (3.0 * u_rings);
    vec2 lean = 0.09 * u_sway * vec2(sin(TAU * u_bar / 16.0), cos(TAU * u_bar / 12.0));
    vec3 ro = vec3(lean * EYE, EYE);
    int n = int(clamp(u_fine, 1.0, 4.0));
    vec3 col = vec3(0.0);
    for (int i = 0; i < n * n; i++) {
        vec2 uv = (fragCoord + (vec2(i % n, i / n) + 0.5) / float(n) - 0.5 - 0.5 * iResolution.xy) / gSide;
        vec3 rd = normalize(vec3(uv, 0.20) - ro);                     // the ground is in its place at half its height
        col += sqrt(min(shade(ro, rd), 4.0));
    }
    fragColor = vec4(col / float(n * n), 1.0);
}
