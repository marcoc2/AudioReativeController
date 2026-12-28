// title: Painting flight (a camera flying into a painting, by the painting's own depth)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: frame
// iChannel1: none
// iChannel2: none
// notes: a still painting turned into a place: its depth map (white near, black far) raises
//        it into a relief, and a camera flies over it, so the near things pass the far ones
//        as they would through a window. The camera goes through three poses between u_start
//        and u_end (song seconds): where it looks on the painting (x across, y up, 0..1) and
//        how much of the painting's height it takes in (u_*s, 1 = all of it); it leans a
//        little behind its own way, looking ahead. The painting comes in over the picture
//        below (iChannel0) from its far end toward the viewer, the far things first, along a
//        brushed edge of light: the new place born from the horizon (u_reveal seconds).
//        Three parts of a song move three different things, so each can be told apart:
//          movement  a pluck (u_p0, u_p1) makes the near things leap toward the viewer and
//                    tremble as a string would, the camera dipping in a little with it, and
//                    the guitar's level is a wind through them
//          light     each note (u_w0..u_w7) sends a ring of light from the near things into the
//                    far ones and lets out a handful of fireflies that rise and go out
//          colour    while the strings play (u_swell) the picture comes into full, warm colour,
//                    its brights bloom and the distance hazes; without them it stays pale
//          iChannel1  the painting; iChannel2 its depth map, the same size (white near)
//          u_start, u_end   the flight, in song seconds (the reveal starts at u_start)
//          u_reveal   seconds the painting takes to come in over the picture below (0: at once)
//          u_fade     seconds before u_end of a fade to black (0: none)
//          u_ax, u_ay, u_as / u_bx, u_by, u_bs / u_cx, u_cy, u_cs   the three poses: the view's
//                     centre on the painting (x, y: 0..1, y up) and its size (share of the
//                     painting's height); the way passes through the middle one halfway
//          u_relief   how far the nearest things stand out of the painting (painting heights)
//          u_lean     how far the camera trails behind its own way, in view heights (0: square
//                     on to the painting; 0.12 looks ahead ~7 degrees)
//          u_ease     0 a steady flight, 1 slowing into the start and the end
//          u_wind     0..1, the wind in the near things (a level: the guitar's)
//          u_p0, u_p1 seconds since the two latest plucks: the near things leap and tremble
//          u_throb    how far a pluck raises the relief (1: the near things twice as far out)
//          u_shake    how hard a pluck makes the near things tremble (0: not at all)
//          u_dip      how far a pluck dips the camera in (share of its height)
//          u_swell    0..1: full colour, the relief grows by half of it, the distance warms
//          u_pale     the colour without u_swell (1: the painting's own, 0: grey and cool)
//          u_w0..u_w7 seconds since the eight latest notes: rings of light and fireflies
//          u_ring     how bright the rings of light are (0: none)
//          u_motes    how bright the fireflies are (0: none)
//          u_hue      the hue (0..1) mixed into the light and the reveal's edge
uniform float u_start = 0.0;
uniform float u_end = 10.0;
uniform float u_reveal = 2.0;
uniform float u_fade = 0.0;
uniform float u_ax = 0.5;
uniform float u_ay = 0.5;
uniform float u_as = 0.6;
uniform float u_bx = 0.5;
uniform float u_by = 0.5;
uniform float u_bs = 0.5;
uniform float u_cx = 0.5;
uniform float u_cy = 0.5;
uniform float u_cs = 0.6;
uniform float u_relief = 0.2;
uniform float u_lean = 0.12;
uniform float u_ease = 0.6;
uniform float u_wind = 0.3;
uniform float u_p0 = 1000.0;
uniform float u_p1 = 1000.0;
uniform float u_throb = 0.7;
uniform float u_shake = 1.0;
uniform float u_dip = 0.035;
uniform float u_swell = 0.0;
uniform float u_pale = 1.0;
uniform float u_w0 = 1000.0;
uniform float u_w1 = 1000.0;
uniform float u_w2 = 1000.0;
uniform float u_w3 = 1000.0;
uniform float u_w4 = 1000.0;
uniform float u_w5 = 1000.0;
uniform float u_w6 = 1000.0;
uniform float u_w7 = 1000.0;
uniform float u_ring = 1.0;
uniform float u_motes = 1.0;
uniform float u_hue = 0.1;

const float FOCAL = 1.25;          // ~44 degrees across the frame's height
const int STEPS = 96;
const float RING_TIME = 2.4;       // seconds a ring of light takes from the nearest to the farthest
const float RING_WIDTH = 0.08;
const int MOTES = 14;              // fireflies a note lets out
const float MOTE_LIFE = 3.2;       // seconds one lasts
const float MOTE_SIZE = 0.007;     // its size, in view heights

float aspect() { return iChannelResolution[1].y > 0.0 ? iChannelResolution[1].x / iChannelResolution[1].y : 0.5625; }

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}

float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 4; i++) { v += a * noise(p); p = p * 2.03 + 11.7; a *= 0.5; }
    return v;
}

// the painting's own coordinates (0..1, y up) of a point on it, mirrored past its edges
vec2 onPainting(vec2 xy) {
    vec2 uv = vec2(xy.x / aspect(), xy.y);
    return 1.0 - abs(1.0 - mod(uv, 2.0));
}

// a pluck: up at once, gone in about a third of a second
float pluck(float w) { return w < 0.0 ? 0.0 : smoothstep(0.0, 0.05, w) * exp(-w * 4.5); }

// the tremble a pluck leaves in the near things: a few wobbles dying out
float wobble(float w) { return w < 0.0 ? 0.0 : sin(w * 28.0) * exp(-w * 6.0); }

// the wind and the plucks' tremble: the near things move, the far ones stay
vec2 sway(vec2 uv) {
    float near = smoothstep(0.35, 1.0, textureLod(iChannel2, uv, 2.0).r);
    float t = iTime;
    vec2 w = vec2(fbm(uv * 5.0 + vec2(t * 0.35, 0.0)), fbm(uv * 5.0 + vec2(3.1, t * 0.28))) - 0.5;
    float tremble = u_shake * (wobble(u_p0) + 0.5 * wobble(u_p1));
    return uv + w * near * (0.003 + 0.010 * clamp(u_wind, 0.0, 1.5) + 0.03 * tremble);
}

float depthAt(vec2 xy) { return textureLod(iChannel2, sway(onPainting(xy)), 0.0).r; }

vec3 pose(float k) {
    // a way that passes through the middle pose halfway (a quadratic through three points)
    vec3 a = vec3(u_ax, u_ay, u_as), b = vec3(u_bx, u_by, u_bs), c = vec3(u_cx, u_cy, u_cs);
    vec3 m = 2.0 * b - 0.5 * (a + c);
    return mix(mix(a, m, k), mix(m, c, k), k);
}

float along(float t) {
    float u = clamp((t - u_start) / max(1e-3, u_end - u_start), 0.0, 1.0);
    return mix(u, u * u * (3.0 - 2.0 * u), u_ease);
}

vec3 hsv(float h, float s, float v) {
    vec3 k = clamp(abs(mod(h * 6.0 + vec3(0, 4, 2), 6.0) - 3.0) - 1.0, 0.0, 1.0);
    return v * mix(vec3(1.0), k, s);
}

// the camera at a time: where it looks, how much it takes in, leaning behind its way
struct Cam { vec3 ro, fw, rt, up; vec2 look; float size; };

Cam camAt(float t) {
    float A = aspect();
    vec3 p = pose(along(t)), p2 = pose(along(t + 0.25));
    Cam c;
    c.look = vec2(p.x * A, p.y);
    c.size = p.z;
    vec2 ahead = vec2((p2.x - p.x) * A, p2.y - p.y);
    vec2 way = length(ahead) > 1e-6 ? normalize(ahead) * smoothstep(0.0, 0.004, length(ahead)) : vec2(0.0);
    c.ro = vec3(c.look - way * u_lean * p.z, p.z * FOCAL);
    c.fw = normalize(vec3(c.look, 0.0) - c.ro);
    c.rt = normalize(cross(c.fw, vec3(0.0, 1.0, 0.0)));
    c.up = cross(c.rt, c.fw);
    return c;
}

// each note lets a handful of fireflies out of the place the camera saw then: they rise
// toward the camera and up the painting, twinkling, and go out
vec3 fireflies(vec2 s, Cam c, float H, vec3 tint) {
    vec3 acc = vec3(0.0);
    vec3 gold = mix(vec3(1.0, 0.82, 0.5), tint, 0.35) * 1.6;
    float view = iResolution.x / iResolution.y;
    float w[8] = float[8](u_w0, u_w1, u_w2, u_w3, u_w4, u_w5, u_w6, u_w7);
    for (int i = 0; i < 8; i++) {
        float age = w[i];
        if (age < 0.0 || age > MOTE_LIFE) continue;
        float born = iTime - age;
        Cam b = camAt(born);
        float fade = smoothstep(0.0, 0.05, age) * pow(1.0 - age / MOTE_LIFE, 2.0);
        for (int j = 0; j < MOTES; j++) {
            float fj = float(j);
            vec2 h = vec2(hash(vec2(born * 17.31, fj)), hash(vec2(fj * 7.13, born * 3.77)));
            vec2 xy = b.look + (h - 0.5) * vec2(view, 1.0) * b.size * 0.9;
            float z0 = H * textureLod(iChannel2, onPainting(xy), 2.0).r;
            vec2 drift = vec2(sin(age * 1.3 + fj * 2.1), 1.6 + cos(age * 1.7 + fj)) * 0.02 * b.size * age;
            vec3 v = vec3(xy + drift, z0 + 0.02 + 0.035 * age * b.size) - c.ro;
            float zc = dot(v, c.fw);
            if (zc < 1e-3) continue;
            vec2 d = s - vec2(dot(v, c.rt), dot(v, c.up)) * FOCAL / zc;
            float r = MOTE_SIZE * c.size * FOCAL / zc;            // MOTE_SIZE where the painting lies
            float d2 = dot(d, d);
            float twinkle = 0.7 + 0.3 * sin(age * 8.0 + fj * 4.7);
            acc += gold * (exp(-d2 / (r * r)) + 0.22 * exp(-sqrt(d2) / (3.0 * r))) * fade * twinkle;
        }
    }
    return acc * u_motes;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 frameUV = fragCoord / iResolution.xy;
    vec3 below = texture(iChannel0, frameUV).rgb;
    float r = u_reveal > 0.0 ? clamp((iTime - u_start) / u_reveal, 0.0, 1.0) : 1.0;
    if (iTime < u_start) { fragColor = vec4(below, 1.0); return; }

    // the camera, dipping in on a pluck
    float beat = max(pluck(u_p0), pluck(u_p1)) * (0.45 + 0.55 * clamp(u_wind * 1.4, 0.0, 1.0));
    Cam c = camAt(iTime);
    c.ro += c.fw * c.ro.z * u_dip * beat;
    vec3 ro = c.ro;
    vec2 s = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    vec3 rd = normalize(c.fw * FOCAL + c.rt * s.x + c.up * s.y);

    // into the relief (raised further by a pluck and by the strings): the first point where
    // the ray goes under the raised painting
    float sw = clamp(u_swell, 0.0, 1.0);
    float H = u_relief * (1.0 + u_throb * beat + 0.5 * sw);
    float t0 = max(0.0, (ro.z - H) / -rd.z), t1 = ro.z / -rd.z;
    float dt = (t1 - t0) / float(STEPS);
    float ta = t0, tb = t1;
    for (int i = 1; i <= STEPS; i++) {
        float t = t0 + dt * float(i);
        vec3 q = ro + rd * t;
        if (q.z <= H * depthAt(q.xy)) { ta = t - dt; tb = t; break; }
    }
    for (int i = 0; i < 7; i++) {
        float t = 0.5 * (ta + tb);
        vec3 q = ro + rd * t;
        if (q.z <= H * depthAt(q.xy)) tb = t; else ta = t;
    }
    vec3 hit = ro + rd * tb;
    vec2 uv = sway(onPainting(hit.xy));
    vec3 col = textureLod(iChannel1, uv, 0.0).rgb;
    float d = textureLod(iChannel2, uv, 0.0).r;

    // the strings: pale and cool without them; with them full warm colour, the brights
    // blooming and a warm haze in the distance
    vec3 warm = vec3(1.0, 0.86, 0.66);
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(col, vec3(lum) * vec3(0.93, 0.98, 1.07), (1.0 - u_pale) * (1.0 - sw));
    col = max(mix(vec3(lum), col, 1.0 + 0.3 * sw), 0.0);
    col += warm * max(lum - 0.6, 0.0) * 0.35 * sw;
    col = mix(col, col * 1.08 + warm * 0.12, sw * (1.0 - d) * 0.9);

    // each note: a ring of light running from the near things into the far ones
    vec3 tint = hsv(u_hue, 0.5, 1.0);
    float light = 0.0;
    float w[8] = float[8](u_w0, u_w1, u_w2, u_w3, u_w4, u_w5, u_w6, u_w7);
    for (int i = 0; i < 8; i++) {
        if (w[i] < 0.0 || w[i] > RING_TIME * 1.3) continue;
        float front = 1.0 - w[i] / RING_TIME;
        float fade = exp(-w[i] * 0.8) * smoothstep(0.0, 0.06, w[i]);
        light += fade * exp(-pow((d - front) / RING_WIDTH, 2.0));
    }
    light = min(light, 1.4);
    vec3 glow = clamp(mix(col, tint, 0.6) * light * 0.55 * u_ring, 0.0, 1.0);   // a screen: lit, never blown out
    col = 1.0 - (1.0 - min(col, 1.0)) * (1.0 - glow);
    col += fireflies(s, c, H, tint);

    // the reveal: the far things first, along a brushed edge of light
    if (r < 1.0) {
        float e = r * r * (3.0 - 2.0 * r);
        float th = mix(-0.2, 1.2, e);
        float brush = (fbm(frameUV * vec2(4.0, 7.0) + 2.0) - 0.5) * 0.22;
        float x = d + brush;
        float m = 1.0 - smoothstep(th - 0.05, th + 0.05, x);
        float edge = exp(-pow((x - th) / 0.045, 2.0)) * sin(3.14159 * e);
        col = mix(below, col, m) + (warm * 0.7 + tint * 0.3) * edge * 0.45;
    }
    if (u_fade > 0.0)
        col *= 1.0 - smoothstep(u_end - u_fade, u_end, iTime);
    col += (hash(fragCoord + fract(iTime) * 91.0) - 0.5) / 255.0;
    fragColor = vec4(col, 1.0);
}
