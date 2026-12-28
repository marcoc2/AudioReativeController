// title: Blacklight cover (a still picture under a blacklight, behind a guitar's strings)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// iChannel1: none
// iChannel2: none
// iChannel3: none
// notes: a record's cover turned into a place, for a band: its depth map (white near, black
//        far) raises it into a relief a camera moves over (three poses between u_start and
//        u_end, as in painting_flight_arc), its brightest, most saturated paint is neon that
//        glows by itself under a blacklight, and six strings are strung across in front of it.
//        Each part of the band has its own thing, so each can be told apart:
//          the kick    the figure jumps out: the relief swells and the camera dips in
//          the snare   the neon paint flares, haloes around every spot of it, and the colours
//                      of the picture are pulled apart for an instant
//          the ride    glitter: a new handful of sparks on the figure at every stroke
//          the crash   the blacklight flashes over everything
//          the guitar  the strings: still and dim while it is silent; they light up and wave,
//                      blurred by their own movement, as loud as it strums
//        With the light down (u_light_a, u_light_b) only the neon paint and the strings show.
//        A view wider than the picture is not left empty: past its edges the picture goes on
//        as its own reflection, blurred and dimmer. Its title, lifted off it
//        (tools/lift_lettering.py), stays pinned in a corner of the frame.
//          iChannel1  the picture; iChannel2 its depth map, the same size (white near)
//          iChannel3  the title, on a transparent ground (none: no title)
//          u_start, u_end   the camera's move, in song seconds
//          u_ax, u_ay, u_as / u_bx, u_by, u_bs / u_cx, u_cy, u_cs   the three poses: the view's
//                     centre on the picture (x, y: 0..1, y up) and its size (share of the
//                     picture's height); the way passes through the middle one halfway
//          u_relief   how far the nearest things stand out of the picture (picture heights)
//          u_lean     how far the camera trails behind its own way, in view heights
//          u_ease     0 a steady move, 1 slowing into the start and the end
//          u_light_a, u_light_b   the room's light at u_start and at u_end (0 dark: the neon
//                     alone, 1 the picture as it is)
//          u_fade     seconds before u_end of a fade to black (0: none)
//          u_cut      the depth above which a thing is the figure (the glitter falls on it)
//          u_key      how bright and saturated paint must be to be neon (max x saturation)
//          u_k0, u_k1 seconds since the two latest kicks; u_punch how far one swells the
//                     relief (1: twice as far out), u_dip how far it dips the camera in
//          u_s0, u_s1 seconds since the two latest snares; u_flare the neon's flare, u_split
//                     how far the colours are pulled apart
//          u_r0, u_r1 seconds since the two latest ride strokes; u_glitter the sparks' brightness
//          u_flash    0..1, the crash: the blacklight over everything
//          u_strum    0..1, the guitar's level: the strings' light and movement
//          u_strings  the strings' brightness (0: none); u_wave how far they move
//          u_blur     how blurred the reflection past the picture's edges is (mip levels)
//          u_dim      its brightness (1: as the picture)
//          u_title    the title's opacity (0: none); u_title_w its width (share of the frame's)
//          u_title_x, u_title_y   its corner: 0 left / bottom, 1 right / top
//          u_title_glow   the light around its letters, so that they read over anything
uniform float u_start = 0.0;
uniform float u_end = 10.0;
uniform float u_ax = 0.5;
uniform float u_ay = 0.5;
uniform float u_as = 0.6;
uniform float u_bx = 0.5;
uniform float u_by = 0.5;
uniform float u_bs = 0.6;
uniform float u_cx = 0.5;
uniform float u_cy = 0.5;
uniform float u_cs = 0.6;
uniform float u_relief = 0.14;
uniform float u_lean = 0.1;
uniform float u_ease = 0.5;
uniform float u_light_a = 1.0;
uniform float u_light_b = 1.0;
uniform float u_fade = 0.0;
uniform float u_cut = 0.42;
uniform float u_key = 0.62;
uniform float u_k0 = 1000.0;
uniform float u_k1 = 1000.0;
uniform float u_punch = 0.7;
uniform float u_dip = 0.06;
uniform float u_s0 = 1000.0;
uniform float u_s1 = 1000.0;
uniform float u_flare = 1.0;
uniform float u_split = 1.0;
uniform float u_r0 = 1000.0;
uniform float u_r1 = 1000.0;
uniform float u_glitter = 1.0;
uniform float u_flash = 0.0;
uniform float u_strum = 0.0;
uniform float u_strings = 1.0;
uniform float u_wave = 1.0;
uniform float u_blur = 5.0;
uniform float u_dim = 0.7;
uniform float u_title = 1.0;
uniform float u_title_w = 0.5;
uniform float u_title_x = 0.0;
uniform float u_title_y = 0.0;
uniform float u_title_glow = 1.0;

const float FOCAL = 1.25;          // ~44 degrees across the frame's height
const int STEPS = 96;
const float PI = 3.14159265;
const int STRINGS = 6;
const float STRING_Z = 1.7;        // how far in front of the picture they are strung (reliefs)
const float STRING_GAP = 0.115;    // between two strings (picture heights)
const float STRING_SLOPE = -0.16;  // they run a little downhill
const int HALO_TAPS = 20;
const float SPARK_CELLS = 15.0;    // glitter cells across a view's height
const float SPARK_SHARE = 0.13;    // of them lit by a stroke
const float SPARK_LIFE = 0.55;     // seconds a spark lasts

float aspect() { return iChannelResolution[1].y > 0.0 ? iChannelResolution[1].x / iChannelResolution[1].y : 1.0; }

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

// the picture's own coordinates (0..1, y up) of a point of its plane
vec2 onPicture(vec2 xy) { return vec2(xy.x / aspect(), xy.y); }

// past its edges the picture goes on as its own reflection (kept off the very edge, where a
// repeating texture would bleed the opposite one in)
vec2 mirrored(vec2 uv) { return clamp(1.0 - abs(1.0 - mod(uv, 2.0)), 0.002, 0.998); }

// how far past the picture's edges a point is (0 on it), in picture heights
float past(vec2 uv) { return length(max(max(-uv, uv - 1.0), 0.0) * vec2(aspect(), 1.0)); }

float depthAt(vec2 xy) {
    vec2 uv = onPicture(xy);
    return textureLod(iChannel2, mirrored(uv), 4.0 * smoothstep(0.0, 0.08, past(uv))).r;
}

// the picture blurred by `lod` mip levels, a few taps around so that the level's squares do
// not show
vec3 soft(vec2 uv, float lod) {
    if (lod < 0.5) return textureLod(iChannel1, uv, lod).rgb;
    vec2 res = iChannelResolution[1].x > 0.0 ? iChannelResolution[1].xy : vec2(1024.0);
    vec2 r = exp2(lod) * 0.8 / res;
    return (2.0 * textureLod(iChannel1, uv, lod).rgb
            + textureLod(iChannel1, mirrored(uv + r * vec2(1.0, 0.4)), lod).rgb
            + textureLod(iChannel1, mirrored(uv + r * vec2(-0.4, 1.0)), lod).rgb
            + textureLod(iChannel1, mirrored(uv - r * vec2(1.0, 0.4)), lod).rgb
            + textureLod(iChannel1, mirrored(uv - r * vec2(-0.4, 1.0)), lod).rgb) / 6.0;
}

// a hit: up at once, gone after `rate` e-foldings a second
float hit(float w, float rate) { return w < 0.0 ? 0.0 : smoothstep(0.0, 0.03, w) * exp(-w * rate); }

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

// how much of a colour is neon paint: the brightest, most saturated of the picture
float neon(vec3 c) {
    float mx = max(c.r, max(c.g, c.b)), mn = min(c.r, min(c.g, c.b));
    return smoothstep(u_key, u_key + 0.12, mx - mn);
}

// the light the neon paint around a point throws: a disc of blurred taps, turned by a
// different angle at every pixel so that they show as grain and not as copies
vec3 neonHalo(vec2 uv, float radius, vec2 fragCoord) {
    vec3 acc = vec3(0.0);
    float turn = 6.2832 * fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    for (int i = 0; i < HALO_TAPS; i++) {
        float a = float(i) * 2.39996 + turn;                     // the golden angle
        float r = radius * sqrt((float(i) + 0.5) / float(HALO_TAPS));
        vec2 q = uv + vec2(cos(a), sin(a)) * r * vec2(1.0 / aspect(), 1.0);
        vec3 c = textureLod(iChannel1, mirrored(q), 3.0).rgb;
        acc += c * neon(c * 1.1) * (1.0 - 0.6 * r / radius);
    }
    return acc / float(HALO_TAPS);
}

// the ride's glitter: each stroke lights its own handful of cells on the picture, a spark
// in each, stuck to the surface
vec3 glitter(vec2 uv, float since) {
    if (since < 0.0 || since > SPARK_LIFE) return vec3(0.0);
    float stroke = floor((iTime - since) * 24.0 + 0.5);           // the same all through its life
    float cells = SPARK_CELLS / u_bs;
    vec2 g = uv * vec2(aspect(), 1.0) * cells;
    vec2 cell = floor(g);
    float pick = hash(cell + stroke * vec2(0.731, 1.933));
    if (pick > SPARK_SHARE) return vec3(0.0);
    vec2 at = 0.25 + 0.5 * vec2(hash(cell * 1.7 + stroke), hash(cell * 2.3 + 9.2 + stroke));
    vec2 d = (fract(g) - at) / SPARK_CELLS;                       // view heights (at the middle pose)
    float R = 0.0035 * (0.6 + 0.8 * pick / SPARK_SHARE);
    float r2 = dot(d, d);
    float core = exp(-r2 / (R * R));
    float arms = exp(-abs(d.x) / (R * 4.0)) * exp(-abs(d.y) / (R * 0.35))
               + exp(-abs(d.y) / (R * 4.0)) * exp(-abs(d.x) / (R * 0.35));
    float life = smoothstep(0.0, 0.03, since) * pow(1.0 - since / SPARK_LIFE, 1.5);
    vec3 tint = mix(vec3(1.0, 0.97, 0.7), vec3(0.75, 1.0, 0.95), hash(cell + 4.4));
    return tint * (core * 1.6 + arms * 0.8) * life;
}

// the six strings, strung across a plane in front of the picture: p is the point of it the
// ray goes through, px a pixel's size there
vec3 strings(vec2 p, float px, float strum, float reach) {
    const vec3 PAINT[3] = vec3[3](vec3(1.0, 0.93, 0.22), vec3(0.42, 1.0, 0.36), vec3(1.0, 0.3, 0.55));
    float x = p.x / aspect();
    vec3 acc = vec3(0.0);
    for (int i = 0; i < STRINGS; i++) {
        float fi = float(i);
        float rest = 0.21 + STRING_GAP * fi + STRING_SLOPE * (x - 0.5);
        // what a camera catches of a sounding string: a wave of its own length running along
        // it, and the blur of the movement too fast to see
        float amp = 0.011 * u_wave * strum * (1.0 - 0.07 * fi) * reach;
        float waves = 2.5 + 1.6 * fi;
        float centre = amp * 0.55 * sin(2.0 * PI * (x * waves - iTime * (1.1 + 0.35 * fi)) + fi * 1.7);
        float blur = amp * 0.4 * (0.75 + 0.25 * sin(2.0 * PI * x * (waves * 0.5) + iTime * 3.0 + fi));
        float w = max(px * (1.9 - 0.2 * fi), px * 0.8);          // the low strings thicker
        float d = p.y - rest - centre;
        float still = 1.0 - smoothstep(w - px, w + px, abs(d));
        float a = max(blur, 1e-5);
        float moving = (asin(clamp((d + w) / a, -1.0, 1.0)) - asin(clamp((d - w) / a, -1.0, 1.0))) / PI;
        float line = mix(still, min(1.0, 1.5 * pow(moving, 0.75)), smoothstep(0.5 * w, 2.0 * w, blur));
        float halo = exp(-abs(d) / (w * 5.0 + a * 1.2));
        acc += PAINT[i % 3] * (line * (0.22 + 1.5 * strum) + halo * (0.03 + 0.5 * strum));
    }
    return acc * u_strings;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float kick = max(hit(u_k0, 5.0), 0.6 * hit(u_k1, 5.0));
    float snare = max(hit(u_s0, 7.0), 0.5 * hit(u_s1, 7.0));
    float strum = pow(clamp(u_strum, 0.0, 1.0), 1.8);    // its strums stand out of its ringing

    // the camera, dipping in on a kick
    Cam c = camAt(iTime);
    c.ro += c.fw * c.ro.z * u_dip * kick;
    vec3 ro = c.ro;
    vec2 s = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    vec3 rd = normalize(c.fw * FOCAL + c.rt * s.x + c.up * s.y);

    // into the relief (swollen by a kick): the first point where the ray goes under it
    float H = u_relief * (1.0 + u_punch * kick);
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
    vec3 at = ro + rd * tb;
    vec2 uv = onPicture(at.xy);
    float away = past(uv);                                       // past the picture: its reflection
    float blur = u_blur * smoothstep(0.0, 0.07, away);
    uv = mirrored(uv);
    float figure = smoothstep(u_cut - 0.08, u_cut + 0.08, textureLod(iChannel2, uv, 0.0).r)
                 * (1.0 - smoothstep(0.0, 0.01, away));

    // the picture, its colours pulled apart by a snare, away from the middle of the view
    vec2 pull = (at.xy - c.look) / c.size * 0.02 * u_split * snare * vec2(1.0 / aspect(), 1.0);
    vec3 col = blur < 0.5
        ? vec3(textureLod(iChannel1, mirrored(uv + pull), blur).r, textureLod(iChannel1, uv, blur).g,
               textureLod(iChannel1, mirrored(uv - pull), blur).b)
        : soft(uv, blur);

    // the room's light: with it down the neon paint glows alone (the paint is told from a
    // softer copy of the picture, so that its grain does not flicker in and out of it)
    float k = along(iTime);
    float light = mix(u_light_a, u_light_b, k * k);
    float n = neon(textureLod(iChannel1, uv, max(2.0, blur)).rgb * 1.04);
    vec3 halo = neonHalo(uv, 0.04 * u_bs + 0.015, fragCoord);
    col = col * mix(light, 1.0, n) + halo * (0.3 + 0.5 * (1.0 - light));

    // the snare: the neon flares
    col += (col * n * 0.9 + halo * 2.6) * snare * u_flare;
    col *= mix(1.0, u_dim, smoothstep(0.0, 0.1, away));

    // the ride: glitter on the figure
    col += (glitter(uv, u_r0) + glitter(uv, u_r1)) * figure * u_glitter * (0.35 + 0.65 * max(light, 0.3));

    // the crash: the blacklight over everything
    float flash = clamp(u_flash, 0.0, 1.0);
    col = col * (1.0 + 0.7 * flash) + vec3(0.36, 0.2, 0.95) * (0.16 * flash);

    // the guitar's strings, in front of it all
    float zs = min(u_relief * STRING_Z, ro.z * 0.8);
    float ts = (ro.z - zs) / -rd.z;
    float px = c.size / iResolution.y * (ro.z - zs) / ro.z;
    vec3 str = strings((ro + rd * ts).xy, px, strum, sqrt(c.size / 0.7));
    col = 1.0 - (1.0 - min(col, 1.0)) * (1.0 - clamp(str, 0.0, 1.0));   // a screen: lit, not blown out

    // the title, pinned in its corner: its letters over a light of their own colour
    vec2 tr = iChannelResolution[3].xy;
    if (u_title > 0.0 && tr.x > 0.0) {
        float view = iResolution.x / iResolution.y;
        vec2 size = vec2(u_title_w, u_title_w * view * tr.y / tr.x);
        vec2 margin = vec2(0.045, 0.045 * view);
        vec2 q = (fragCoord / iResolution.xy - mix(margin, 1.0 - margin - size, vec2(u_title_x, u_title_y))) / size;
        if (q.x > 0.0 && q.x < 1.0 && q.y > 0.0 && q.y < 1.0) {
            vec4 letters = texture(iChannel3, q);
            vec4 around = textureLod(iChannel3, q, 3.5);
            vec3 ink = around.a > 1e-3 ? around.rgb / max(around.a, 0.25) : vec3(0.0);
            col = mix(col, col * 0.55, around.a * u_title);
            col += ink * around.a * 0.9 * u_title_glow * u_title;
            col = mix(col, letters.rgb * 1.5, letters.a * u_title);
        }
    }

    if (u_fade > 0.0)
        col *= 1.0 - smoothstep(u_end - u_fade, u_end, iTime);
    col += (hash(fragCoord + fract(iTime) * 91.0) - 0.5) / 255.0;
    fragColor = vec4(col, 1.0);
}
