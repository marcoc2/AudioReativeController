// title: Metaballs (a lava of notes)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: every sounding pitch class is a drop of a thick, glowing liquid, so a chord is a sculpture of drops.
//        The twelve drops sit on a ring in circle-of-fifths order, so related notes (a fifth,
//        a fourth) are neighbours and melt into one mass while distant ones (a tritone, a minor
//        second) stay apart or hang on a thin neck. A note's envelope (adsr:) makes its drop
//        rise into the ring and swell; when the note is let go the drop shrinks and drips away,
//        so voice leading is liquid running from one place to the next. The camera keeps
//        orbiting and turns to face the chord's root:
//          u_n0 .. u_n11    0..1: the envelope of each pitch class (C = u_n0), its drop's size
//          u_tension        0..1: the chord's tension thins the liquid (drops hardly join)
//          u_mode           0 minor .. 1 major: dark iridescent oil in minor, clear coloured glass in major
//          u_fifths         the chord's root, in fifths from the key's tonic (chord: fifths, glided)
//          u_key            the key's tonic, 0..11 (C = 0): with u_fifths, which drop the camera faces
//          u_squeeze        0 -> 1 before each kick (before:): the drops draw in
//          u_kick           pulse 1 -> 0 (hits:): they swell and merge at once, a ripple runs over them
//          u_snare          pulse 1 -> 0 (hits:): droplets break off the mass and fall back
//          u_seed           0..1, new on each snare (random_on:): where those droplets fly
//          u_orbit          radians added to the camera's sway (rate: to drive it)
//          u_video          0..1: with channel0: frame, the clip is the backdrop, seen through the glass

#include "fly.glsl"
uniform float u_n0 = 0.0, u_n1 = 0.0, u_n2 = 0.0, u_n3 = 0.0, u_n4 = 0.0, u_n5 = 0.0;
uniform float u_n6 = 0.0, u_n7 = 0.0, u_n8 = 0.0, u_n9 = 0.0, u_n10 = 0.0, u_n11 = 0.0;
uniform float u_tension = 0.0;
uniform float u_mode = 1.0;
uniform float u_fifths = 0.0;
uniform float u_key = 0.0;
uniform float u_squeeze = 0.0;
uniform float u_kick = 0.0;
uniform float u_snare = 0.0;
uniform float u_seed = 0.0;
uniform float u_orbit = 0.0;
uniform float u_video = 0.0;

const float TAU = 6.28318530718;
const int NB = 12;          // one drop per pitch class
const int ND = 4;           // droplets thrown off by the snare
const int N = NB + ND;
const float RING = 1.1;     // radius of the ring of drops
const float SUPPORT = 1.45; // a full drop's reach (its kernel is 0 beyond it)

// jewel colours round the circle of fifths (C, G, D, A, E, B, F#, C#, G#, D#, A#, F), as in marbles_arc
const vec3 FIFTHS[12] = vec3[12](
    vec3(1.00, 0.10, 0.16), vec3(1.00, 0.36, 0.04), vec3(1.00, 0.66, 0.06), vec3(0.62, 1.00, 0.10),
    vec3(0.08, 1.00, 0.42), vec3(0.02, 0.92, 0.92), vec3(0.06, 0.56, 1.00), vec3(0.16, 0.26, 1.00),
    vec3(0.46, 0.14, 1.00), vec3(0.78, 0.10, 1.00), vec3(1.00, 0.08, 0.78), vec3(1.00, 0.10, 0.44));

vec4 drop[N];               // centre, reach (0: no drop)
vec3 tint[N];
vec3 centre;                // where the mass is, weighted by the drops
float level;                // how much is sounding, 0..
float thresh;               // the iso-level of the surface

float hash(float n) { return fract(sin(n * 127.1 + 11.3) * 43758.5453); }

void build() {
    float n[12] = float[12](u_n0, u_n1, u_n2, u_n3, u_n4, u_n5, u_n6, u_n7, u_n8, u_n9, u_n10, u_n11);
    float t = iTime;
    float swell = (1.0 - 0.12 * clamp(u_squeeze, 0.0, 1.0)) * (1.0 + 0.18 * clamp(u_kick, 0.0, 1.0));
    centre = vec3(0.0);
    level = 0.0;
    float wsum = 0.0;
    for (int i = 0; i < NB; i++) {
        float l = clamp(n[i], 0.0, 1.0);
        float k = float((i * 7) % 12);                       // its place round the circle of fifths
        float a = k / 12.0 * TAU + 0.07 * sin(0.7 * t + 1.3 * k);
        float y = 0.22 * sin(0.5 * t + 1.7 * k)              // the liquid breathes
                - 0.75 * (1.0 - l);                          // rising in, dripping away
        vec3 c = vec3(RING * cos(a), y, RING * sin(a));
        float s = l > 0.01 ? SUPPORT * (0.35 + 0.65 * l) * swell : 0.0;
        drop[i] = vec4(c, s);
        tint[i] = FIFTHS[int(k)];
        centre += l * c;
        wsum += l;
    }
    level = wsum;
    centre = wsum > 1e-3 ? centre / wsum : vec3(0.0);

    // the snare's droplets: out of the mass, up and back down, shrinking
    float sn = clamp(u_snare, 0.0, 1.0);
    float fly = 1.0 - sn;
    vec3 mix_ = vec3(0.0);
    for (int i = 0; i < NB; i++) mix_ += clamp(n[i], 0.0, 1.0) * tint[i];
    mix_ = wsum > 1e-3 ? mix_ / wsum : vec3(1.0);
    for (int j = 0; j < ND; j++) {
        float h = u_seed * 97.0 + float(j) * 13.7;
        float az = TAU * (hash(h) + float(j) / float(ND));
        vec3 dir = normalize(vec3(cos(az), 0.9 + 0.8 * hash(h + 3.1), sin(az)));
        vec3 c = centre + dir * 2.6 * fly + vec3(0.0, -2.6 * fly * fly, 0.0);
        float s = (sn > 0.01 && wsum > 0.05) ? 0.85 * sqrt(sn) : 0.0;
        drop[NB + j] = vec4(c, s);
        tint[NB + j] = mix_;
    }
    thresh = 0.25 + 0.55 * clamp(u_tension, 0.0, 1.0);
}

// the field (Wyvill's kernel, 0 beyond each drop's reach) and the colour it carries
float field(vec3 p, out vec3 col) {
    float f = 0.0;
    col = vec3(0.0);
    for (int i = 0; i < N; i++) {
        float s = drop[i].w;
        if (s <= 0.0) continue;
        vec3 d = p - drop[i].xyz;
        float q = dot(d, d) / (s * s);
        if (q < 1.0) { float w = (1.0 - q) * (1.0 - q) * (1.0 - q); f += w; col += w * tint[i]; }
    }
    col = f > 1e-4 ? col / f : vec3(1.0);
    // the kick: a ripple running out over the surface
    float k = clamp(u_kick, 0.0, 1.0);
    f += 0.05 * k * sin(16.0 * length(p - centre) - 26.0 * (1.0 - k));
    return f;
}

vec3 normalAt(vec3 p) {
    vec3 c;
    vec2 e = vec2(0.004, 0.0);
    return -normalize(vec3(field(p + e.xyy, c) - field(p - e.xyy, c),
                           field(p + e.yxy, c) - field(p - e.yxy, c),
                           field(p + e.yyx, c) - field(p - e.yyx, c)));
}

// how far p is from every drop's reach (a safe step outside them all)
float reach(vec3 p) {
    float d = 1e9;
    for (int i = 0; i < N; i++) if (drop[i].w > 0.0) d = min(d, length(p - drop[i].xyz) - drop[i].w);
    return d;
}

bool march(vec3 ro, vec3 rd, out float t) {
    t = 0.0;
    float prevT = 0.0;
    vec3 c;
    for (int i = 0; i < 220; i++) {
        vec3 p = ro + rd * t;
        float r = reach(p);
        if (r > 0.02) { prevT = t; t += r; }
        else {
            if (field(p, c) > thresh) {                     // crossed: home in on the surface
                float a = prevT, b = t;
                for (int k = 0; k < 7; k++) {
                    float m = 0.5 * (a + b);
                    if (field(ro + rd * m, c) > thresh) b = m; else a = m;
                }
                t = b;
                return true;
            }
            prevT = t;
            t += 0.035;
        }
        if (t > 14.0) break;
    }
    return false;
}

// a dark studio: a soft box overhead, a strip light at the side, a faint horizon
vec3 env(vec3 rd) {
    vec3 col = mix(vec3(0.010, 0.011, 0.018), vec3(0.05, 0.048, 0.06), smoothstep(-0.3, 0.9, rd.y));
    col += 0.05 * exp(-abs(rd.y) * 14.0) * vec3(0.7, 0.75, 0.9);
    vec3 a = normalize(vec3(-0.4, 0.85, 0.35));
    float da = max(dot(rd, a), 0.0);
    col += (0.6 * pow(da, 10.0) + 4.0 * pow(da, 160.0)) * vec3(1.0, 0.97, 0.92);
    vec3 b = normalize(vec3(0.8, 0.2, -0.55));
    float db = max(dot(rd, b), 0.0);
    col += (0.35 * pow(db, 8.0) + 2.0 * pow(db, 90.0)) * vec3(0.7, 0.82, 1.0);
    return col;
}

vec3 backdrop(vec3 rd, vec2 uv) {
    vec3 b = 0.3 * env(rd);                                   // the studio stays dim behind; the glass catches its lights
    if (u_video > 0.0) b = mix(b, texture(iChannel0, clamp(uv, 0.0, 1.0)).rgb, clamp(u_video, 0.0, 1.0));
    return b;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    build();
    vec2 uv = (2.0 * fragCoord - iResolution.xy) / iResolution.y;
    vec2 screen = fragCoord / iResolution.xy;

    // the camera faces the root's drop, swaying round it, never still
    float rootK = mod(u_key * 7.0 + u_fifths, 12.0);
    float az = rootK / 12.0 * TAU + 0.55 * sin(0.13 * iTime) + u_orbit;
    float el = 0.55 + 0.12 * sin(0.21 * iTime + 1.0);
    float dist = 4.8 + 0.35 * sin(0.17 * iTime);
    vec3 target = vec3(0.0, -0.45, 0.0) + 0.8 * centre;
    vec3 ro = target + dist * vec3(cos(az) * cos(el), sin(el), sin(az) * cos(el));
    if (flying()) { ro = flyEye(); target = flyTo(); uv = flyUv((2.0 * fragCoord - iResolution.xy) / min(iResolution.x, iResolution.y), 1.9); }
    vec3 fw = normalize(target - ro);
    vec3 rt = normalize(cross(fw, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(rt, fw);
    vec3 rd = normalize(fw * 1.9 + uv.x * rt + uv.y * up);

    vec3 col = backdrop(rd, screen);
    float t;
    if (march(ro, rd, t)) {
        vec3 p = ro + rd * t;
        vec3 base;
        field(p, base);
        vec3 nrm = normalAt(p);
        float ndv = clamp(dot(nrm, -rd), 0.0, 1.0);
        float fres = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
        vec3 rf = reflect(rd, nrm);
        vec3 refl = env(rf);

        // major: clear coloured glass, the backdrop bent through it
        vec3 bent = refract(rd, nrm, 1.0 / 1.45);
        vec3 seen = backdrop(bent, screen + 0.12 * nrm.xy);
        vec3 glass = seen * mix(vec3(1.0), base, 0.75) * 0.9
                   + base * (0.18 + 0.55 * pow(ndv, 1.3))          // lit from inside by its notes
                   + base * 0.5 * pow(1.0 - ndv, 3.0);              // light gathered at the rim
        glass = mix(glass, refl, fres) + refl * 0.35;

        // minor: dark oil with a thin-film shimmer in its reflection
        vec3 film = 0.5 + 0.5 * cos(TAU * (1.8 * ndv + 0.15 * iTime + vec3(0.0, 0.33, 0.67)));
        vec3 oil = base * 0.03 + refl * mix(vec3(1.0), film, 0.9) * (0.5 + 1.5 * fres)
                 + film * base * 0.25 * pow(1.0 - ndv, 2.0);

        col = mix(oil, glass, clamp(u_mode, 0.0, 1.0));
    }
    col = col / (1.0 + max(max(col.r, col.g), col.b) * 0.4);   // soft knee keeping the hue
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(0.4545)), 1.0);
}
