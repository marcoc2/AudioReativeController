// title: Marbles (optical pinball)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: twelve glass marbles in a ring on a black mirror floor, one per pitch class (in
//        chromatic order, so a major and a minor triad are mirror-image triangles), round a
//        chrome hub. A sounding note lights its marble from inside: the light passes through
//        the glass, glints on the chrome and pools on the floor. The marbles hop and land on
//        the kick (after @uon.visuals' photons bouncing off balls):
//          u_p0, u_p1, u_p2, u_p3   MIDI pitch of the 4 voices: the class picks the marble, the octave its brightness
//          u_l0, u_l1, u_l2, u_l3   0..1: level of each voice (lights its marble, swells it and lifts it)
//          u_hop                    0 -> 1 before each kick (before:): the hop, landing on the hit
//          u_kick                   pulse 1 -> 0 (hits:): the landing flash and a ripple across the floor
//          u_root                   the chord's root, 0..11: turns the ring so its marble faces the camera
//          u_mode                   0 minor .. 1 major: smoky glass in minor, clear crystal in major
//          u_tension                0..1: chromatic dispersion in the glass (rainbow edges on tense chords)
//          u_orbit                  radians added to the camera's slow sway (rate: to drive it)
//          u_video                  0..1: with channel0: frame, the clip is the backdrop and what the marbles reflect

#include "fly.glsl"
uniform float u_p0 = 60.0, u_p1 = 64.0, u_p2 = 67.0, u_p3 = 72.0;
uniform float u_l0 = 0.0, u_l1 = 0.0, u_l2 = 0.0, u_l3 = 0.0;
uniform float u_hop = 0.0;
uniform float u_kick = 0.0;
uniform float u_root = 0.0;
uniform float u_mode = 1.0;
uniform float u_tension = 0.0;
uniform float u_orbit = 0.0;
uniform float u_video = 0.0;

const float TAU = 6.28318530718;
const int N = 13;           // the 12 marbles, then the hub
const float RING = 1.6;     // radius of the ring of marbles
const float R0 = 0.36;      // a marble's radius at rest
const float HUB = 0.62;     // the chrome hub's radius

vec4 ball[N];               // centre, radius
vec3 glow[N];               // the light inside: the note's colour times its level
vec2 gScreen;               // this pixel, 0..1, for the backdrop

// jewel colours round the circle of fifths (C, G, D, A, E, B, F#, C#, G#, D#, A#, F):
// neighbours in fifths are neighbours in colour, with no mustard or olive in between
const vec3 FIFTHS[12] = vec3[12](
    vec3(1.00, 0.10, 0.16), vec3(1.00, 0.36, 0.04), vec3(1.00, 0.66, 0.06), vec3(0.62, 1.00, 0.10),
    vec3(0.08, 1.00, 0.42), vec3(0.02, 0.92, 0.92), vec3(0.06, 0.56, 1.00), vec3(0.16, 0.26, 1.00),
    vec3(0.46, 0.14, 1.00), vec3(0.78, 0.10, 1.00), vec3(1.00, 0.08, 0.78), vec3(1.00, 0.10, 0.44));

// a pitch class's colour
vec3 note(int pc) { return FIFTHS[(pc * 7) % 12]; }

float hash(float n) { return fract(sin(n * 127.1 + 11.3) * 43758.5453); }

// place the marbles: lit by the voices, lifted by them, hopping to land on the kick
void build() {
    float mp[4] = float[4](u_p0, u_p1, u_p2, u_p3);
    float ml[4] = float[4](u_l0, u_l1, u_l2, u_l3);
    float b = clamp(u_hop, 0.0, 1.0);
    float hop = 4.0 * b * (1.0 - b);            // a ballistic arc: leaves the floor and is back on the hit
    for (int i = 0; i < 12; i++) {
        float lit = 0.0, bright = 0.0;
        for (int j = 0; j < 4; j++) {
            float lv = clamp(ml[j], 0.0, 1.5);
            if (lv <= 1e-4 || int(mod(floor(mp[j] + 0.5), 12.0)) != i) continue;
            lit = max(lit, lv);
            bright = max(bright, lv * (0.75 + 0.35 * clamp((mp[j] - 36.0) / 48.0, 0.0, 1.0)));
        }
        float an = 1.5707963 + TAU * (float(i) - u_root) / 12.0;
        float r = R0 * (1.0 + 0.18 * lit);
        float y = r + 0.32 * lit + 0.65 * (0.55 + 0.45 * hash(float(i))) * hop
                + 0.025 * sin(1.3 * iTime + 2.1 * float(i));
        ball[i] = vec4(RING * cos(an), y, RING * sin(an), r);
        glow[i] = note(i) * bright * (1.0 + 1.2 * clamp(u_kick, 0.0, 1.0));
    }
    ball[12] = vec4(0.0, HUB + 0.35 * hop, 0.0, HUB);
    glow[12] = vec3(0.0);
}

// nearest hit: a sphere's index, N for the floor, -1 for none
int trace(vec3 ro, vec3 rd, out float tHit) {
    tHit = 1e9;
    int id = -1;
    for (int i = 0; i < N; i++) {
        vec3 oc = ro - ball[i].xyz;
        float b = dot(oc, rd);
        float h = b * b - dot(oc, oc) + ball[i].w * ball[i].w;
        if (h < 0.0) continue;
        float t = -b - sqrt(h);
        if (t > 1e-3 && t < tHit) { tHit = t; id = i; }
    }
    if (rd.y < -1e-4) {
        float t = -ro.y / rd.y;
        if (t > 1e-3 && t < tHit) { tHit = t; id = N; }
    }
    return id;
}

// the studio round the scene, neutral so that the only colour is the notes': a blue-black
// room, an overhead softbox and a low ring of white strips for the glass to catch
vec3 sky(vec3 d) {
    vec3 col = mix(vec3(0.002, 0.003, 0.008), vec3(0.008, 0.010, 0.022), smoothstep(-0.1, 0.8, d.y));
    col += 3.0 * vec3(0.95, 0.97, 1.0) * smoothstep(0.90, 0.96, d.y);
    float az = atan(d.z, d.x);
    float strip = smoothstep(0.05, 0.0, abs(d.y - 0.18));
    col += 1.2 * strip * vec3(0.85, 0.9, 1.0) * smoothstep(0.2, 0.8, 0.5 + 0.5 * sin(6.0 * az + 0.3 * iTime));
    if (u_video > 0.0) {
        vec2 q = vec2(az / TAU + 0.5, clamp(0.5 + 0.5 * d.y, 0.0, 1.0));
        col = mix(col, 1.2 * texture(iChannel0, q).rgb, clamp(u_video, 0.0, 1.0) * smoothstep(-0.1, 0.1, d.y));
    }
    return col;
}

// the lit marbles seen in a mirror direction r from p: soft discs of their light
vec3 glints(vec3 p, vec3 r) {
    vec3 s = vec3(0.0);
    for (int i = 0; i < 12; i++) {
        if (dot(glow[i], glow[i]) < 1e-6) continue;
        vec3 l = ball[i].xyz - p;
        float d = length(l);
        float size = ball[i].w / d;
        s += 2.0 * glow[i] * exp(-2.0 * (1.0 - dot(r, l / d)) / (size * size));
    }
    return s;
}

// the floor at p: lit by the marbles, shadowed under them, rippled by the landing
vec3 floorLight(vec3 p, out vec3 n) {
    float r = length(p.xz);
    float front = (1.0 - clamp(u_kick, 0.0, 1.0)) * 5.0;
    float crest = exp(-6.0 * (r - front) * (r - front));
    float wave = u_kick * crest * sin(14.0 * (r - front));
    vec2 out2 = p.xz / max(r, 1e-3);
    n = normalize(vec3(-0.25 * wave * out2.x, 1.0, -0.25 * wave * out2.y));
    vec3 col = vec3(0.0);
    float ao = 1.0;
    for (int i = 0; i < N; i++) {
        vec3 c = ball[i].xyz;
        float rad = ball[i].w;
        float h = max(c.y - rad, 0.0);
        float d2 = dot(p.xz - c.xz, p.xz - c.xz);
        ao *= 1.0 - 0.75 * exp(-d2 / (rad * rad * (0.6 + 3.0 * h))) / (1.0 + 2.0 * h);
        if (i < 12 && dot(glow[i], glow[i]) > 1e-6) {
            vec3 l = c - p;
            float dd = dot(l, l);
            col += 0.55 * glow[i] * max(dot(n, l * inversesqrt(dd)), 0.0) / (0.4 + dd);
            // the bright rim round the contact point, where the glass focuses its light
            float e = sqrt(d2) - rad * (0.75 + 0.6 * h);
            col += 0.8 * glow[i] * exp(-e * e / (0.004 + 0.02 * h)) / (1.0 + 3.0 * h);
        }
    }
    col += vec3(0.008, 0.009, 0.014);
    col += 0.2 * u_kick * crest * vec3(0.8, 0.88, 1.0);
    return col * ao;
}

vec3 radiance(vec3 ro, vec3 rd, float ior) {
    vec3 col = vec3(0.0);
    vec3 thr = vec3(1.0);
    float mode = clamp(u_mode, 0.0, 1.0);
    for (int bounce = 0; bounce < 6; bounce++) {
        float t;
        int id = trace(ro, rd, t);
        if (id < 0) {
            vec3 bg = sky(rd);
            if (bounce == 0)                                    // seen straight on, the studio stays dim
                bg = mix(0.4 * bg, 0.6 * texture(iChannel0, gScreen).rgb, clamp(u_video, 0.0, 1.0));
            col += thr * bg;
            break;
        }
        vec3 p = ro + rd * t;
        if (id == N) {                                          // the black mirror floor
            vec3 n;
            vec3 lit = floorLight(p, n);
            float F = 0.04 + 0.6 * pow(1.0 - max(-dot(rd, n), 0.0), 5.0);
            col += thr * (1.0 - F) * lit;
            thr *= (F + 0.25) * exp(-0.02 * dot(p.xz, p.xz));
            rd = reflect(rd, n);
            ro = p + n * 1e-3;
            continue;
        }
        vec4 s = ball[id];
        vec3 n = (p - s.xyz) / s.w;
        float cosi = max(-dot(rd, n), 0.0);
        vec3 r = reflect(rd, n);
        if (id == N - 1) {                                      // the chrome hub
            vec3 tint = vec3(0.9, 0.92, 0.95);
            vec3 F = tint + (1.0 - tint) * pow(1.0 - cosi, 5.0);
            col += thr * F * glints(p, r);
            thr *= F;
            rd = r;
            ro = p + n * 1e-3;
            continue;
        }
        // a glass marble: the reflection, then straight through it (a sphere never traps a ray)
        float F = 0.04 + 0.96 * pow(1.0 - cosi, 5.0);
        col += thr * F * (sky(r) + glints(p, r));
        vec3 rd1 = refract(rd, n, 1.0 / ior);
        float chord = -2.0 * s.w * dot(n, rd1);
        vec3 q = p + rd1 * chord;
        float core = length(cross(s.xyz - p, rd1)) / s.w;      // 0 through the centre .. 1 at the rim
        thr *= 1.0 - F;
        col += thr * glow[id] * (0.15 * chord / s.w + 2.0 * exp(-22.0 * core * core));
        thr *= exp(-chord * mix(1.6, 0.08, mode) * vec3(1.0, 0.96, 0.88));   // smoky (blue-grey) in minor, clear in major
        vec3 n2 = (q - s.xyz) / s.w;
        vec3 rd2 = refract(rd1, -n2, ior);
        if (dot(rd2, rd2) < 1e-6) rd2 = reflect(rd1, -n2);
        rd = rd2;
        ro = q + rd2 * 2e-3;
    }
    return col;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    build();
    gScreen = fragCoord / iResolution.xy;
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;

    float phi = 1.5707963 + 0.30 * sin(0.045 * iTime) + u_orbit;
    vec3 ro = vec3(5.8 * cos(phi), 3.3, 5.8 * sin(phi));
    vec3 ww = normalize(vec3(0.0, 0.3, 0.0) - ro);
    vec2 on = uv;
    if (flying()) { ro = flyEye(); ww = normalize(flyTo() - ro); on = flyUv((2.0 * fragCoord - iResolution.xy) / min(iResolution.x, iResolution.y), 1.7); }
    vec3 uu = normalize(cross(ww, vec3(0.0, 1.0, 0.0)));
    vec3 vv = cross(uu, ww);
    vec3 rd = normalize(on.x * uu + on.y * vv + 1.7 * ww);

    // tense chords split the glass's index per channel: rainbow edges
    float tens = clamp(u_tension, 0.0, 1.0);
    vec3 col;
    if (tens < 0.02) {
        col = radiance(ro, rd, 1.5);
    } else {
        float sp = 0.07 * tens;
        col = vec3(radiance(ro, rd, 1.5 - sp).r, radiance(ro, rd, 1.5).g, radiance(ro, rd, 1.5 + sp).b);
    }

    col *= 1.0 - 0.25 * dot(uv, uv);
    // tone map the luminance only, so a lit marble keeps its hue instead of going pastel;
    // what still overflows turns white-hot, as a filament does
    float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float mapped = (lum * (2.51 * lum + 0.03)) / (lum * (2.43 * lum + 0.59) + 0.14);
    col *= mapped / max(lum, 1e-5);
    float peak = max(col.r, max(col.g, col.b));
    col = mix(col / max(peak, 1.0), vec3(1.0), clamp(0.15 * (peak - 1.6), 0.0, 0.5));
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
