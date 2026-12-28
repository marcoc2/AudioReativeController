// The volutes of this frame, a row each: x, y, half its width, how far along (0..1); the texel after the last point is its
// box. The row after them all: how far each part has grown and rolled up, following the music with a little weight.
// iChannel0: buffer_a

uniform float u_voice = 0.8;
uniform float u_note = 60.0;
uniform float u_low = 47.0;
uniform float u_bass = 0.7;
uniform float u_bass_note = 36.0;
uniform float u_bass_low = 28.0;
uniform float u_play = 0.7;
uniform float u_chord = 12848.0;
uniform float u_haze = 0.6;
uniform float u_riff = 0.0;
uniform float u_riff_note = 52.0;
uniform float u_riff_low = 40.0;
uniform float u_bar = 0.2;
uniform float u_cut = 4.0;

float noteOf(int k) {
    int v = int(u_chord + 0.5), s1 = (v / 128) % 32, s2 = (v / 4096) % 32;
    if (v <= 0 || (k > 0 && s1 == 0) || (k > 1 && s2 == 0)) return -1.0;
    return float(v % 128 + (k > 0 ? s1 : 0) + (k > 1 ? s2 : 0));
}

// 0..5 how far a part has grown (as the parts' numbers; 4 always is), 6.. how high its note is, 0..1
float target(int k) {
    if (k == WINGS) return u_haze;
    if (k == CROWN) return u_play;
    if (k == BEARD) return u_bass;
    if (k == WHISKERS) return u_voice;
    if (k == CREST) return u_riff;
    if (k == BLADES) return 1.0;
    float n = k == 6 ? (u_note - u_low) / 17.0 : k == 7 ? (u_bass_note - u_bass_low) / 17.0 : k == 8 ? (u_riff_note - u_riff_low) / 20.0
            : (max(noteOf(k - 9), noteOf(0)) - 47.0) / 20.0;             // 9, 10, 11 the chord's notes
    return clamp(n, 0.0, 1.0);
}
float state(int k) {
    float to = target(k), was = texelFetch(iChannel0, ivec2(k, ROWS), 0).x;
    if (iFrame == 0) return to;
    float tau = k < 6 ? (to > was ? 0.035 : 0.13) : 0.055;
    return mix(was, to, 1.0 - exp(-iTimeDelta / tau));
}
float grown(int part) { return part == BLADES ? 1.0 : smoothstep(0.02, 0.70, state(part)); }
float roll(float high) { return mix(1.6, 8.6, high); }                   // a high note rolls it up tight

Volute main_(int i) {
    float m = u_cut > 0.0 ? floor(u_bar / u_cut + 1e-4) : 0.0, r = hash1(m * 7.0 + float(i) + 1.0) - 0.5, q = hash1(m * 13.0 + float(i) * 3.0 + 5.0) - 0.5;
    float spread = 0.5 + 0.5 * cos(m * 2.4);                             // each mask opens differently
    if (i < 4) {                                                         // wings, behind: the organ, the whole chord in them
        float k = float(i);
        return Volute(vec2(0.30, 0.40 - 0.24 * k), 0.95 - 0.52 * k + 0.25 * r, (i < 2 ? -0.9 : 0.8) + 0.8 * q, (i < 2 ? -1.0 : 1.0) * roll(state(9 + i % 3)) * 0.8, 1.02 - 0.08 * k, 0.050, WINGS, 1.0);
    }
    if (i < 7) {                                                         // the crown: a pair for each note of the chord
        float k = float(i - 4);
        return Volute(vec2(0.07 + 0.105 * k, 0.40 - 0.035 * k), 1.48 - (0.30 + 0.14 * spread) * k + 0.12 * r, 0.55 - 0.9 * spread * (k * 0.5), -roll(state(9 + i - 4)), 0.86 - 0.07 * k, 0.062, CROWN, 0.0);
    }
    if (i < 10) {                                                        // the beard: the bass
        float k = float(i - 7);
        return Volute(vec2(0.05 + 0.095 * k, -0.52 + 0.075 * k), -1.50 + 0.36 * k + 0.12 * r, 0.35 + 0.5 * q, roll(state(7)) * (i == 8 ? 0.8 : 1.0), 0.62 - 0.05 * k, 0.056, BEARD, 0.0);
    }
    if (i < 13) {                                                        // the whiskers: the voice
        float k = float(i - 10);
        return Volute(vec2(0.13 + 0.05 * k, -0.27 + 0.075 * k), -0.42 + 0.44 * k + 0.20 * r, (0.9 - 0.7 * k) * (0.6 + 0.8 * spread), roll(state(6)) * (i == 11 ? -1.0 : 1.0), 0.90 - 0.10 * k, 0.050, WHISKERS, 1.0);
    }
    if (i == 13) return Volute(vec2(0.012, 0.56), 1.30, -0.5, -roll(state(8)), 0.70, 0.060, CREST, 0.0);                 // the crest: the riff
    if (i == 14) return Volute(vec2(0.045, 0.165), 0.40 + 0.3 * spread, 0.45, 1.2, 0.47, 0.036, BLADES, 0.0);           // the brow
    if (i == 15) return Volute(vec2(0.10, -0.06), -0.30 - 0.2 * spread, 1.5, 1.0, 0.36, 0.030, BLADES, 1.0);            // the cheek
    if (i == 16) return Volute(vec2(0.05, 0.29), 0.75, 0.2, 0.7, 0.30, 0.024, BLADES, 1.0);                             // over the brow
    return Volute(vec2(0.085, -0.375), -1.30, -0.5, 0.0, 0.13, 0.020, BLADES, 0.0);                                     // a fang
}

Volute volute(int i) {
    if (i < 18) return main_(i);
    int of = i < 22 ? i - 18 : (i < 25 ? i - 18 : (i < 26 ? 8 : i - 16));                                               // 18..21 of the wings, 22..24 of the crown, 25 the beard, 26, 27 the whiskers
    Volute p = main_(of);                                                // a flame that leaves a volute on its outer side
    vec3 at = along(p, 0.36);
    float side = -sign(p.curl);
    return Volute(at.xy, at.z + side * 0.62, -side * 0.5, -side * abs(p.curl) * -0.55, p.len * 0.46, p.wide * 0.62, p.part, 1.0 - p.kind);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.y == ROWS && c.x < 12) { fragColor = vec4(state(c.x)); return; }
    if (c.y >= ROWS || c.x > PTS + 1) return;
    Volute v = volute(c.y);
    if (c.x == PTS + 1) { fragColor = vec4(float(v.part), v.kind, 0.0, 0.0); return; }
    float g = grown(v.part) * (c.y >= 18 ? smoothstep(0.38, 0.85, grown(v.part)) : 1.0), ds = g / float(PTS - 1);
    if (g < 0.02) { fragColor = vec4(9.0); return; }                      // drawn back into the head
    vec2 p = v.from, lo = vec2(9.0), hi = vec2(-9.0);
    for (int i = 0; i < PTS; i++) {
        float s = float(i) * ds, u = float(i) / float(PTS - 1);
        float w = v.wide * sqrt(g) * (mix(0.45, 1.0, smoothstep(0.0, 0.22, u)) * pow(1.0 - u, 0.75) + 0.05);
        if (v.curl != 0.0) w = max(w, v.wide * 0.40 * sqrt(g) * smoothstep(0.93, 1.0, u));                                // a bead on its tip
        if (c.x == i) { fragColor = vec4(p, w, u); return; }
        lo = min(lo, p - w); hi = max(hi, p + w);
        float t = s + 0.5 * ds, a = v.aim + v.bend * t + v.curl * t * t * t;
        p += vec2(cos(a), sin(a)) * v.len * ds;
    }
    fragColor = vec4(lo, hi);
}
