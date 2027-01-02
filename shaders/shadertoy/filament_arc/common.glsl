// The filaments: what the buffers share.
// Buffer A is the memory, a column for each ribbon. Row 0 how it moves and shines; row 1 the last strikes, four for each part of
// the music; row 2 the clocks of the frame before; rows 3 to 5 the ribbon ready to be drawn.

uniform float u_bar = 20.0;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_bass_t = 9.0;
uniform float u_strum_t = 9.0;
uniform float u_low = 0.3;
uniform float u_play = 0.3;
uniform float u_note = 60.0;
uniform float u_level = 0.3;
uniform float u_chord = 0.0;
uniform float u_key = 0.0;
uniform float u_green = 1.0;
uniform float u_slide = 1.0;
uniform float u_rest = 1.0;

const int MOST = 160, PARTS = 7, KEPT = 4;                            // ribbons at most; kick, bass, guitar, voice, snare, hat, crash; strikes kept of each
const float TALL = 0.74, WIDE = 0.40;                                 // half the cloud of ribbons, when 1 is the width of an upright picture

float hash(float a, float b) {
    uvec2 v = uvec2(int(a) + 4096, int(b) + 4096) * uvec2(1664525u, 22695477u) + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u; v ^= v >> 16u; v.x += v.y * 1664525u; v ^= v >> 16u;
    return float(v.x >> 8u) / 16777216.0;
}

/** Points to a unit, half the cloud's width, how many ribbons. An upright picture is 1 wide and has 76 of them. */
vec3 room() {
    float unit = min(iResolution.x, iResolution.y * 0.5625), wide = WIDE * pow(iResolution.x / unit, 0.85);
    return vec3(unit, wide, min(floor(76.0 * pow(wide / WIDE, 0.9) + 0.5), float(MOST)));
}

/** Where ribbon `i` lives: low parts of the music below, high ones above. */
vec2 home(int i, float wide) {
    float part = float(i % 6), k = float(i / 6), f = float(i);
    float y = clamp((part - 2.5) * 0.18 + (fract(k * 0.618034 + part * 0.37) - 0.5) * 0.78 + (hash(f, 1.0) - 0.5) * 0.08, -0.62, 0.62);
    float x = (2.0 * fract(k * 0.754878 + part * 0.29) - 1.0 + (hash(f, 3.0) - 0.5) * 0.12) * wide * sqrt(1.0 - 0.80 * y * y / (TALL * TALL));
    return vec2(floor(x / 0.0185 + 0.5) * 0.0185, y);                 // in lanes, so that sides fall on one another
}
