// The magnetic film: buffer A holds its state on a small grid of its own (the same at any size of
// picture), B and C the state blurred, which is how far a domain feels its neighbours.
// A cell: x the magnetisation, -1 (down) .. 1 (up).

uniform float u_chord = 12848.0;
uniform float u_chord_was = 0.0;
uniform float u_chord_t = 9.0;
uniform float u_play = 0.7;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_bass = 0.3;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_crash = 0.0;
uniform float u_bar = 1.0;
uniform float u_beats = 4.0;
uniform float u_high = 0.0;

const float TAU = 6.2831853;
const float SHORT = 288.0;    // cells along the picture's short side
const float WAVE = 0.150;     // a pair of stripes, in half the short side
const float CLOCK = 0.60;     // how far from the middle the magnets stand

float side() { return min(SHORT, min(iResolution.x, iResolution.y)); }
ivec2 grid() { return ivec2(floor(iResolution.xy * side() / min(iResolution.x, iResolution.y) + 0.5)); }
// a cell's place, in half the short side from the magnets' middle
vec2 placeOf(vec2 cell) { return (cell - 0.5 * vec2(grid())) / (0.5 * side()) - vec2(0.0, u_high); }

vec3 hash3(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

// note k of a packed chord (each step is from the note below), or -1
float noteOf(float packed_, int k) {
    int v = int(packed_ + 0.5), s1 = (v / 128) % 32, s2 = (v / 4096) % 32, s3 = (v / 131072) % 32;
    if (v <= 0 || (k > 0 && s1 == 0) || (k > 1 && s2 == 0) || (k > 2 && s3 == 0)) return -1.0;
    return float(v % 128 + (k > 0 ? s1 : 0) + (k > 1 ? s2 : 0) + (k > 2 ? s3 : 0));
}

float clockOf(float note) { return mod(7.0 * (note - floor(u_key + 0.5)) + 1200.0, 12.0); }

vec2 magnetAt(float clock) { return CLOCK * vec2(sin(clock * TAU / 12.0), cos(clock * TAU / 12.0)); }

// the magnets: the chord's notes coming on, the last one's letting go. xy the place, z its strength, w its clock
vec4 magnet(int i) {
    float t = max(u_chord_t, 0.0), n = i < 4 ? noteOf(u_chord, i) : noteOf(u_chord_was, i - 4);
    if (n < 0.0) return vec4(9.0, 9.0, 0.0, 0.0);
    float c = clockOf(n);
    return vec4(magnetAt(c), i < 4 ? 1.0 - exp(-10.0 * t) : exp(-9.0 * t), c);
}
