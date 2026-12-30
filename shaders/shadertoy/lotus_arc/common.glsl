// Buffer A keeps what was played while each of the last 256 rings of petals was born:
// row 0: the chord, how loud, what fills the petals, which ring it is; row 1: how loud the voice was, the
// drums that hit (1 kick, 2 snare, 8 crash).

uniform float u_bar = 6.0;
uniform float u_rings = 4.0;
uniform float u_chord = 12848.0;
uniform float u_play = 0.6;
uniform float u_level = 0.0;
uniform float u_fill = -1.0;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_push = 0.5;
uniform float u_rush = 4.0;
uniform float u_rush_n = 0.0;
uniform float u_rush_t = 9.0;
uniform float u_begin = 0.0;

const float TAU = 6.2831853;
const int KEPT = 256;

float ringsInBar() { return clamp(floor(u_rings + 0.5), 1.0, 32.0); }
// which ring is being born, and how far it is: each comes with a push that dies away, and a rush lets u_rush of them
// out at once
float ringNow() {
    float r = max(u_bar, 0.0) * ringsInBar(), f = fract(r);
    r = floor(r) + mix(f, 1.0 - (1.0 - f) * (1.0 - f), clamp(u_push, 0.0, 0.95));
    return r + floor(u_rush + 0.5) * max(u_rush_n - exp(-max(u_rush_t, 0.0) / 0.30), 0.0);
}
ivec2 cell(float ring, int row) { return ivec2(int(mod(ring, float(KEPT))), row); }
