// Buffer A keeps the last 256 moments (64 to a bar), four rows of 64 to a block:
// block 0: the voice's note and level, the bass's; 1: the chord, the guitar, the organ, which moment it is;
// 2: the drums that hit in it (1 kick, 2 snare, 4 hat, 8 crash), -, -, which moment;
// 3: how far each ribbon has twisted by then: voice, bass, chord, drums. Row 16: the newest moment, for the next frame.
// Buffer B lays them out by age for the ribbons, one row each: half width, twist, light, pulse.

uniform float u_note1 = 60.0;
uniform float u_level1 = 0.7;
uniform float u_note2 = 40.0;
uniform float u_level2 = 0.7;
uniform float u_note3 = 49.0;
uniform float u_level3 = 0.0;
uniform float u_chord = 12848.0;
uniform float u_guitar = 0.6;
uniform float u_organ = 0.5;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_bar = 2.0;
uniform float u_steps = 16.0;

const float TAU = 6.2831853;
const float PER_BAR = 64.0;
const int KEPT = 256;
const int AGES = 192;             // three bars along a ribbon
const int RIBBONS = 5;            // voice, bass, guitar, organ, drums

float moment() { return max(u_bar, 0.0) * PER_BAR; }
ivec2 cell(float m, int block) {
    int k = int(mod(m, float(KEPT)));
    return ivec2(k % 64, block * 4 + k / 64);
}
float noteOf(float packed_, int k) {
    int v = int(packed_ + 0.5);
    return float(v % 128 + (k > 0 ? (v / 128) % 32 : 0) + (k > 1 ? (v / 4096) % 32 : 0));
}
