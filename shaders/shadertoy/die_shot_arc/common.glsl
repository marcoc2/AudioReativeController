// Buffer A remembers the last eight beats, 32 moments a beat: how loud each of the twelve notes was in each
// part, and the drums. The tracks of the tunnel are that memory laid out in depth: now in front, then deeper.

#include "fly.glsl"
uniform float u_note1 = 60.0;
uniform float u_level1 = 0.7;
uniform float u_note2 = 40.0;
uniform float u_level2 = 0.7;
uniform float u_note3 = 49.0;
uniform float u_level3 = 0.0;
uniform float u_chord = 12848.0;
uniform float u_play = 0.6;
uniform float u_key = 0.0;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_bar = 2.0;
uniform float u_beats = 4.0;

const float TAU = 6.2831853;
const int KEPT = 256;             // moments
const float A_BEAT = 32.0;        // of them in a beat
const int DRUMS = 12;             // the block after the twelve notes'

float beatNow() { return max(u_bar, 0.0) * max(1.0, u_beats); }

ivec2 cell(float i, int block) {
    int k = int(mod(i, float(KEPT)));
    return ivec2(k % 64, block * 4 + k / 64);
}

float noteOf(int k) {                       // note k of the packed chord; one it has not repeats the last
    int v = int(u_chord + 0.5);
    return float(v % 128 + (k > 0 ? (v / 128) % 32 : 0) + (k > 1 ? (v / 4096) % 32 : 0));
}
float clockOf(float note) { return mod(7.0 * (floor(note + 0.5) - floor(u_key + 0.5)) + 1200.0, 12.0); }
