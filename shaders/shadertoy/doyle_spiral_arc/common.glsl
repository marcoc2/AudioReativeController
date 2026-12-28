// Buffer A keeps what was played in each of the last 256 steps, a step a disc:
// block 0: the voice's note and level at its loudest, the bass's; 1: the chord, how loud, -, which step it is;
// 2: the third voice's note and level; 3: the drums that hit in it (1 kick, 2 snare, 4 hat, 8 crash), which step.

uniform float u_note1 = 60.0;
uniform float u_level1 = 0.7;
uniform float u_note2 = 40.0;
uniform float u_level2 = 0.7;
uniform float u_note3 = 49.0;
uniform float u_level3 = 0.0;
uniform float u_chord = 12848.0;
uniform float u_play = 0.6;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_bar = 2.0;
uniform float u_steps = 16.0;

const float TAU = 6.2831853;
const int KEPT = 256;

float stepsInBar() { return clamp(floor(u_steps + 0.5), 5.0, 32.0); }
float stepNow() { return max(u_bar, 0.0) * stepsInBar(); }

ivec2 cell(float step_, int block) {
    int k = int(mod(step_, float(KEPT)));
    return ivec2(k % 64, block * 4 + k / 64);
}
