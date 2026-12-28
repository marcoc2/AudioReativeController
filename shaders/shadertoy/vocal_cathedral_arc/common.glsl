// The nave remembers: buffer A keeps a column for each half beat of the last bars. Row 0: how the mouth
// stood (open, wide, loud) at its loudest, and which half beat it is; row 1: the chord, how hard it was played, the
// half beat of the last kick and snare to land in this column; row 2: that of the last hat.

uniform float u_open = 0.5;
uniform float u_wide = 0.0;
uniform float u_level = 0.6;
uniform float u_chord = 12848.0;
uniform float u_play = 0.6;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_bar = 2.0;
uniform float u_beats = 4.0;

const float TAU = 6.2831853;
const int KEPT = 64;

float nowAt() { return max(u_bar, 0.0) * 2.0 * max(1.0, u_beats); }                // in half beats
int column(float k) { return int(mod(k, float(KEPT))); }
