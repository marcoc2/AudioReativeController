// The pin tunnel: what the song played lately.

uniform float u_bar = 20.3;
uniform float u_chord = 12848.0;
uniform float u_low = 0.4;

const float TAU = 6.2831853;
const int KEPT = 512, WIDE = 64;                                      // moments kept, SLOTS to a bar, in rows of WIDE
const float SLOTS = 64.0;
const int ROWS = KEPT / WIDE;
