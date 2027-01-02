// The layer dive: what its buffers share.

uniform float u_bar = 20.3;
uniform float u_chord = 12848.0;
uniform float u_low = 0.4;
uniform float u_speed = 1.0;
uniform float u_rings = 39.0;
uniform float u_ripple = 1.0;

const float TAU = 6.2831853;
const int KEPT = 512, WIDE = 64;                                      // moments kept, SLOTS to a bar, in rows of WIDE
const float SLOTS = 64.0;
const int ROWS = KEPT / WIDE;
const float ROOM = 1.30;                                              // how much more ground than picture is kept
const float FLOW = 4.0, GROW = 0.35, SINK = 0.12;                     // in a bar: turns of the colours that rise out of a pit, doublings of the ground, how far a new pit sinks
