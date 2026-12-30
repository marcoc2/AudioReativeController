// Buffer A is the memory: a column for each string. Row 0 the bass, 1 the voice, 2 the chord: how far the string swings, where
// it is in its swing, seconds since it was struck. Row 3: the clocks and notes of the frame before.
// Row 4: the drums heard in each step of the bar (1 kick, 2 snare, 4 hat) and in which bar.
// Buffer B is the picture in linear light; the image pass adds the glow.

#include "fly.glsl"
uniform float u_note1 = 57.0;
uniform float u_level1 = 0.7;
uniform float u_note2 = 37.0;
uniform float u_level2 = 0.7;
uniform float u_bass_t = 9.0;
uniform float u_note3 = 49.0;
uniform float u_level3 = 0.0;
uniform float u_chord = 12848.0;
uniform float u_strum_t = 0.2;
uniform float u_guitar = 0.6;
uniform float u_low = 28.0;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_bar = 2.0;
uniform float u_steps = 16.0;

const float TAU = 6.2831853;
const float PI = 3.14159265;
const int STRINGS = 56;                 // a semitone each
const float CHORD_LOW = 60.0;           // the guitar's six strings: the chord's notes in the two octaves from here

float noteOf(float packed_, int k) {
    int v = int(packed_ + 0.5);
    return float(v % 128 + (k > 0 ? (v / 128) % 32 : 0) + (k > 1 ? (v / 4096) % 32 : 0));
}
// which of the guitar's strings a note is, 0 the lowest; -1: not one of them
float place(float note, float chord) {
    if (chord < 1.0 || note < CHORD_LOW || note >= CHORD_LOW + 24.0) return -1.0;
    float below = 0.0; bool in_ = false;
    for (int k = 0; k < 3; k++) for (int o = 0; o < 2; o++) {
        float n = CHORD_LOW + mod(noteOf(chord, k) - CHORD_LOW, 12.0) + 12.0 * float(o);
        if (n < note) below += 1.0;
        if (n == note) in_ = true;
    }
    return in_ ? below : -1.0;
}
