// title: Strings
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b
// iChannel1: none
// notes: an instrument with a string for every semitone, low ones at the bottom, before the sound hole of a guitar. What is
//        played is what moves. The blur of a string is the true one (how long it stays at each place of its
//        swing, so its edges are brightest) and the wire inside it is slowed down until the eye can follow:
//        the bass is plucked, and two kinks run apart from where the finger was; the voice is bowed, and one
//        corner runs round for as long as the note is held. The chord is a strum on six high strings, one after another. A
//        string shines in its note's colour (place on the circle of fifths, as in stained_glass_arc) and throws it on the board.
//          u_note1      the MIDI note of the voice ({tune: voice.mp3} or {voice: {track: ..}}): which string is bowed
//          u_level1     0..1: how loud it is: how far the string swings
//          u_note2      the note of the bass: which string is plucked
//          u_level2     0..1: how loud it is
//          u_bass_t     seconds since the bass was last plucked ({since: {audio: bass.mp3}}): again on the same note
//          u_note3      the note bowed while the voice rests (a riff)
//          u_level3     0..1: how loud it is
//          u_chord      the chord now, packed ({struck: .., part: notes}): its notes in two octaves, six strings
//          u_strum_t    seconds since the guitar was last struck ({since: {audio: guitar.mp3}}); a new chord is a strum too
//          u_guitar     0..1: how loud the guitar is: how far they swing and how long they ring
//          u_low        the MIDI note of the lowest string; there are 56
//          u_organ      0..1: how loud the organ is: a ring of light down in the sound hole for each note of the chord
//          u_key        the key's tonic, 0..11 (C = 0): its strings are the brighter ones
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_kick_t     seconds since the last kick: the board jolts, a ring of light runs out through its inlay
//          u_snare_t    seconds since the last snare: a white kink runs down every string and back
//          u_hat_t      seconds since the last hat; the rosette is the bar, a cell a step: kick inside, then snare, hat outside
//          u_crash_t    seconds since the last crash: a hand across them all, low to high
//          u_bar        the song's place in bars ({bar: {steady: true}}): the rosette, and the camera's swing
//          u_steps      steps in the bar ({groove: .., part: steps}): cells in the rosette
//          u_high       how far up the frame the middle is, in half its short side
//          u_lens       0..1: how much the lights glow

uniform float u_lens = 0.6;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y), grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    vec3 col = texelFetch(iChannel0, ivec2(fragCoord), 0).rgb, glow = vec3(0.0);
    for (int i = 0; i < 28; i++) {
        float a = (float(i) + grain) * 2.3999632;
        glow += max(texture(iChannel0, (fragCoord + pow((float(i) + 0.5) / 28.0, 0.75) * vec2(cos(a), sin(a)) * 0.030 * side) / iResolution.xy).rgb - 0.20, 0.0);
    }
    col += u_lens * 0.9 * glow / 28.0;
    float top = max(col.r, max(col.g, col.b));
    col *= (1.0 - exp(-1.9 * top)) / max(top, 1e-4);
    fragColor = vec4(pow(max(col, 0.0), vec3(0.80)) + (grain - 0.5) / 255.0, 1.0);
}
