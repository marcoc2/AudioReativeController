// title: Filaments (ribbons of light, a note is one of them lighting up)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b mipmap
// iChannel1: none
// notes: a cloud of upright ribbons of light with round ends on black, orange on one side and blue on the other. Every ribbon belongs to
//        a part of the music: kick, bass, guitar, voice, snare, hat, from below to above. A note lights one of them up and slides it
//        along its lane, and the light runs on to the ones round it. It remembers, so it starts again when the song jumps.
//          u_bar        the song's place in bars ({bar: {steady: true}}): which ribbon is struck, and a slow sway
//          u_kick_t     seconds since the last kick ({since: ..}): a low ribbon and all round it
//          u_bass_t     seconds since the last bass note
//          u_strum_t    seconds since the guitar was last struck
//          u_snare_t    seconds since the last snare: a high ribbon and all round it
//          u_hat_t      seconds since the last hat: one ribbon at the top, alone
//          u_crash_t    seconds since the last crash: all of them, from the middle outwards
//          u_low        how loud the bass is, 0..1: how bright its ribbons stay
//          u_play       how loud the guitar is, 0..1: the same
//          u_note       the note sung, in MIDI ({tune: .., part: note}): a new one lights a ribbon, as high up as the note is high
//          u_level      how loud the voice is, 0..1: its ribbons shine and turn green
//          u_chord      the chord now, packed ({struck: .., part: notes}): moves the border of orange and blue
//          u_key        the key's tonic, 0..11 (C = 0): its chord leaves the border in the middle
//          u_green      how green the voice is, 0..1
//          u_slide      how far a note pushes a ribbon, 1 as drawn, 0 not at all
//          u_rest       how bright the ribbons are when nothing plays, 1 as drawn
//          u_light      how bright it all is, 1 as drawn
//          u_glow       how much light the lens spreads, 0..2

uniform float u_light = 1.0;
uniform float u_glow = 1.0;

void mainImage(out vec4 o, in vec2 at) {
    float unit = max(log2(min(iResolution.x, iResolution.y * 0.5625) / 540.0), 0.0);
    vec2 uv = at / iResolution.xy;
    vec3 col = textureLod(iChannel0, uv, 0.0).rgb, glow = vec3(0.0);
    for (int i = 0; i < 5; i++) for (int k = 0; k < 4; k++) {
        float l = unit + 1.0 + float(i);
        glow += 0.05 * textureLod(iChannel0, uv + vec2(k % 2 * 2 - 1, k / 2 * 2 - 1) * 0.5 * exp2(l) / iResolution.xy, l).rgb;
    }
    for (int k = -4; k <= 4; k++)                                     // the light is drawn out up and down
        glow += 0.05 * exp(-0.12 * float(k * k)) * textureLod(iChannel0, uv + vec2(0.0, float(k) * 0.022), unit + 2.5).rgb;
    col = (col + glow * 0.26 * u_glow) * u_light;
    float most = max(col.r, max(col.g, col.b));
    col = 1.0 - exp(-(col * 1.15 + 0.34 * max(most - 0.7, 0.0)));     // what is very bright goes white
    float grain = fract(52.9829189 * fract(dot(at, vec2(0.06711056, 0.00583715))));
    o = vec4(pow(col, vec3(1.02)) + (grain - 0.5) / 255.0, 1.0);
}
