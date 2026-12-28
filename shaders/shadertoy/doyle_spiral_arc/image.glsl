// title: Doyle spiral
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b
// iChannel1: none
// notes: the song wound up. A spiral of discs, each touching six others, that sinks into the middle for ever.
//        Each disc is a step of the bar (a sixteenth) and a turn is a bar, so the first beat is always on top, the
//        time signature sets how many discs go round, and a disc touches the same step of the bar before: what the
//        drums repeat shows as spokes. The disc being played pops up at the outside and keeps what it heard: the
//        voice is the lamp on its top, the chord its three stripes, the bass its rim, all coloured by note (place on
//        the circle of fifths, as in stained_glass_arc). Further out wait the
//        discs not played yet, dark glass that shows faintly the drums to come.
//          u_note1      the MIDI note of the lamp ({tune: voice.mp3} or {voice: {track: ..}})
//          u_level1     0..1: how loud it is
//          u_note2      the note of the rim (a bass)
//          u_level2     0..1: how loud it is
//          u_note3      the note that takes the lamp while the first voice rests (a riff)
//          u_level3     0..1: how loud it is
//          u_chord      the chord now, packed ({struck: .., part: notes}): the stripes
//          u_play       0..1: how loud the chord is played: how bright they are
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_kick_t     seconds since the last kick: white between the stripes, and every kick before flashes with it
//          u_snare_t    seconds since the last snare: slices of white, and every snare before flashes
//          u_hat_t      seconds since the last hat: a ring of little lamps on the disc
//          u_kicks      the kicks of this bar ({groove: ..}), for the discs to come
//          u_kicks_next     ... and of the next ({groove: .., ago: -1})
//          u_snares     the snares of this bar
//          u_snares_next    ... and of the next
//          u_hats       the hats of this bar
//          u_hats_next  ... and of the next
//          u_crash_t    seconds since the last crash: its disc glows
//          u_bar        the song's place in bars ({bar: {steady: true}}): the turning
//          u_steps      discs in a turn, 5..32: steps in the bar ({groove: .., part: steps}); the same all through
//          u_high       how far up the frame the middle is, in half its short side
//          u_lens       0..1: how much the lens glows, and splits colours at the edges

uniform float u_lens = 0.6;
uniform float u_high = 0.0;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y);
    vec2 mid = 0.5 * iResolution.xy + vec2(0.0, 0.5 * u_high * side), off = (fragCoord - mid) / side, s = (fragCoord - mid) * u_lens * 0.007 * dot(off, off);
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    vec3 glow = vec3(0.0);
    for (int i = 0; i < 24; i++) {
        float a = (float(i) + grain) * 2.3999632;
        glow += max(texture(iChannel0, (fragCoord + sqrt((float(i) + 0.5) / 24.0) * vec2(cos(a), sin(a)) * 0.030 * side) / iResolution.xy).rgb - 0.35, 0.0);
    }
    vec3 col = vec3(texture(iChannel0, (fragCoord + s) / iResolution.xy).r, texture(iChannel0, fragCoord / iResolution.xy).g, texture(iChannel0, (fragCoord - s) / iResolution.xy).b);
    col += u_lens * 0.55 * glow / 24.0;
    float top = max(col.r, max(col.g, col.b));
    col *= (1.0 - exp(-1.8 * top)) / max(top, 1e-4);
    fragColor = vec4(pow(max(col, 0.0), vec3(0.80)) + (grain - 0.5) / 255.0, 1.0);
}
