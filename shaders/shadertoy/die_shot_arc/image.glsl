// title: The chip that plays
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b
// iChannel1: none
// notes: a flight down a tunnel rolled out of a microchip, sheet under sheet of circuit. Twelve tracks run
//        along its wall, one for each note, set round it as the hours of a clock on the circle of fifths (the tonic
//        on top, as in stained_glass_arc) and coloured so. A note sends a current down its track, and the
//        current runs away from us as long as the note lasts, so the depth of the tunnel is the last beats played.
//        In front, a register holds the drums of the bar: a cell for each step round the wall, a row each
//        for kick, snare and hat, lit as they are played. The sheets of metal under the tracks are the chord's
//        three notes.
//          u_note1      the MIDI note of the widest track, in the middle ({tune: voice.mp3})
//          u_level1     0..1: how loud it is: the current
//          u_note2      the note of the pair of wide tracks beside it (a bass)
//          u_level2     0..1: how loud it is
//          u_note3      the note of the thin pair between them (a riff)
//          u_level3     0..1: how loud it is
//          u_chord      the chord now, packed ({struck: .., part: notes}): the outer wires, the sheets' colours
//          u_play       0..1: how loud the chord is played
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_steps      steps in the bar, a sixteenth each ({groove: .., part: steps}): the register's cells
//          u_kicks      the register's first row: the bar's pattern of hits ({groove: ..})
//          u_snares     the second row
//          u_hats       the third row
//          u_kick_t     seconds since the last kick: the walls swell, and the swelling runs down the tunnel
//          u_snare_t    seconds since the last snare: a white ring runs down the circuits
//          u_hat_t      seconds since the last hat: lamps in the memories flash
//          u_hat_n      how many hats so far ({count: .., per: song}): which lamps
//          u_crash      pulse 1 -> 0: every line of the chip lights
//          u_glow       0..1: how lit half of the circuits are (an organ, a pad)
//          u_busy       0..1: how many lamps are lit (percussion)
//          u_bar        the song's place in bars ({bar: {steady: true}}): the flight, a collar at each barline
//          u_beats      beats in a bar
//          u_high       how far up the frame the tunnel's middle is, in half its short side
//          u_lens       0..1: how much the lens splits colours and blurs at the edges

uniform float u_lens = 0.6;
uniform float u_high = 0.0;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y);
    vec2 mid = 0.5 * iResolution.xy + vec2(0.0, 0.5 * u_high * side), off = (fragCoord - mid) / side;
    float far = clamp(length(off) - 0.42, 0.0, 1.0), r0 = u_lens * far * 0.016 * side, split = u_lens * 0.010 * dot(off, off);
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    vec3 col = vec3(0.0), glow = vec3(0.0);
    for (int i = 0; i < 20; i++) {
        float a = (float(i) + grain) * 2.3999632, r = sqrt((float(i) + 0.5) / 20.0);
        vec2 dir = r * vec2(cos(a), sin(a)), q = fragCoord + dir * max(r0, 0.3), s = (q - mid) * split;
        col += vec3(texture(iChannel0, (q + s) / iResolution.xy).r, texture(iChannel0, q / iResolution.xy).g, texture(iChannel0, (q - s) / iResolution.xy).b);
        glow += texture(iChannel0, (fragCoord + dir * 0.022 * side) / iResolution.xy).rgb;
    }
    col = col / 20.0 + 0.30 * glow / 20.0;
    float top = max(col.r, max(col.g, col.b));
    col *= (1.0 - exp(-1.9 * top)) / max(top, 1e-4);
    fragColor = vec4(pow(max(col, 0.0), vec3(0.78)) + (grain - 0.5) / 255.0, 1.0);
}
