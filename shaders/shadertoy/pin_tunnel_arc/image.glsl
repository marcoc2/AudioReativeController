// title: Pin tunnel (inside a ring whose folded wall is made of pins)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b mipmap
// iChannel1: none
// notes: we stand still inside a tunnel that closes on itself, looking at its inner wall: on one side it comes out from behind that wall
//        towards us, on the other it goes back in. The wall is folded into a turning star and made of pins, their tops one colour and
//        their sides another, and it slides along for ever. The colours come round with it, and each stretch keeps the chord and the
//        bass of the moment it set out.
//          u_bar        the song's place in bars ({bar: {steady: true}}): the wall's slide
//          u_turn       how many bars the wall takes to go once round
//          u_chord      the chord now, packed ({struck: .., part: notes}): the colours of the stretch setting out
//          u_key        the key's tonic, 0..11 (C = 0): its chord leaves the colours as they are
//          u_span       how far round the wheel the chords turn the colours, 0..1
//          u_low        how loud the bass is, 0..1: how long the pins of the stretch setting out are
//          u_level      how loud the voice is, 0..1: the light
//          u_play       how loud the guitar is, 0..1: how deep the ripples of the wall are
//          u_kick_t     seconds since the last kick: every pin jumps out and the light beats
//          u_kick       how hard that is, 0..2
//          u_snare_t    seconds since the last snare: a ring of long bright pins runs from one mouth to the other
//          u_hat_t      seconds since the last hat: some of the tops glint
//          u_crash_t    seconds since the last crash: all goes grey, and the colour comes back through the tunnel
//          u_folds      how deep the folds of the wall are, 0..1.3
//          u_pins       how long the pins are, 1 as drawn
//          u_view       how near we look, in short sides of the picture: less is wider
//          u_roll       turns the picture, 0..1: 0 the tunnel runs from left to right, 0.25 from top to bottom (for upright pictures)
//          u_glow       how much light the lens spreads, 0..2
//          u_fine       1 draft, 2 fine, 3 finer: how many times a side each point is drawn

uniform float u_glow = 1.0;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y), unit = max(log2(side / 540.0), 0.0);
    vec2 uv = fragCoord / iResolution.xy;
    vec3 col = textureLod(iChannel0, uv, 0.0).rgb, glow = vec3(0.0);
    for (int k = 0; k < 4; k++) for (int i = 0; i < 4; i++) {
        float l = unit + 1.0 + float(i);
        glow += 0.0625 * textureLod(iChannel0, uv + vec2(k % 2 * 2 - 1, k / 2 * 2 - 1) * 0.5 * exp2(l) / iResolution.xy, l).rgb;
    }
    col += glow * 0.45 * u_glow;
    col = min(col, 0.8 + 0.2 * (1.0 - exp(-max(col - 0.8, 0.0) / 0.2)));
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    fragColor = vec4(col + (grain - 0.5) / 255.0, 1.0);
}
