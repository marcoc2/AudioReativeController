// title: Star dive (an endless fall through rings of eight-pointed stars: whirls, neon, chequerboards)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b mipmap
// iChannel1: none
// notes: rings of eight pieces lie over each other like scales and grow from the middle for ever, each turned by half a piece. A ring
//        is born for every beat and keeps the chord and the bass of its moment on its way out. Pieces are filled, ring by ring, with a
//        whirl, neon lines, a folded chequerboard and a dark one a light runs through; a snare sends a turn out from the middle, and
//        the stars it passes sharpen and open again.
//          u_bar        the song's place in bars ({bar: {steady: true}}): the fall
//          u_rings      how many rings are born in a bar: the fall's speed
//          u_from       the bar the picture opens at: a point of light, outlines, black and white, then colour (-99: open already)
//          u_colour     how many bars after that the colour comes
//          u_chord      the chord now, packed ({struck: .., part: notes}): the colours of the ring being born
//          u_key        the key's tonic, 0..11 (C = 0): its chord leaves the colours as they are
//          u_span       how far round the wheel the chords turn the colours, 0..1
//          u_level      how loud the voice is, 0..1: the light of the neon
//          u_play       how loud the guitar is, 0..1: how fast the whirls go round
//          u_low        how loud the bass is, 0..1: how thick the frame of the ring being born is
//          u_kick_t     seconds since the last kick: a push into the picture
//          u_kick       how hard that push is, 0..2
//          u_snare_t    seconds since the last snare: a turn sets out from the middle
//          u_snare_n    how many snares there have been ({count: .., per: song})
//          u_wave       how far a snare turns the stars, in halves of a piece, 0..2 (whole numbers keep them locked together)
//          u_hat_t      seconds since the last hat: the running lights flash
//          u_crash_t    seconds since the last crash: all goes black and white, and the colour comes back from the middle
//          u_frame      how thick the frames are, 1 as drawn
//          u_neon       how bright the neon is, 0..2
//          u_drift      how far the middle wanders and the picture leans, 0..2
//          u_glow       how much light the lens spreads, 0..2
//          u_fine       1 draft, 2 fine, 3 finer: how many times a side each point is drawn

uniform float u_glow = 1.0;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y), unit = max(log2(side / 540.0), 0.0);
    vec2 uv = fragCoord / iResolution.xy;
    vec3 col = textureLod(iChannel0, uv, 0.0).rgb, glow = vec3(0.0);
    for (int k = 0; k < 4; k++) {
        vec2 o = vec2(k % 2 * 2 - 1, k / 2 * 2 - 1);
        for (int i = 0; i < 4; i++) {
            float l = unit + 1.5 + float(i);
            vec3 g = textureLod(iChannel0, uv + o * 0.5 * exp2(l) / iResolution.xy, l).rgb;
            glow += 0.0625 * max(g - 0.35, 0.0);
        }
    }
    col += glow * 0.45 * u_glow;
    col = min(col, 0.8 + 0.2 * (1.0 - exp(-max(col - 0.8, 0.0) / 0.2)));
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    fragColor = vec4(col + (grain - 0.5) / 255.0, 1.0);
}
